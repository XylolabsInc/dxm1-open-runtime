// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Gemma-4 text decoder: per-layer embeddings (PLE), sliding and global attention, KV
//! sharing between layers, GeGLU.

use super::math::{Rope, RopeTable, attend, gelu_tanh, rms_in_place_mode, rms_mode};
use super::{Common, Projector, for_heads};
use crate::kernels::{attend_bf16_ring_scaled, attend_f32_ring_scaled, attend_q8_ring_scaled};
use crate::multimodal::PromptPlan;
use crate::pack::Table16;
use crate::spinkv::{Gemma4LayerKv, Gemma4SpinPool};
use crate::{Error, KvDtype, Result, Timing};
use rayon::ThreadPool;
use std::path::Path;
use std::sync::{Arc, RwLock};

struct Layer {
    full: bool,
    shared: bool,
    hd: usize,
    kvh: usize,
    slots: usize,
    kv_idx: usize,
    in_norm: Vec<f32>,
    post_attn: Vec<f32>,
    pre_ffn: Vec<f32>,
    post_ffn: Vec<f32>,
    post_ple: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    scalar: f32,
    g_qkv: usize,
    g_o: usize,
    g_gu: usize,
    g_down: usize,
    g_pg: usize,
    g_pu: usize,
    /// Fused feed-forward graph replacing `gate_up` and `down` in decoding.
    g_ffn: Option<usize>,
}

pub struct Gemma4 {
    c: Common,
    ple: Table16,
    l: usize,
    pub d: usize,
    h: usize,
    hd: usize,
    ghd: usize,
    p: usize,
    w: usize,
    eps: f32,
    embed_scale: f32,
    ple_scale: f32,
    context: usize,
    pub vocab: usize,
    pub eos: Vec<i64>,
    pub state_bytes: u64,
    kv_dtype: KvDtype,
    layers: Vec<Layer>,
    kv_store: Arc<Vec<RwLock<Gemma4LayerKv>>>,
    spin: Option<Gemma4SpinPool>,
    ple_norm: Vec<f32>,
    final_norm: Vec<f32>,
    inv_s: Vec<f32>,
    inv_f: Vec<f32>,
    rope_s_table: RopeTable,
    rope_f_table: RopeTable,
    g_ple: usize,
    hidden: Vec<f32>,
    x: Vec<f32>,
    emb: Vec<f32>,
    ple_ctx: Vec<f32>,
    ple_in: Vec<f32>,
    qkv: Vec<f32>,
    att: Vec<f32>,
    o: Vec<f32>,
    gu: Vec<f32>,
    prod: Vec<f32>,
    probs: Vec<f32>,
    pg: Vec<f32>,
    pu: Vec<f32>,
    rope_s: Rope,
    rope_f: Rope,
}

impl Gemma4 {
    pub fn open(pack: &Path, proj: &mut Projector, context: usize, threads: usize) -> Result<Self> {
        let mut c = Common::open(pack)?;
        let d = &c.dims;
        d.usize("ffn")?;
        let (l, dm, h, kv, hd) =
            (d.usize("layers")?, d.usize("width")?, d.usize("heads")?, d.usize("kv_heads")?, d.usize("head_dim")?);
        let (ghd, gkv, p, w) =
            (d.usize("global_head_dim")?, d.usize("global_kv_heads")?, d.usize("ple_dim")?, d.usize("window")?);
        let (eps, vocab, eos) = (d.f32("eps")?, d.usize("vocab")?, d.list("eos")?);
        let (embed_scale, ple_scale) = (d.f32("embed_scale")?, d.f32("ple_embed_scale")?);
        let (types, source) = (d.text("layer_types")?, d.list("kv_source")?);
        let ple = Table16::open(&pack.join("ple.bf16"), vocab, l * p)?;
        let ple_norm = c.take(p)?;
        let g_ple = proj.id("ple_proj")?;
        let (mut qkv_max, mut gu_max, mut state_bytes) = (0, 0, 0u64);
        let mut layers = Vec::with_capacity(l);
        let mut kv_entries = Vec::new();
        let mut src_to_kv = vec![usize::MAX; l];
        let mut raw_src = Vec::with_capacity(l);
        let mut max_slots = 0usize;
        for (i, kv_slot) in src_to_kv.iter_mut().enumerate() {
            let full = *types.as_bytes().get(i).ok_or_else(|| Error::runtime("layer_types too short"))? == b'F';
            let src = *source.get(i).ok_or_else(|| Error::runtime("kv_source too short"))?;
            let src = usize::try_from(src).ok().filter(|&s| s < l).ok_or_else(|| Error::runtime("bad kv_source"))?;
            let shared = src != i;
            let (lhd, kvh) = if full { (ghd, gkv) } else { (hd, kv) };
            let slots = if full { context } else { context.min(w) };
            max_slots = max_slots.max(slots);
            let (in_norm, post_attn, pre_ffn, post_ffn, post_ple) =
                (c.take(dm)?, c.take(dm)?, c.take(dm)?, c.take(dm)?, c.take(dm)?);
            let q_norm = c.take(lhd)?;
            let k_norm = if shared {
                Vec::new()
            } else {
                let kn = c.take(lhd)?;
                *kv_slot = kv_entries.len();
                state_bytes += 2 * (slots * kvh * lhd) as u64 * 4;
                kv_entries.push(RwLock::new(Gemma4LayerKv::new(lhd, kvh, slots)));
                kn
            };
            let scalar = c.take(1)?[0];
            let b = format!("l{i:02}");
            let id = |s: &str| proj.id(&format!("{b}_{s}"));
            let y = Layer {
                full,
                shared,
                hd: lhd,
                kvh,
                slots,
                kv_idx: 0,
                in_norm,
                post_attn,
                pre_ffn,
                post_ffn,
                post_ple,
                q_norm,
                k_norm,
                scalar,
                g_qkv: id("qkv")?,
                g_o: id("o")?,
                g_gu: id("gate_up")?,
                g_down: id("down")?,
                g_pg: id("ple_gate")?,
                g_pu: id("ple_up")?,
                g_ffn: proj.fused_ffn(i),
            };
            qkv_max = qkv_max.max(proj.graphs[y.g_qkv].output);
            gu_max = gu_max.max(proj.graphs[y.g_gu].output);
            raw_src.push(src);
            layers.push(y);
        }
        for (i, &src) in raw_src.iter().enumerate() {
            if layers[src].shared {
                return Err(Error::runtime("kv_source names a shared layer"));
            }
            layers[i].kv_idx = src_to_kv[src];
        }
        let kv_store = Arc::new(kv_entries);
        let spin = Gemma4SpinPool::new(Arc::clone(&kv_store), h, hd.max(ghd), max_slots, threads);
        let (final_norm, inv_s, inv_f) = (c.take(dm)?, c.take(hd / 2)?, c.take(ghd / 2)?);
        c.finish()?;
        let rope_s_table = RopeTable::new(&inv_s[..hd / 2], context);
        let rope_f_table = RopeTable::new(&inv_f[..ghd / 2], context);
        Ok(Self {
            c,
            ple,
            l,
            d: dm,
            h,
            hd,
            ghd,
            p,
            w,
            eps,
            embed_scale,
            ple_scale,
            context,
            vocab,
            eos,
            state_bytes,
            kv_dtype: KvDtype::Fp32,
            layers,
            kv_store,
            spin,
            ple_norm,
            final_norm,
            inv_s,
            inv_f,
            rope_s_table,
            rope_f_table,
            g_ple,
            hidden: vec![0.0; dm],
            x: vec![0.0; dm],
            emb: vec![0.0; dm],
            ple_ctx: vec![0.0; l * p],
            ple_in: vec![0.0; l * p],
            qkv: vec![0.0; qkv_max],
            att: vec![0.0; h * ghd],
            o: vec![0.0; dm],
            gu: vec![0.0; gu_max],
            prod: vec![0.0; gu_max / 2],
            probs: vec![0.0; h * context],
            pg: vec![0.0; p],
            pu: vec![0.0; dm],
            rope_s: Rope::default(),
            rope_f: Rope::default(),
        })
    }

    pub fn set_kv_dtype(&mut self, dtype: KvDtype) {
        if self.kv_dtype == dtype {
            return;
        }
        self.kv_dtype = dtype;
        let mut bytes = 0u64;
        for entry in self.kv_store.iter() {
            let mut kv = entry.write().unwrap_or_else(|e| e.into_inner());
            bytes += kv.set_dtype(dtype);
        }
        self.state_bytes = bytes;
    }

    fn set_ropes(&mut self, pos: usize) {
        self.rope_s_table.fill(pos, &self.inv_s[..self.hd / 2], &mut self.rope_s);
        self.rope_f_table.fill(pos, &self.inv_f[..self.ghd / 2], &mut self.rope_f);
    }

    /// PLE inputs of one token: `ctx` (`per_layer_model_projection` of its embedding, `L x P`)
    /// is scaled and normed in place; `out` receives the combined per-layer inputs.
    fn ple_combine(&self, token: Option<usize>, ctx: &mut [f32], out: &mut [f32], fast: bool) {
        let pscale = 1.0 / (self.d as f32).sqrt();
        let prow = token.map(|tok| self.ple.row(tok));
        let p = self.p;
        for l in 0..self.l {
            let pc = &mut ctx[l * p..(l + 1) * p];
            for v in pc.iter_mut() {
                *v *= pscale;
            }
            rms_in_place_mode(fast, pc, Some(&self.ple_norm), self.eps);
            if let Some(prow) = prow {
                for ((o, &c), &b) in out[l * p..(l + 1) * p].iter_mut().zip(pc.iter()).zip(&prow[l * p..(l + 1) * p]) {
                    *o = crate::kernels::bf16(b).mul_add(self.ple_scale, c) * std::f32::consts::FRAC_1_SQRT_2;
                }
            } else {
                for (o, &c) in out[l * p..(l + 1) * p].iter_mut().zip(pc.iter()) {
                    *o = c * std::f32::consts::FRAC_1_SQRT_2;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_layer(
        &mut self,
        proj: &mut Projector,
        pool: Option<&ThreadPool>,
        l: usize,
        pos: usize,
        fast: bool,
        t: &mut Timing,
    ) -> Result<()> {
        let eps = self.eps;
        let rows = proj.graphs[self.layers[l].g_qkv].output;
        rms_mode(fast, &self.hidden, Some(&self.layers[l].in_norm), &mut self.x, eps);
        proj.run(self.layers[l].g_qkv, &self.x, &mut self.qkv[..rows], t)?;
        let (h, hd) = (self.h, self.layers[l].hd);
        let rope = if self.layers[l].full { &self.rope_f } else { &self.rope_s };
        qkv_post(&self.layers[l], &self.kv_store, &mut self.qkv, h, rope, pos, eps, fast, self.kv_dtype);
        attention(
            &self.layers[l],
            &self.kv_store,
            self.spin.as_mut(),
            &self.qkv,
            pos,
            self.context,
            self.w,
            &mut self.att[..h * hd],
            &mut self.probs,
            fast,
            self.kv_dtype,
            pool,
        );
        let y = &self.layers[l];
        proj.run(y.g_o, &self.att[..h * hd], &mut self.o, t)?;
        rms_in_place_mode(fast, &mut self.o, Some(&y.post_attn), eps);
        for (v, &o) in self.hidden.iter_mut().zip(&self.o) {
            *v += o;
        }
        rms_mode(fast, &self.hidden, Some(&y.pre_ffn), &mut self.x, eps);
        if let Some(g) = y.g_ffn {
            proj.run_raw(g, &self.x, &mut self.o, t)?;
        } else {
            let ff = proj.graphs[y.g_gu].output / 2;
            proj.run(y.g_gu, &self.x, &mut self.gu[..2 * ff], t)?;
            if fast {
                crate::host_simd::geglu_fast(&self.gu[..ff], &self.gu[ff..2 * ff], &mut self.prod[..ff]);
            } else {
                for i in 0..ff {
                    self.prod[i] = gelu_tanh(self.gu[i]) * self.gu[ff + i];
                }
            }
            proj.run(y.g_down, &self.prod[..ff], &mut self.o, t)?;
        }
        rms_in_place_mode(fast, &mut self.o, Some(&y.post_ffn), eps);
        for (v, &o) in self.hidden.iter_mut().zip(&self.o) {
            *v += o;
        }
        proj.run(y.g_pg, &self.hidden, &mut self.pg, t)?;
        let p = self.p;
        if fast {
            crate::host_simd::gelu_mul_in_place_fast(&mut self.pg, &self.ple_in[l * p..(l + 1) * p]);
        } else {
            for (g, &i) in self.pg.iter_mut().zip(&self.ple_in[l * p..(l + 1) * p]) {
                *g = gelu_tanh(*g) * i;
            }
        }
        proj.run(y.g_pu, &self.pg, &mut self.pu, t)?;
        rms_in_place_mode(fast, &mut self.pu, Some(&y.post_ple), eps);
        for (v, &u) in self.hidden.iter_mut().zip(&self.pu) {
            *v = (*v + u) * y.scalar;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_prepared(
        &mut self,
        proj: &mut Projector,
        pool: Option<&ThreadPool>,
        ple_token: Option<usize>,
        pos: usize,
        plan: Option<&PromptPlan>,
        fast: bool,
        t: &mut Timing,
    ) -> Result<()> {
        proj.run(self.g_ple, &self.emb, &mut self.ple_ctx, t)?;
        let (mut ctx, mut pin) = (std::mem::take(&mut self.ple_ctx), std::mem::take(&mut self.ple_in));
        self.ple_combine(ple_token, &mut ctx, &mut pin, fast);
        (self.ple_ctx, self.ple_in) = (ctx, pin);
        self.hidden.copy_from_slice(&self.emb);
        self.set_ropes(pos);
        for l in 0..self.l {
            self.decode_layer(proj, pool, l, pos, fast, t)?;
            if let Some(ds) = plan.and_then(|p| p.deepstack(pos, l)) {
                for (h, &v) in self.hidden.iter_mut().zip(ds) {
                    *h += v;
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &mut self,
        proj: &mut Projector,
        pool: Option<&ThreadPool>,
        logits: &mut [f32],
        token: usize,
        pos: usize,
        plan: Option<&PromptPlan>,
        predict: bool,
        fast: bool,
        t: &mut Timing,
    ) -> Result<()> {
        let ple_token = if let Some(embed) = plan.and_then(|p| p.embed(pos)) {
            self.emb.copy_from_slice(embed);
            // Gemma-4 replaces multimodal placeholder tokens with pad (id 0) before the PLE lookup.
            Some(0)
        } else {
            self.c.lookup(token, &mut self.emb, self.embed_scale)?;
            Some(token)
        };
        self.forward_prepared(proj, pool, ple_token, pos, plan, fast, t)?;
        if predict {
            // The final softcap is monotonic; the scorer applies it, argmax does not need it.
            rms_mode(fast, &self.hidden, Some(&self.final_norm), &mut self.x, self.eps);
            proj.head(&self.x, logits, t)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_embed(
        &mut self,
        proj: &mut Projector,
        pool: Option<&ThreadPool>,
        logits: &mut [f32],
        embed: &[f32],
        pos: usize,
        predict: bool,
        fast: bool,
        t: &mut Timing,
    ) -> Result<()> {
        if embed.len() != self.d {
            return Err(Error::invalid(format!("embed width {} != model width {}", embed.len(), self.d)));
        }
        self.emb.copy_from_slice(embed);
        self.forward_prepared(proj, pool, Some(0), pos, None, fast, t)?;
        if predict {
            rms_mode(fast, &self.hidden, Some(&self.final_norm), &mut self.x, self.eps);
            proj.head(&self.x, logits, t)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_greedy(
        &mut self,
        proj: &mut Projector,
        pool: Option<&ThreadPool>,
        token: usize,
        pos: usize,
        plan: Option<&PromptPlan>,
        fast: bool,
        t: &mut Timing,
    ) -> Result<usize> {
        let ple_token = if let Some(embed) = plan.and_then(|p| p.embed(pos)) {
            self.emb.copy_from_slice(embed);
            // Gemma-4 replaces multimodal placeholder tokens with pad (id 0) before the PLE lookup.
            Some(0)
        } else {
            self.c.lookup(token, &mut self.emb, self.embed_scale)?;
            Some(token)
        };
        self.forward_prepared(proj, pool, ple_token, pos, plan, fast, t)?;
        rms_mode(fast, &self.hidden, Some(&self.final_norm), &mut self.x, self.eps);
        proj.head_argmax(&self.x, t)
    }

    /// Layers before the first KV-shared one; only they fill KV caches.
    fn split(&self) -> usize {
        self.layers.iter().position(|y| y.shared).unwrap_or(self.l)
    }

    /// Batched prefill of the layers before KV sharing (they fill the caches); the shared
    /// layers matter only for the last prompt token and run once with the decode graphs.
    #[allow(clippy::too_many_arguments)]
    fn prefill_chunk(
        &mut self,
        proj: &mut Projector,
        pool: Option<&ThreadPool>,
        tokens: &[usize],
        plan: Option<&PromptPlan>,
        p0: usize,
        fast: bool,
        t: &mut Timing,
    ) -> Result<()> {
        let n = tokens.len();
        let sfx = format!("_p{}", proj.prefill_seq);
        let split = self.split();
        let qkv_max = self.layers[..split].iter().map(|y| proj.graphs[y.g_qkv].output).max().unwrap_or(0);
        let (d, p, h, eps) = (self.d, self.p, self.h, self.eps);
        let lp = self.l * p;
        let mut hs = vec![0.0f32; n * d];
        let mut pc = vec![0.0f32; n * lp];
        let mut pi = vec![0.0f32; n * lp];
        let mut xs = vec![0.0f32; n * d];
        let mut q = vec![0.0f32; n * qkv_max];
        let mut a = vec![0.0f32; n * h * self.ghd];
        let mut o = vec![0.0f32; n * d];
        let mut gu = vec![0.0f32; n * self.gu.len()];
        let mut pr = vec![0.0f32; n * self.prod.len()];
        let mut pg = vec![0.0f32; n * p];
        let mut pu = vec![0.0f32; n * d];
        for (r, &tok) in tokens.iter().enumerate() {
            let dst = &mut hs[r * d..(r + 1) * d];
            if let Some(embed) = plan.and_then(|pl| pl.embed(p0 + r)) {
                dst.copy_from_slice(embed);
            } else {
                self.c.lookup(tok, dst, self.embed_scale)?;
            }
        }
        proj.run_batch(proj.id(&format!("ple_proj{sfx}"))?, &hs, n, &mut pc, t)?;
        for (r, &tok) in tokens.iter().enumerate() {
            let ple_tok = if plan.and_then(|pl| pl.embed(p0 + r)).is_some() { 0 } else { tok };
            self.ple_combine(Some(ple_tok), &mut pc[r * lp..(r + 1) * lp], &mut pi[r * lp..(r + 1) * lp], fast);
        }
        for l in 0..split {
            let b = format!("l{l:02}");
            let (gq, gg) = (proj.id(&format!("{b}_qkv{sfx}"))?, proj.id(&format!("{b}_gate_up{sfx}"))?);
            let (qw, ff) = (proj.graphs[gq].output, proj.graphs[gg].output / 2);
            let aw = h * self.layers[l].hd;
            for r in 0..n {
                rms_mode(
                    fast,
                    &hs[r * d..(r + 1) * d],
                    Some(&self.layers[l].in_norm),
                    &mut xs[r * d..(r + 1) * d],
                    eps,
                );
            }
            proj.run_batch(gq, &xs, n, &mut q, t)?;
            for pos in 0..n {
                self.set_ropes(p0 + pos);
                let row = &mut q[pos * qw..(pos + 1) * qw];
                let rope = if self.layers[l].full { &self.rope_f } else { &self.rope_s };
                qkv_post(&self.layers[l], &self.kv_store, row, h, rope, p0 + pos, eps, fast, self.kv_dtype);
                let out = &mut a[pos * aw..(pos + 1) * aw];
                attention(
                    &self.layers[l],
                    &self.kv_store,
                    self.spin.as_mut(),
                    row,
                    p0 + pos,
                    self.context,
                    self.w,
                    out,
                    &mut self.probs,
                    fast,
                    self.kv_dtype,
                    pool,
                );
            }
            let y = &self.layers[l];
            proj.run_batch(proj.id(&format!("{b}_o{sfx}"))?, &a, n, &mut o, t)?;
            for r in 0..n {
                let o_r = &mut o[r * d..(r + 1) * d];
                rms_in_place_mode(fast, o_r, Some(&y.post_attn), eps);
                for (v, &x) in hs[r * d..(r + 1) * d].iter_mut().zip(o_r.iter()) {
                    *v += x;
                }
                rms_mode(fast, &hs[r * d..(r + 1) * d], Some(&y.pre_ffn), &mut xs[r * d..(r + 1) * d], eps);
            }
            proj.run_batch(gg, &xs, n, &mut gu, t)?;
            for r in 0..n {
                if fast {
                    crate::host_simd::geglu_fast(
                        &gu[r * 2 * ff..r * 2 * ff + ff],
                        &gu[r * 2 * ff + ff..(r + 1) * 2 * ff],
                        &mut pr[r * ff..(r + 1) * ff],
                    );
                } else {
                    for i in 0..ff {
                        pr[r * ff + i] = gelu_tanh(gu[r * 2 * ff + i]) * gu[r * 2 * ff + ff + i];
                    }
                }
            }
            proj.run_batch(proj.id(&format!("{b}_down{sfx}"))?, &pr, n, &mut o, t)?;
            for r in 0..n {
                let o_r = &mut o[r * d..(r + 1) * d];
                rms_in_place_mode(fast, o_r, Some(&y.post_ffn), eps);
                for (v, &x) in hs[r * d..(r + 1) * d].iter_mut().zip(o_r.iter()) {
                    *v += x;
                }
            }
            proj.run_batch(proj.id(&format!("{b}_ple_gate{sfx}"))?, &hs, n, &mut pg, t)?;
            for r in 0..n {
                let pin = &pi[r * lp + l * p..r * lp + (l + 1) * p];
                if fast {
                    crate::host_simd::gelu_mul_in_place_fast(&mut pg[r * p..(r + 1) * p], pin);
                } else {
                    for (g, &i) in pg[r * p..(r + 1) * p].iter_mut().zip(pin) {
                        *g = gelu_tanh(*g) * i;
                    }
                }
            }
            proj.run_batch(proj.id(&format!("{b}_ple_up{sfx}"))?, &pg, n, &mut pu, t)?;
            for r in 0..n {
                let pu_r = &mut pu[r * d..(r + 1) * d];
                rms_in_place_mode(fast, pu_r, Some(&y.post_ple), eps);
                for (v, &u) in hs[r * d..(r + 1) * d].iter_mut().zip(pu_r.iter()) {
                    *v = (*v + u) * y.scalar;
                }
            }
            if let Some(pl) = plan.filter(|pl| pl.has_deepstack()) {
                for r in 0..n {
                    if let Some(ds) = pl.deepstack(p0 + r, l) {
                        for (v, &d_val) in hs[r * d..(r + 1) * d].iter_mut().zip(ds) {
                            *v += d_val;
                        }
                    }
                }
            }
        }
        self.hidden.copy_from_slice(&hs[(n - 1) * d..n * d]);
        self.ple_in.copy_from_slice(&pi[(n - 1) * lp..n * lp]);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_body(
        &mut self,
        proj: &mut Projector,
        pool: Option<&ThreadPool>,
        tokens: &[usize],
        plan: Option<&PromptPlan>,
        fast: bool,
        t: &mut Timing,
    ) -> Result<bool> {
        let sq = proj.prefill_seq;
        if sq == 0 || !proj.has(&format!("ple_proj_p{sq}")) {
            return Ok(false);
        }
        for (i, chunk) in tokens.chunks(sq).enumerate() {
            self.prefill_chunk(proj, pool, chunk, plan, i * sq, fast, t)?;
        }
        let last = tokens.len() - 1;
        self.set_ropes(last);
        for l in self.split()..self.l {
            self.decode_layer(proj, pool, l, last, fast, t)?;
            if let Some(ds) = plan.and_then(|p| p.deepstack(last, l)) {
                for (h, &v) in self.hidden.iter_mut().zip(ds) {
                    *h += v;
                }
            }
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prefill(
        &mut self,
        proj: &mut Projector,
        logits: &mut [f32],
        pool: Option<&ThreadPool>,
        tokens: &[usize],
        plan: Option<&PromptPlan>,
        fast: bool,
        t: &mut Timing,
    ) -> Result<bool> {
        if !self.prefill_body(proj, pool, tokens, plan, fast, t)? {
            return Ok(false);
        }
        rms_mode(fast, &self.hidden, Some(&self.final_norm), &mut self.x, self.eps);
        proj.head(&self.x, logits, t)?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prefill_greedy(
        &mut self,
        proj: &mut Projector,
        pool: Option<&ThreadPool>,
        tokens: &[usize],
        plan: Option<&PromptPlan>,
        fast: bool,
        t: &mut Timing,
    ) -> Result<Option<usize>> {
        if !self.prefill_body(proj, pool, tokens, plan, fast, t)? {
            return Ok(None);
        }
        rms_mode(fast, &self.hidden, Some(&self.final_norm), &mut self.x, self.eps);
        Ok(Some(proj.head_argmax(&self.x, t)?))
    }
}

/// q norm and RoPE in place for one `qkv` row; for a layer with its own cache, k norm and
/// RoPE, an unweighted v norm, and both stored in the ring slot of `pos`.
#[allow(clippy::too_many_arguments)]
fn qkv_post(
    y: &Layer,
    kv_store: &[RwLock<Gemma4LayerKv>],
    qkv: &mut [f32],
    heads: usize,
    rope: &Rope,
    pos: usize,
    eps: f32,
    fast: bool,
    kv_dtype: KvDtype,
) {
    let hd = y.hd;
    let (q, rest) = qkv.split_at_mut(heads * hd);
    for qi in q.chunks_exact_mut(hd) {
        rms_in_place_mode(fast, qi, Some(&y.q_norm), eps);
        rope.apply(qi);
    }
    if y.shared {
        return;
    }
    let row = y.kvh * hd;
    let (k, v) = rest.split_at_mut(row);
    for ki in k.chunks_exact_mut(hd) {
        rms_in_place_mode(fast, ki, Some(&y.k_norm), eps);
        rope.apply(ki);
    }
    for vi in v[..row].chunks_exact_mut(hd) {
        rms_in_place_mode(fast, vi, None, eps);
    }
    let slot_idx = pos % y.slots;
    let mut kv = kv_store[y.kv_idx].write().unwrap_or_else(|e| e.into_inner());
    kv.write_slot(slot_idx, k, &v[..row], kv_dtype);
}

/// Attention of layer `y`'s query heads over its KV source layer's head-major ring buffer:
/// the whole context for global layers, the last `window` positions for sliding ones, unscaled scores.
#[allow(clippy::too_many_arguments)]
fn attention(
    y: &Layer,
    kv_store: &[RwLock<Gemma4LayerKv>],
    spin: Option<&mut Gemma4SpinPool>,
    q: &[f32],
    pos: usize,
    context: usize,
    window: usize,
    out: &mut [f32],
    probs: &mut [f32],
    fast: bool,
    kv_dtype: KvDtype,
    pool: Option<&ThreadPool>,
) {
    let (hd, kvh) = (y.hd, y.kvh);
    let window = if y.full { context } else { window };
    let count = (pos + 1).min(window);
    if fast && count >= 16
        && let Some(spin) = spin
    {
        spin.attend(y.kv_idx, kv_dtype, q, pos, window, out);
        return;
    }
    let kvl = kv_store[y.kv_idx].read().unwrap_or_else(|e| e.into_inner());
    let heads = out.len() / hd;
    let group = heads / kvh;
    let block = kvl.slots * hd;
    match kv_dtype {
        KvDtype::Fp32 if !fast => {
            for_heads(pool, out, hd, probs, context, |i, o, p| {
                let g = i / group;
                attend(
                    &q[i * hd..(i + 1) * hd],
                    &kvl.k[g * block..(g + 1) * block],
                    &kvl.v[g * block..(g + 1) * block],
                    hd,
                    kvl.slots,
                    pos,
                    window,
                    1.0,
                    p,
                    o,
                );
            });
        }
        KvDtype::Fp32 => {
            for g in 0..kvh {
                attend_f32_ring_scaled(
                    &q[g * group * hd..(g + 1) * group * hd],
                    &kvl.k[g * block..(g + 1) * block],
                    &kvl.v[g * block..(g + 1) * block],
                    kvl.slots,
                    pos,
                    window,
                    hd,
                    1.0,
                    &mut probs[..group * count],
                    &mut out[g * group * hd..(g + 1) * group * hd],
                );
            }
        }
        KvDtype::Bf16 => {
            for g in 0..kvh {
                attend_bf16_ring_scaled(
                    &q[g * group * hd..(g + 1) * group * hd],
                    &kvl.k_bf16[g * block..(g + 1) * block],
                    &kvl.v_bf16[g * block..(g + 1) * block],
                    kvl.slots,
                    pos,
                    window,
                    hd,
                    1.0,
                    fast,
                    &mut probs[..group * count],
                    &mut out[g * group * hd..(g + 1) * group * hd],
                );
            }
        }
        KvDtype::Int8 => {
            for g in 0..kvh {
                attend_q8_ring_scaled(
                    &q[g * group * hd..(g + 1) * group * hd],
                    &kvl.k_i8[g * block..(g + 1) * block],
                    &kvl.ks[g * kvl.slots..(g + 1) * kvl.slots],
                    &kvl.v_i8[g * block..(g + 1) * block],
                    &kvl.vs[g * kvl.slots..(g + 1) * kvl.slots],
                    kvl.slots,
                    pos,
                    window,
                    hd,
                    1.0,
                    fast,
                    &mut probs[..group * count],
                    &mut out[g * group * hd..(g + 1) * group * hd],
                );
            }
        }
    }
}
