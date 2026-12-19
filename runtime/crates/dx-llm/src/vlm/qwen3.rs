// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Qwen3 dense decoder (the Qwen3-VL-2B text model).

use super::math::{Rope, RopeTable, attend_mode, rms_in_place_mode, rms_mode, silu};
use super::prefill::{self, Attention, PrefillSets, prefault};
use super::{Common, Projector, for_heads};
use crate::kernels::{attend_bf16_ring_scaled, attend_q8_ring_scaled, f32_to_bf16, quant_row_i8};
use crate::multimodal::PromptPlan;
use crate::{Error, KvDtype, Result, Timing};
use rayon::ThreadPool;
use std::path::Path;

struct Layer {
    in_norm: Vec<f32>,
    post_norm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    g_qkv: usize,
    g_o: usize,
    g_gu: usize,
    g_down: usize,
    /// Fused feed-forward graph replacing `gate_up` and `down` in decoding.
    g_ffn: Option<usize>,
    k: Vec<f32>,
    v: Vec<f32>,
    k_bf16: Vec<u16>,
    v_bf16: Vec<u16>,
    k_i8: Vec<i8>,
    v_i8: Vec<i8>,
    ks: Vec<f32>,
    vs: Vec<f32>,
}

#[derive(Clone, Copy)]
struct Shape {
    h: usize,
    kv: usize,
    hd: usize,
    eps: f32,
    context: usize,
}

/// q/k norms and RoPE for one `qkv` row at `pos`, k/v stored in the cache, then causal
/// attention of every head into `att`.
#[allow(clippy::too_many_arguments)]
fn attention(
    s: Shape,
    y: &mut Layer,
    qkv: &mut [f32],
    pos: usize,
    att: &mut [f32],
    rope: &Rope,
    probs: &mut [f32],
    fast: bool,
    kv_dtype: KvDtype,
    pool: Option<&ThreadPool>,
) {
    let (h, kv, hd, ctx) = (s.h, s.kv, s.hd, s.context);
    let (q, rest) = qkv.split_at_mut(h * hd);
    let (k, v) = rest.split_at_mut(kv * hd);
    for qi in q.chunks_exact_mut(hd) {
        rms_in_place_mode(fast, qi, Some(&y.q_norm), s.eps);
        rope.apply(qi);
    }
    for ki in k.chunks_exact_mut(hd) {
        rms_in_place_mode(fast, ki, Some(&y.k_norm), s.eps);
        rope.apply(ki);
    }
    let scale = 1.0 / (hd as f32).sqrt();
    let group = h / kv;
    match kv_dtype {
        KvDtype::Fp32 => {
            y.k[pos * kv * hd..(pos + 1) * kv * hd].copy_from_slice(k);
            y.v[pos * kv * hd..(pos + 1) * kv * hd].copy_from_slice(&v[..kv * hd]);
            let (keys, values, q) = (&y.k, &y.v, &*q);
            for_heads(pool, &mut att[..h * hd], hd, probs, ctx, |i, out, p| {
                let g = i / group * hd;
                attend_mode(
                    fast,
                    &q[i * hd..(i + 1) * hd],
                    &keys[g..],
                    &values[g..],
                    kv * hd,
                    ctx,
                    pos,
                    ctx,
                    scale,
                    p,
                    out,
                );
            });
        }
        KvDtype::Bf16 => {
            let block = ctx * hd;
            for g in 0..kv {
                let off = g * block + pos * hd;
                for (d, &s) in y.k_bf16[off..off + hd].iter_mut().zip(&k[g * hd..(g + 1) * hd]) {
                    *d = f32_to_bf16(s);
                }
                for (d, &s) in y.v_bf16[off..off + hd].iter_mut().zip(&v[g * hd..(g + 1) * hd]) {
                    *d = f32_to_bf16(s);
                }
            }
            let (keys, values, q) = (&y.k_bf16, &y.v_bf16, &*q);
            let run_group = |g: usize, os: &mut [f32], gp: &mut [f32]| {
                attend_bf16_ring_scaled(
                    &q[g * group * hd..(g + 1) * group * hd],
                    &keys[g * block..(g + 1) * block],
                    &values[g * block..(g + 1) * block],
                    ctx,
                    pos,
                    ctx,
                    hd,
                    scale,
                    fast,
                    gp,
                    os,
                );
            };
            match pool.filter(|_| kv >= 2 && pos + 1 >= 64) {
                Some(pool) => {
                    use rayon::prelude::*;
                    pool.install(|| {
                        att[..h * hd]
                            .par_chunks_mut(group * hd)
                            .zip(probs[..h * ctx].par_chunks_mut(group * ctx))
                            .enumerate()
                            .for_each(|(g, (os, gp))| run_group(g, os, gp));
                    });
                }
                None => {
                    for (g, (os, gp)) in
                        att[..h * hd].chunks_mut(group * hd).zip(probs[..h * ctx].chunks_mut(group * ctx)).enumerate()
                    {
                        run_group(g, os, gp);
                    }
                }
            }
        }
        KvDtype::Int8 => {
            let block = ctx * hd;
            for g in 0..kv {
                let s_off = g * ctx + pos;
                let r_off = g * block + pos * hd;
                y.ks[s_off] = quant_row_i8(&k[g * hd..(g + 1) * hd], &mut y.k_i8[r_off..r_off + hd]);
                y.vs[s_off] = quant_row_i8(&v[g * hd..(g + 1) * hd], &mut y.v_i8[r_off..r_off + hd]);
            }
            let (keys, ks, values, vs, q) = (&y.k_i8, &y.ks, &y.v_i8, &y.vs, &*q);
            let run_group = |g: usize, os: &mut [f32], gp: &mut [f32]| {
                attend_q8_ring_scaled(
                    &q[g * group * hd..(g + 1) * group * hd],
                    &keys[g * block..(g + 1) * block],
                    &ks[g * ctx..(g + 1) * ctx],
                    &values[g * block..(g + 1) * block],
                    &vs[g * ctx..(g + 1) * ctx],
                    ctx,
                    pos,
                    ctx,
                    hd,
                    scale,
                    fast,
                    gp,
                    os,
                );
            };
            match pool.filter(|_| kv >= 2 && pos + 1 >= 64) {
                Some(pool) => {
                    use rayon::prelude::*;
                    pool.install(|| {
                        att[..h * hd]
                            .par_chunks_mut(group * hd)
                            .zip(probs[..h * ctx].par_chunks_mut(group * ctx))
                            .enumerate()
                            .for_each(|(g, (os, gp))| run_group(g, os, gp));
                    });
                }
                None => {
                    for (g, (os, gp)) in
                        att[..h * hd].chunks_mut(group * hd).zip(probs[..h * ctx].chunks_mut(group * ctx)).enumerate()
                    {
                        run_group(g, os, gp);
                    }
                }
            }
        }
    }
}

pub struct Qwen3 {
    c: Common,
    pub d: usize,
    f: usize,
    h: usize,
    kv: usize,
    hd: usize,
    eps: f32,
    context: usize,
    pub vocab: usize,
    pub eos: Vec<i64>,
    pub state_bytes: u64,
    kv_dtype: KvDtype,
    layers: Vec<Layer>,
    final_norm: Vec<f32>,
    inv: Vec<f32>,
    rope_table: RopeTable,
    hidden: Vec<f32>,
    x: Vec<f32>,
    qkv: Vec<f32>,
    att: Vec<f32>,
    o: Vec<f32>,
    gu: Vec<f32>,
    prod: Vec<f32>,
    probs: Vec<f32>,
    rope: Rope,
    prefill: PrefillSets,
}

impl Qwen3 {
    pub fn open(pack: &Path, proj: &Projector, context: usize, workers: usize) -> Result<Self> {
        let mut c = Common::open(pack)?;
        let d = &c.dims;
        let (l, dm, f, h, kv, hd) = (
            d.usize("layers")?,
            d.usize("width")?,
            d.usize("ffn")?,
            d.usize("heads")?,
            d.usize("kv_heads")?,
            d.usize("head_dim")?,
        );
        let (eps, vocab, eos) = (d.f32("eps")?, d.usize("vocab")?, d.list("eos")?);
        let mut layers = Vec::with_capacity(l);
        let mut state_bytes = 0;
        for i in 0..l {
            let (in_norm, post_norm, q_norm, k_norm) = (c.take(dm)?, c.take(dm)?, c.take(hd)?, c.take(hd)?);
            let id = |s: &str| proj.id(&format!("l{i:02}_{s}"));
            let cache = context * kv * hd;
            state_bytes += 2 * cache as u64 * 4;
            layers.push(Layer {
                in_norm,
                post_norm,
                q_norm,
                k_norm,
                g_qkv: id("qkv")?,
                g_o: id("o")?,
                g_gu: id("gate_up")?,
                g_down: id("down")?,
                g_ffn: proj.fused_ffn(i),
                k: prefault(cache, 0.0),
                v: prefault(cache, 0.0),
                k_bf16: Vec::new(),
                v_bf16: Vec::new(),
                k_i8: Vec::new(),
                v_i8: Vec::new(),
                ks: Vec::new(),
                vs: Vec::new(),
            });
        }
        let (final_norm, inv) = (c.take(dm)?, c.take(hd / 2)?);
        c.finish()?;
        let rope_table = RopeTable::new(&inv, context);
        let prefill =
            PrefillSets::open(proj, layers.iter().map(|y| (y.g_qkv, y.g_o)), dm, f, inv.len(), context, workers)?;
        Ok(Self {
            c,
            d: dm,
            f,
            h,
            kv,
            hd,
            eps,
            context,
            vocab,
            eos,
            state_bytes,
            kv_dtype: KvDtype::Fp32,
            layers,
            final_norm,
            inv,
            rope_table,
            hidden: vec![0.0; dm],
            x: vec![0.0; dm],
            qkv: vec![0.0; (h + 2 * kv) * hd],
            att: vec![0.0; h * hd],
            o: vec![0.0; dm],
            gu: vec![0.0; 2 * f],
            prod: vec![0.0; f],
            probs: prefault(h * context, 0.0),
            rope: Rope::default(),
            prefill,
        })
    }

    pub fn set_kv_dtype(&mut self, dtype: KvDtype) {
        if self.kv_dtype == dtype {
            return;
        }
        self.kv_dtype = dtype;
        let cache = self.context * self.kv * self.hd;
        let scales = self.context * self.kv;
        let mut bytes = 0u64;
        for y in &mut self.layers {
            y.k = Vec::new();
            y.v = Vec::new();
            y.k_bf16 = Vec::new();
            y.v_bf16 = Vec::new();
            y.k_i8 = Vec::new();
            y.v_i8 = Vec::new();
            y.ks = Vec::new();
            y.vs = Vec::new();
            match dtype {
                KvDtype::Fp32 => {
                    y.k = prefault(cache, 0.0);
                    y.v = prefault(cache, 0.0);
                    bytes += 2 * cache as u64 * 4;
                }
                KvDtype::Bf16 => {
                    y.k_bf16 = prefault(cache, 0);
                    y.v_bf16 = prefault(cache, 0);
                    bytes += 2 * cache as u64 * 2;
                }
                KvDtype::Int8 => {
                    y.k_i8 = prefault(cache, 0);
                    y.v_i8 = prefault(cache, 0);
                    y.ks = prefault(scales, 0.0);
                    y.vs = prefault(scales, 0.0);
                    bytes += 2 * cache as u64 + 2 * scales as u64 * 4;
                }
            }
        }
        self.state_bytes = bytes;
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_hidden(
        &mut self,
        proj: &mut Projector,
        pool: Option<&ThreadPool>,
        pos: usize,
        plan: Option<&PromptPlan>,
        fast: bool,
        t: &mut Timing,
    ) -> Result<()> {
        self.rope_table.fill(pos, &self.inv, &mut self.rope);
        let s = self.shape();
        for (l, y) in self.layers.iter_mut().enumerate() {
            rms_mode(fast, &self.hidden, Some(&y.in_norm), &mut self.x, s.eps);
            proj.run(y.g_qkv, &self.x, &mut self.qkv, t)?;
            attention(s, y, &mut self.qkv, pos, &mut self.att, &self.rope, &mut self.probs, fast, self.kv_dtype, pool);
            proj.run(y.g_o, &self.att, &mut self.o, t)?;
            for (h, &o) in self.hidden.iter_mut().zip(&self.o) {
                *h += o;
            }
            rms_mode(fast, &self.hidden, Some(&y.post_norm), &mut self.x, s.eps);
            if let Some(g) = y.g_ffn {
                proj.run_raw(g, &self.x, &mut self.o, t)?;
            } else {
                // A two-plane `gate_up` listed in raw.txt returns real gate and up values from the
                // raw normed state (Projector::run sends it through run_raw).
                proj.run(y.g_gu, &self.x, &mut self.gu, t)?;
                let f = self.f;
                if fast {
                    crate::kernels::swiglu_lfm3(&self.gu[..f], &self.gu[f..], &mut self.prod[..f]);
                } else {
                    for i in 0..f {
                        self.prod[i] = silu(self.gu[i]) * self.gu[f + i];
                    }
                }
                proj.run(y.g_down, &self.prod, &mut self.o, t)?;
            }
            for (h, &o) in self.hidden.iter_mut().zip(&self.o) {
                *h += o;
            }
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
        if let Some(embed) = plan.and_then(|p| p.embed(pos)) {
            self.hidden.copy_from_slice(embed);
        } else {
            self.c.lookup(token, &mut self.hidden, 1.0)?;
        }
        self.forward_hidden(proj, pool, pos, plan, fast, t)?;
        if predict {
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
        self.hidden.copy_from_slice(embed);
        self.forward_hidden(proj, pool, pos, None, fast, t)?;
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
        if let Some(embed) = plan.and_then(|p| p.embed(pos)) {
            self.hidden.copy_from_slice(embed);
        } else {
            self.c.lookup(token, &mut self.hidden, 1.0)?;
        }
        self.forward_hidden(proj, pool, pos, plan, fast, t)?;
        rms_mode(fast, &self.hidden, Some(&self.final_norm), &mut self.x, self.eps);
        proj.head_argmax(&self.x, t)
    }

    fn shape(&self) -> Shape {
        Shape { h: self.h, kv: self.kv, hd: self.hd, eps: self.eps, context: self.context }
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_body(
        &mut self,
        proj: &mut Projector,
        pool: Option<&ThreadPool>,
        options: prefill::Options,
        tokens: &[usize],
        plan: Option<&PromptPlan>,
        fast: bool,
        t: &mut Timing,
    ) -> Result<bool> {
        let s = self.shape();
        if self.prefill.max_rows() == 0 {
            return Ok(false);
        }
        let (d, f, qkv_w, att_w) = (self.d, self.f, self.qkv.len(), self.att.len());
        self.prefill.for_chunks(tokens, options, |p, chunk, p0| {
            let n = chunk.len();
            p.embed_planned(&self.c, chunk, plan, d, &self.rope_table, &self.inv, p0)?;
            for (l, y) in self.layers.iter_mut().enumerate() {
                let graphs = p.layers[l];
                p.normalize(n, &y.in_norm, s.eps, fast, pool);
                let qkv = &mut p.input[..n * qkv_w];
                let mixed = &mut p.mixed[..n * att_w];
                proj.run_qwen_batch(graphs.input, &p.norm[..n * d], n, qkv, pool, t)?;
                if options.reference || self.kv_dtype != KvDtype::Fp32 {
                    for (r, (q, out)) in qkv.chunks_exact_mut(qkv_w).zip(mixed.chunks_exact_mut(att_w)).enumerate() {
                        attention(
                            s,
                            y,
                            q,
                            p0 + r,
                            out,
                            &p.ropes[r],
                            &mut self.probs,
                            fast,
                            self.kv_dtype,
                            pool,
                        );
                    }
                } else {
                    Attention { heads: s.h, kv: s.kv, hd: s.hd, eps: s.eps, context: s.context, gated: false, fast }
                        .run(
                            qkv,
                            (&y.q_norm, &y.k_norm),
                            (&mut y.k, &mut y.v),
                            mixed,
                            &mut p.probs,
                            &p.ropes[..n],
                            p0,
                            pool,
                        );
                }
                proj.run_qwen_batch(graphs.output, mixed, n, &mut p.out[..n * d], pool, t)?;
                p.residual(n * d);
                p.normalize(n, &y.post_norm, s.eps, fast, pool);
                p.ffn(proj, pool, graphs.ffn, d, f, n, fast, t)?;
                p.residual(n * d);
                p.add_deepstack(plan, l, d, n, p0);
            }
            self.hidden.copy_from_slice(&p.hidden[(n - 1) * d..n * d]);
            Ok(())
        })?;
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prefill(
        &mut self,
        proj: &mut Projector,
        logits: &mut [f32],
        pool: Option<&ThreadPool>,
        options: prefill::Options,
        tokens: &[usize],
        plan: Option<&PromptPlan>,
        fast: bool,
        t: &mut Timing,
    ) -> Result<bool> {
        if !self.prefill_body(proj, pool, options, tokens, plan, fast, t)? {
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
        options: prefill::Options,
        tokens: &[usize],
        plan: Option<&PromptPlan>,
        fast: bool,
        t: &mut Timing,
    ) -> Result<Option<usize>> {
        if !self.prefill_body(proj, pool, options, tokens, plan, fast, t)? {
            return Ok(None);
        }
        rms_mode(fast, &self.hidden, Some(&self.final_norm), &mut self.x, self.eps);
        Ok(Some(proj.head_argmax(&self.x, t)?))
    }
}
