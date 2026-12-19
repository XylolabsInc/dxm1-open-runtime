// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Zero-futex spinning worker pool for short-context per-row symmetric INT8-KV attention in 100% safe Rust.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::KvDtype;
use crate::kernels::{
    attend_bf16_ring_scaled, attend_f32_ring_scaled, attend_lfm3_group_local, attend_q8_ring_scaled, attend_q8_slice,
    f32_to_bf16, quant_row_i8, rms_in_place_fast, rotate,
};

/// Wall-clock spin window (15 ms) before parking cleanly on the condvar (covers 2.5-10 ms NPU layers & LM head).
const SPIN_PARK_MS: u64 = 15;
/// Hard wall-clock bound for worker completion loops so a wedged worker cannot deadlock decode forever.
const WORKER_WAIT_TIMEOUT: Duration = Duration::from_secs(30);

/// Sets a shared panic flag on unwind so the coordinator never deadlocks waiting for a dead worker.
struct PanicGuard<'a>(&'a AtomicBool);

impl Drop for PanicGuard<'_> {
    fn drop(&mut self) {
        if thread::panicking() {
            self.0.store(true, Ordering::SeqCst);
        }
    }
}

/// Spin until `done >= target`, aborting promptly if any worker panicked or `timeout` elapses.
fn wait_workers_done(done: &AtomicU32, panicked: &AtomicBool, target: u32, timeout: Duration, label: &str) {
    let mut spins = 0u32;
    let mut started: Option<Instant> = None;
    while done.load(Ordering::Acquire) < target {
        if panicked.load(Ordering::Acquire) {
            panic!("{label}: worker thread panicked during attention step");
        }
        spins = spins.wrapping_add(1);
        if (spins & 4095) == 0 {
            let t0 = *started.get_or_insert_with(Instant::now);
            if t0.elapsed() >= timeout {
                panic!(
                    "{label}: timed out after {:?} waiting for workers ({}/{target} done)",
                    timeout,
                    done.load(Ordering::Acquire)
                );
            }
            thread::yield_now();
        } else {
            std::hint::spin_loop();
        }
    }
    if panicked.load(Ordering::Acquire) {
        panic!("{label}: worker thread panicked during attention step");
    }
}

#[repr(align(64))]
#[derive(Debug)]
struct Aligned<T>(T);

#[inline(always)]
fn pack_f32x2(a: f32, b: f32) -> u64 {
    u64::from(a.to_bits()) | (u64::from(b.to_bits()) << 32)
}

#[inline(always)]
fn unpack_f32x2(u: u64) -> (f32, f32) {
    (f32::from_bits(u as u32), f32::from_bits((u >> 32) as u32))
}

#[inline(always)]
fn pack_i8x4(q: &[i8; 4]) -> u32 {
    u32::from_le_bytes([q[0] as u8, q[1] as u8, q[2] as u8, q[3] as u8])
}

#[inline(always)]
fn unpack_i8x4(u: u32) -> [i8; 4] {
    let b = u.to_le_bytes();
    [b[0] as i8, b[1] as i8, b[2] as i8, b[3] as i8]
}

#[derive(Clone, Copy, Debug)]
struct ShardSpec {
    kv_start: usize,
    kv_count: usize,
    q_start: usize,
    q_count: usize,
    /// When a single KV head is split across multiple workers, `split_kv` selects the
    /// query subrange within that KV group.
    split_kv: bool,
}

#[derive(Debug)]
struct Shared {
    epoch: Aligned<AtomicU64>,
    done: Aligned<AtomicU32>,
    parked: AtomicU32,
    stop: AtomicBool,
    panicked: AtomicBool,
    layer: AtomicU32,
    pos: AtomicU32,
    do_rope: AtomicBool,
    use_o_scale: AtomicBool,
    /// Packed f32 pairs for worker queries, pre-RoPE keys, outputs, and rotary cos/sin.
    q_buf: Vec<AtomicU64>,
    k_buf: Vec<AtomicU64>,
    /// Packed i8 quads (4 per AtomicU32) + per-head scale for pre-quantized keys and values.
    k_i8_buf: Vec<AtomicU32>,
    ks_buf: Vec<AtomicU32>,
    v_buf: Vec<AtomicU64>,
    o_buf: Vec<AtomicU64>,
    rot_buf: Vec<AtomicU64>,
    /// Optional per-attention-layer `[q_norm (hd), k_norm (hd)]` weights (immutable after init).
    qk_norms: Vec<f32>,
    qk_eps: f32,
    /// Optional per-attention-layer mega `o_proj` input scales (`q_heads * hd` per attention layer, immutable).
    o_scales: Vec<f32>,
    mu: Mutex<()>,
    cv: Condvar,
}

/// Persistent per-row INT8-KV attention pool with sub-microsecond atomic wakeup and zero `unsafe`.
#[derive(Debug)]
pub struct SpinKvPool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    epoch: u64,
    last_rot_pos: usize,
    block: usize,
    sblock: usize,
    layers: usize,
    context: usize,
    kv_heads: usize,
    q_heads: usize,
    head_dim: usize,
    shard0: ShardSpec,
    worker_kv_start: usize,
    k0: Vec<i8>,
    v0: Vec<i8>,
    ks0: Vec<f32>,
    vs0: Vec<f32>,
    probs0: Vec<f32>,
    q0_rot: Vec<f32>,
    k0_rot: Vec<f32>,
    q_tmp: Vec<i8>,
    q0_off: usize,
    q0_len: usize,
    /// Maps global layer index -> compact attention-layer index (`usize::MAX` for conv layers).
    layer_map: Vec<usize>,
}

impl SpinKvPool {
    /// Build a pool with `threads` total participants (main thread + `threads - 1` workers).
    /// Returns `None` if fewer than 2 threads are requested or there are no attention layers.
    #[cfg(test)]
    pub fn new(
        convolution: &[bool],
        context: usize,
        kv_heads: usize,
        q_heads: usize,
        head_dim: usize,
        threads: usize,
    ) -> Option<Self> {
        Self::new_with_qknorm(convolution, context, kv_heads, q_heads, head_dim, threads, Vec::new(), 0.0)
    }

    /// Build a pool with optional per-attention-layer Q/K RMSNorm weights (`2 * head_dim` per attention layer).
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_qknorm(
        convolution: &[bool],
        context: usize,
        kv_heads: usize,
        q_heads: usize,
        head_dim: usize,
        threads: usize,
        qk_norms: Vec<f32>,
        qk_eps: f32,
    ) -> Option<Self> {
        Self::new_with_scales(convolution, context, kv_heads, q_heads, head_dim, threads, qk_norms, qk_eps, Vec::new())
    }

    /// Build a pool with optional per-attention-layer Q/K RMSNorm weights and mega `o_proj` input scales.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_scales(
        convolution: &[bool],
        context: usize,
        kv_heads: usize,
        q_heads: usize,
        head_dim: usize,
        threads: usize,
        qk_norms: Vec<f32>,
        qk_eps: f32,
        o_scales: Vec<f32>,
    ) -> Option<Self> {
        let mut layer_map = vec![usize::MAX; convolution.len()];
        let mut attn_layers = 0usize;
        for (i, &is_conv) in convolution.iter().enumerate() {
            if !is_conv {
                layer_map[i] = attn_layers;
                attn_layers += 1;
            }
        }
        if threads == 0
            || attn_layers == 0
            || kv_heads == 0
            || q_heads == 0
            || head_dim == 0
            || !head_dim.is_multiple_of(4)
        {
            return None;
        }
        let group = q_heads / kv_heads;
        let specs = plan_shards(kv_heads, q_heads, threads);
        if specs.is_empty() {
            return None;
        }
        let num_workers = specs.len() - 1;
        let shared = Arc::new(Shared {
            epoch: Aligned(AtomicU64::new(0)),
            done: Aligned(AtomicU32::new(0)),
            parked: AtomicU32::new(0),
            stop: AtomicBool::new(false),
            panicked: AtomicBool::new(false),
            layer: AtomicU32::new(0),
            pos: AtomicU32::new(0),
            do_rope: AtomicBool::new(false),
            use_o_scale: AtomicBool::new(false),
            q_buf: (0..(q_heads * head_dim) / 2).map(|_| AtomicU64::new(0)).collect(),
            k_buf: (0..(kv_heads * head_dim) / 2).map(|_| AtomicU64::new(0)).collect(),
            k_i8_buf: (0..(kv_heads * head_dim) / 4).map(|_| AtomicU32::new(0)).collect(),
            ks_buf: (0..kv_heads).map(|_| AtomicU32::new(0)).collect(),
            v_buf: (0..(kv_heads * head_dim) / 2).map(|_| AtomicU64::new(0)).collect(),
            o_buf: (0..(q_heads * head_dim) / 2).map(|_| AtomicU64::new(0)).collect(),
            rot_buf: (0..head_dim / 2).map(|_| AtomicU64::new(0)).collect(),
            qk_norms,
            qk_eps,
            o_scales,
            mu: Mutex::new(()),
            cv: Condvar::new(),
        });

        let block = context * head_dim + 64;
        let sblock = context + 16;
        let mut workers = Vec::with_capacity(num_workers);
        for &spec in &specs[1..] {
            let s = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name("dx-spinkv".into())
                .spawn(move || worker_loop(s, spec, attn_layers, context, head_dim, group, block, sblock))
                .ok()?;
            workers.push(handle);
        }

        let shard0 = specs[0];
        let worker_kv_start = if shard0.split_kv { 0 } else { shard0.kv_count };
        let k0 = vec![0i8; attn_layers * shard0.kv_count * block];
        let v0 = vec![0i8; attn_layers * shard0.kv_count * block];
        let ks0 = vec![0.0f32; attn_layers * shard0.kv_count * sblock];
        let vs0 = vec![0.0f32; attn_layers * shard0.kv_count * sblock];
        let max_g = if shard0.split_kv { shard0.q_count } else { group };
        let probs0 = vec![0.0f32; max_g * context];
        let q0_rot = vec![0.0f32; shard0.q_count * head_dim];
        let k0_rot = vec![0.0f32; head_dim];
        let q_tmp = vec![0i8; head_dim];

        Some(Self {
            shared,
            workers,
            epoch: 0,
            last_rot_pos: usize::MAX,
            block,
            sblock,
            layers: attn_layers,
            context,
            kv_heads,
            q_heads,
            head_dim,
            shard0,
            worker_kv_start,
            k0,
            v0,
            ks0,
            vs0,
            probs0,
            q0_rot,
            k0_rot,
            q_tmp,
            q0_off: shard0.q_start * head_dim,
            q0_len: shard0.q_count * head_dim,
            layer_map,
        })
    }

    /// Store pre-rotated `(keys, values)` at `(layer_index, position)` and compute causal INT8-KV attention.
    pub fn step_attend(
        &mut self,
        layer_index: usize,
        position: usize,
        queries: &[f32],
        keys: &[f32],
        values: &[f32],
        out: &mut [f32],
    ) {
        self.step_attend_inner(layer_index, position, queries, keys, values, None, &[], out, None);
    }

    /// Apply rotary `(cos, sin)` in parallel across main thread and workers, store `(keys, values)` at
    /// `(layer_index, position)`, and compute causal INT8-KV attention.
    #[allow(clippy::too_many_arguments)]
    pub fn step_attend_rope(
        &mut self,
        layer_index: usize,
        position: usize,
        queries: &[f32],
        keys: &[f32],
        values: &[f32],
        cos: &[f32],
        sin: &[f32],
        out: &mut [f32],
    ) {
        self.step_attend_inner(layer_index, position, queries, keys, values, Some((cos, sin)), &[], out, None);
    }

    /// Like [`Self::step_attend_rope`], multiplying the attention output elementwise by `o_scale`
    /// (when non-empty) directly as it is written to `out` (eliminating an intermediate copy).
    #[allow(dead_code, clippy::too_many_arguments)]
    pub fn step_attend_rope_scaled(
        &mut self,
        layer_index: usize,
        position: usize,
        queries: &[f32],
        keys: &[f32],
        values: &[f32],
        cos: &[f32],
        sin: &[f32],
        o_scale: &[f32],
        out: &mut [f32],
    ) {
        self.step_attend_inner(layer_index, position, queries, keys, values, Some((cos, sin)), o_scale, out, None);
    }

    /// Like [`Self::step_attend_rope_scaled`], also copying `h_src` into `h_dst` right after waking
    /// worker threads so the residual copy overlaps with worker attention.
    #[allow(clippy::too_many_arguments)]
    pub fn step_attend_rope_scaled_with_copy(
        &mut self,
        layer_index: usize,
        position: usize,
        queries: &[f32],
        keys: &[f32],
        values: &[f32],
        cos: &[f32],
        sin: &[f32],
        o_scale: &[f32],
        out: &mut [f32],
        h_src: &[f32],
        h_dst: &mut [f32],
    ) {
        self.step_attend_inner(
            layer_index,
            position,
            queries,
            keys,
            values,
            Some((cos, sin)),
            o_scale,
            out,
            Some((h_src, h_dst)),
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn step_attend_inner(
        &mut self,
        layer_index: usize,
        position: usize,
        queries: &[f32],
        keys: &[f32],
        values: &[f32],
        rope: Option<(&[f32], &[f32])>,
        o_scale: &[f32],
        out: &mut [f32],
        h_copy: Option<(&[f32], &mut [f32])>,
    ) {
        let al = self.layer_map[layer_index];
        debug_assert!(al < self.layers && position < self.context);
        let hd = self.head_dim;
        let q0_end = self.q0_off + self.q0_len;
        let kv_start = self.worker_kv_start;
        let kv_off = kv_start * hd;
        let kv_end = self.kv_heads * hd;

        if !self.workers.is_empty() {
            if self.shared.panicked.load(Ordering::Acquire) {
                panic!("dx-spinkv: worker thread panicked in a previous step");
            }
            // Publish worker inputs: packed AtomicU64 (f32x2) for queries/pre-RoPE keys,
            // and packed AtomicU32 (i8x4) + scale for quantized values (and non-RoPE keys).
            for (slot, pair) in self.shared.q_buf[q0_end / 2..(self.q_heads * hd) / 2]
                .iter()
                .zip(queries[q0_end..self.q_heads * hd].as_chunks::<2>().0)
            {
                slot.store(pack_f32x2(pair[0], pair[1]), Ordering::Relaxed);
            }
            for (slot, pair) in
                self.shared.v_buf[kv_off / 2..kv_end / 2].iter().zip(values[kv_off..kv_end].as_chunks::<2>().0)
            {
                slot.store(pack_f32x2(pair[0], pair[1]), Ordering::Relaxed);
            }
            if let Some((cos, sin)) = rope {
                for (slot, pair) in
                    self.shared.k_buf[kv_off / 2..kv_end / 2].iter().zip(keys[kv_off..kv_end].as_chunks::<2>().0)
                {
                    slot.store(pack_f32x2(pair[0], pair[1]), Ordering::Relaxed);
                }
                if self.last_rot_pos != position {
                    let half = hd / 2;
                    for ((slot, &c), &s) in self.shared.rot_buf[..half].iter().zip(&cos[..half]).zip(&sin[..half]) {
                        slot.store(pack_f32x2(c, s), Ordering::Relaxed);
                    }
                    self.last_rot_pos = position;
                }
                self.shared.do_rope.store(true, Ordering::Relaxed);
            } else {
                for h in kv_start..self.kv_heads {
                    let ksc = quant_row_i8(&keys[h * hd..(h + 1) * hd], &mut self.q_tmp[..hd]);
                    self.shared.ks_buf[h].store(ksc.to_bits(), Ordering::Relaxed);
                    for (slot, quad) in self.shared.k_i8_buf[(h * hd) / 4..((h + 1) * hd) / 4]
                        .iter()
                        .zip(self.q_tmp[..hd].as_chunks::<4>().0)
                    {
                        slot.store(pack_i8x4(quad), Ordering::Relaxed);
                    }
                }
                self.shared.do_rope.store(false, Ordering::Relaxed);
            }

            let worker_scaled = !o_scale.is_empty() && !self.shared.o_scales.is_empty();
            self.shared.use_o_scale.store(worker_scaled, Ordering::Relaxed);
            self.shared.layer.store(al as u32, Ordering::Relaxed);
            self.shared.pos.store(position as u32, Ordering::Relaxed);
            self.shared.done.0.store(0, Ordering::Relaxed);
            self.epoch += 1;
            self.shared.epoch.0.store(self.epoch, Ordering::SeqCst);
            if self.shared.parked.load(Ordering::SeqCst) > 0 {
                let _g = self.shared.mu.lock().unwrap_or_else(|e| e.into_inner());
                self.shared.cv.notify_all();
            }
        }

        if let Some((h_src, h_dst)) = h_copy {
            h_dst.copy_from_slice(h_src);
        }

        // Compute shard 0 locally on main thread while workers compute shards 1..T in parallel.
        let block = self.block;
        let sblock = self.sblock;
        let s0 = self.shard0;
        let group = self.q_heads / self.kv_heads;
        let positions = position + 1;
        let has_qkn = !self.shared.qk_norms.is_empty();
        let qn_base = al * 2 * hd;
        if let Some((cos, sin)) = rope {
            self.q0_rot.copy_from_slice(&queries[self.q0_off..q0_end]);
            for q in self.q0_rot.chunks_exact_mut(hd) {
                if has_qkn {
                    rms_in_place_fast(q, &self.shared.qk_norms[qn_base..qn_base + hd], self.shared.qk_eps);
                }
                rotate(q, cos, sin);
            }
        }
        for gi in 0..s0.kv_count {
            let kv_h = s0.kv_start + gi;
            let idx = al * s0.kv_count + gi;
            let base = idx * block;
            let sbase = idx * sblock;
            let at = base + position * hd;
            let ksc = if let Some((cos, sin)) = rope {
                self.k0_rot.copy_from_slice(&keys[kv_h * hd..(kv_h + 1) * hd]);
                if has_qkn {
                    rms_in_place_fast(
                        &mut self.k0_rot,
                        &self.shared.qk_norms[qn_base + hd..qn_base + 2 * hd],
                        self.shared.qk_eps,
                    );
                }
                rotate(&mut self.k0_rot, cos, sin);
                quant_row_i8(&self.k0_rot, &mut self.k0[at..at + hd])
            } else {
                quant_row_i8(&keys[kv_h * hd..(kv_h + 1) * hd], &mut self.k0[at..at + hd])
            };
            self.ks0[sbase + position] = ksc;
            self.vs0[sbase + position] = quant_row_i8(&values[kv_h * hd..(kv_h + 1) * hd], &mut self.v0[at..at + hd]);
            let (qs_slice, os_slice, g_n) = if s0.split_kv {
                let qs = if rope.is_some() { &self.q0_rot[..] } else { &queries[self.q0_off..q0_end] };
                (qs, &mut out[self.q0_off..q0_end], s0.q_count)
            } else {
                let qh0 = kv_h * group * hd;
                let qs = if rope.is_some() {
                    let lo = gi * group * hd;
                    &self.q0_rot[lo..lo + group * hd]
                } else {
                    &queries[qh0..qh0 + group * hd]
                };
                (qs, &mut out[qh0..qh0 + group * hd], group)
            };
            attend_q8_slice(
                qs_slice,
                &self.k0[base..base + positions * hd],
                &self.ks0[sbase..sbase + positions],
                &self.v0[base..base + positions * hd],
                &self.vs0[sbase..sbase + positions],
                positions,
                hd,
                &mut self.probs0[..g_n * positions],
                os_slice,
            );
        }

        if !o_scale.is_empty() {
            for (o, &s) in out[self.q0_off..q0_end].iter_mut().zip(&o_scale[self.q0_off..q0_end]) {
                *o *= s;
            }
        }
        if self.workers.is_empty() {
            return;
        }
        let target = self.workers.len() as u32;
        wait_workers_done(&self.shared.done.0, &self.shared.panicked, target, WORKER_WAIT_TIMEOUT, "dx-spinkv");
        if o_scale.is_empty() || !self.shared.o_scales.is_empty() {
            for (pair, slot) in out[q0_end..self.q_heads * hd]
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(&self.shared.o_buf[q0_end / 2..(self.q_heads * hd) / 2])
            {
                let (a, b) = unpack_f32x2(slot.load(Ordering::Relaxed));
                pair[0] = a;
                pair[1] = b;
            }
        } else {
            for ((pair, sc), slot) in out[q0_end..self.q_heads * hd]
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(o_scale[q0_end..self.q_heads * hd].as_chunks::<2>().0)
                .zip(&self.shared.o_buf[q0_end / 2..(self.q_heads * hd) / 2])
            {
                let (a, b) = unpack_f32x2(slot.load(Ordering::Relaxed));
                pair[0] = a * sc[0];
                pair[1] = b * sc[1];
            }
        }
    }
}

impl Drop for SpinKvPool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        {
            let _g = self.shared.mu.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.cv.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

fn plan_shards(kv_heads: usize, q_heads: usize, threads: usize) -> Vec<ShardSpec> {
    let group = q_heads / kv_heads;
    if kv_heads >= threads {
        let t = threads.min(kv_heads);
        let mut specs = Vec::with_capacity(t);
        let base = kv_heads / t;
        let rem = kv_heads % t;
        let mut cur = 0usize;
        for wid in 0..t {
            // Give main thread (wid == 0) the smaller KV count when uneven since it publishes worker inputs.
            let cnt = base + usize::from(wid >= t - rem);
            specs.push(ShardSpec {
                kv_start: cur,
                kv_count: cnt,
                q_start: cur * group,
                q_count: cnt * group,
                split_kv: false,
            });
            cur += cnt;
        }
        return specs;
    }
    let per_kv = (threads / kv_heads).min(group).max(1);
    let mut specs = Vec::with_capacity(kv_heads * per_kv);
    for kv in 0..kv_heads {
        let base = group / per_kv;
        let rem = group % per_kv;
        let mut qcur = kv * group;
        for sub in 0..per_kv {
            let qcnt = base + usize::from(sub < rem);
            specs.push(ShardSpec { kv_start: kv, kv_count: 1, q_start: qcur, q_count: qcnt, split_kv: per_kv > 1 });
            qcur += qcnt;
        }
    }
    specs
}

#[allow(clippy::too_many_arguments)]
fn worker_loop(
    s: Arc<Shared>,
    spec: ShardSpec,
    layers: usize,
    context: usize,
    hd: usize,
    group: usize,
    block: usize,
    sblock: usize,
) {
    let _panic_guard = PanicGuard(&s.panicked);
    let mut k_cache = vec![0i8; layers * spec.kv_count * block];
    let mut v_cache = vec![0i8; layers * spec.kv_count * block];
    let mut ks_cache = vec![0.0f32; layers * spec.kv_count * sblock];
    let mut vs_cache = vec![0.0f32; layers * spec.kv_count * sblock];
    let max_g = if spec.split_kv { spec.q_count } else { group };
    let mut probs = vec![0.0f32; max_g * context];
    let mut q_loc = vec![0.0f32; spec.q_count * hd];
    let mut k_loc = vec![0.0f32; hd];
    let mut o_loc = vec![0.0f32; spec.q_count * hd];
    let half = hd / 2;
    let mut cos_loc = vec![0.0f32; half];
    let mut sin_loc = vec![0.0f32; half];
    let mut cached_rot_pos = usize::MAX;
    let mut seen = 0u64;
    let q_off = spec.q_start * hd;
    let q_len = spec.q_count * hd;

    loop {
        let mut idle_start = Instant::now();
        let mut spins = 0u32;
        let g = loop {
            let cur = s.epoch.0.load(Ordering::Acquire);
            if cur != seen {
                break cur;
            }
            if s.stop.load(Ordering::Acquire) {
                return;
            }
            spins = spins.wrapping_add(1);
            if (spins & 4095) != 0 || idle_start.elapsed() < Duration::from_millis(SPIN_PARK_MS) {
                std::hint::spin_loop();
            } else {
                let guard = s.mu.lock().unwrap_or_else(|e| e.into_inner());
                s.parked.fetch_add(1, Ordering::SeqCst);
                if s.epoch.0.load(Ordering::SeqCst) == seen && !s.stop.load(Ordering::SeqCst) {
                    let _ = s.cv.wait_timeout(guard, Duration::from_millis(5)).unwrap_or_else(|e| e.into_inner());
                }
                s.parked.fetch_sub(1, Ordering::SeqCst);
                idle_start = Instant::now();
                spins = 0;
            }
        };
        seen = g;
        let al = s.layer.load(Ordering::Relaxed) as usize;
        let pos = s.pos.load(Ordering::Relaxed) as usize;
        let do_rope = s.do_rope.load(Ordering::Relaxed);
        let positions = pos + 1;

        for (pair, slot) in q_loc.as_chunks_mut::<2>().0.iter_mut().zip(&s.q_buf[q_off / 2..(q_off + q_len) / 2]) {
            let (a, b) = unpack_f32x2(slot.load(Ordering::Relaxed));
            pair[0] = a;
            pair[1] = b;
        }
        let has_qkn = !s.qk_norms.is_empty();
        let qn_base = al * 2 * hd;
        if do_rope {
            if cached_rot_pos != pos {
                for ((c, sv), slot) in cos_loc.iter_mut().zip(sin_loc.iter_mut()).zip(&s.rot_buf[..half]) {
                    let (a, b) = unpack_f32x2(slot.load(Ordering::Relaxed));
                    *c = a;
                    *sv = b;
                }
                cached_rot_pos = pos;
            }
            for q in q_loc.chunks_exact_mut(hd) {
                if has_qkn {
                    rms_in_place_fast(q, &s.qk_norms[qn_base..qn_base + hd], s.qk_eps);
                }
                rotate(q, &cos_loc, &sin_loc);
            }
        }
        for gi in 0..spec.kv_count {
            let kv_h = spec.kv_start + gi;
            let idx = al * spec.kv_count + gi;
            let base = idx * block;
            let sbase = idx * sblock;
            let at = base + pos * hd;
            let koff = kv_h * hd;
            if do_rope {
                for (pair, slot) in k_loc.as_chunks_mut::<2>().0.iter_mut().zip(&s.k_buf[koff / 2..(koff + hd) / 2]) {
                    let (a, b) = unpack_f32x2(slot.load(Ordering::Relaxed));
                    pair[0] = a;
                    pair[1] = b;
                }
                if has_qkn {
                    rms_in_place_fast(&mut k_loc, &s.qk_norms[qn_base + hd..qn_base + 2 * hd], s.qk_eps);
                }
                rotate(&mut k_loc, &cos_loc, &sin_loc);
                ks_cache[sbase + pos] = quant_row_i8(&k_loc, &mut k_cache[at..at + hd]);
            } else {
                ks_cache[sbase + pos] = f32::from_bits(s.ks_buf[kv_h].load(Ordering::Relaxed));
                for (quad, slot) in
                    k_cache[at..at + hd].as_chunks_mut::<4>().0.iter_mut().zip(&s.k_i8_buf[koff / 4..(koff + hd) / 4])
                {
                    *quad = unpack_i8x4(slot.load(Ordering::Relaxed));
                }
            }
            for (pair, slot) in k_loc.as_chunks_mut::<2>().0.iter_mut().zip(&s.v_buf[koff / 2..(koff + hd) / 2]) {
                let (a, b) = unpack_f32x2(slot.load(Ordering::Relaxed));
                pair[0] = a;
                pair[1] = b;
            }
            vs_cache[sbase + pos] = quant_row_i8(&k_loc, &mut v_cache[at..at + hd]);
            let (qs_slice, os_slice, g_n) = if spec.split_kv {
                (&q_loc[..], &mut o_loc[..], spec.q_count)
            } else {
                let lo = gi * group * hd;
                (&q_loc[lo..lo + group * hd], &mut o_loc[lo..lo + group * hd], group)
            };
            attend_q8_slice(
                qs_slice,
                &k_cache[base..base + positions * hd],
                &ks_cache[sbase..sbase + positions],
                &v_cache[base..base + positions * hd],
                &vs_cache[sbase..sbase + positions],
                positions,
                hd,
                &mut probs[..g_n * positions],
                os_slice,
            );
        }
        if s.use_o_scale.load(Ordering::Relaxed) {
            let qw = s.o_buf.len() * 2;
            let sc_off = al * qw + q_off;
            for ((slot, pair), sc) in s.o_buf[q_off / 2..(q_off + q_len) / 2]
                .iter()
                .zip(o_loc.as_chunks::<2>().0)
                .zip(s.o_scales[sc_off..sc_off + q_len].as_chunks::<2>().0)
            {
                slot.store(pack_f32x2(pair[0] * sc[0], pair[1] * sc[1]), Ordering::Relaxed);
            }
        } else {
            for (slot, pair) in s.o_buf[q_off / 2..(q_off + q_len) / 2].iter().zip(o_loc.as_chunks::<2>().0) {
                slot.store(pack_f32x2(pair[0], pair[1]), Ordering::Relaxed);
            }
        }
        s.done.0.fetch_add(1, Ordering::Release);
    }
}

#[derive(Debug)]
struct Lfm3Shared {
    epoch: AtomicU64,
    done: AtomicU32,
    parked: AtomicU32,
    stop: AtomicBool,
    panicked: AtomicBool,
    layer: AtomicU32,
    pos: AtomicU32,
    q_buf: Vec<AtomicU32>,
    k_buf: Vec<AtomicU32>,
    v_buf: Vec<AtomicU32>,
    g_buf: Vec<AtomicU32>,
    o_buf: Vec<AtomicU32>,
    mu: Mutex<()>,
    cv: Condvar,
}

/// Persistent FP32-KV spinning pool for LFM3 gated full/sliding attention (zero `unsafe`, zero futex).
#[derive(Debug)]
pub struct Lfm3SpinPool {
    shared: Arc<Lfm3Shared>,
    workers: Vec<JoinHandle<()>>,
    epoch: u64,
    group: usize,
    head_dim: usize,
    kv0_start: usize,
    kv0_count: usize,
    layer_slots: Vec<usize>,
    layer_offsets: Vec<usize>,
    k0: Vec<f32>,
    v0: Vec<f32>,
    probs0: Vec<f32>,
    layer_map: Vec<usize>,
}

impl Lfm3SpinPool {
    /// Create a pool with `threads` total participants (`1` main + up to `kv_heads - 1` workers).
    /// `slots_per_layer[i]` is `0` for convolution layers and `slots` (`context` or `WINDOW`) for attention layers.
    pub fn new(
        slots_per_layer: &[usize],
        kv_heads: usize,
        q_heads: usize,
        head_dim: usize,
        threads: usize,
    ) -> Option<Self> {
        let mut layer_map = vec![usize::MAX; slots_per_layer.len()];
        let mut layer_slots = Vec::new();
        let mut layer_offsets = Vec::new();
        let mut total_slots = 0usize;
        let mut max_slots = 0usize;
        for (i, &slots) in slots_per_layer.iter().enumerate() {
            if slots > 0 {
                layer_map[i] = layer_slots.len();
                layer_slots.push(slots);
                layer_offsets.push(total_slots);
                total_slots += slots;
                max_slots = max_slots.max(slots);
            }
        }
        let n_parts = threads.min(kv_heads);
        if n_parts < 2 || layer_slots.is_empty() || !q_heads.is_multiple_of(kv_heads) {
            return None;
        }
        let group = q_heads / kv_heads;
        let base = kv_heads / n_parts;
        let rem = kv_heads % n_parts;
        let mut ranges = Vec::with_capacity(n_parts);
        let mut cur = 0usize;
        for p in 0..n_parts {
            let cnt = base + usize::from(p < rem);
            ranges.push((cur, cnt));
            cur += cnt;
        }
        let shared = Arc::new(Lfm3Shared {
            epoch: AtomicU64::new(0),
            done: AtomicU32::new(0),
            parked: AtomicU32::new(0),
            stop: AtomicBool::new(false),
            panicked: AtomicBool::new(false),
            layer: AtomicU32::new(0),
            pos: AtomicU32::new(0),
            q_buf: (0..q_heads * head_dim).map(|_| AtomicU32::new(0)).collect(),
            k_buf: (0..kv_heads * head_dim).map(|_| AtomicU32::new(0)).collect(),
            v_buf: (0..kv_heads * head_dim).map(|_| AtomicU32::new(0)).collect(),
            g_buf: (0..q_heads).map(|_| AtomicU32::new(0)).collect(),
            o_buf: (0..q_heads * head_dim).map(|_| AtomicU32::new(0)).collect(),
            mu: Mutex::new(()),
            cv: Condvar::new(),
        });

        let mut workers = Vec::with_capacity(n_parts - 1);
        for &(kv_start, kv_count) in &ranges[1..] {
            let s = Arc::clone(&shared);
            let ls = layer_slots.clone();
            let lo = layer_offsets.clone();
            let handle = thread::Builder::new()
                .name("dx-lfm3spin".into())
                .spawn(move || lfm3_worker_loop(s, kv_start, kv_count, group, head_dim, ls, lo, total_slots, max_slots))
                .ok()?;
            workers.push(handle);
        }

        let (kv0_start, kv0_count) = ranges[0];
        let k0 = vec![0.0f32; kv0_count * total_slots * head_dim];
        let v0 = vec![0.0f32; kv0_count * total_slots * head_dim];
        let probs0 = vec![0.0f32; group * max_slots];
        Some(Self {
            shared,
            workers,
            epoch: 0,
            group,
            head_dim,
            kv0_start,
            kv0_count,
            layer_slots,
            layer_offsets,
            k0,
            v0,
            probs0,
            layer_map,
        })
    }

    /// Store `(key, value)` into each KV head ring buffer and run LFM3 gated attention in parallel.
    #[allow(clippy::too_many_arguments)]
    pub fn step_attend(
        &mut self,
        layer_index: usize,
        position: usize,
        queries: &[f32],
        keys: &[f32],
        values: &[f32],
        gates: &[f32],
        out: &mut [f32],
    ) {
        let layer = self.layer_map[layer_index];
        let s = &self.shared;
        if s.panicked.load(Ordering::Acquire) {
            panic!("dx-lfm3spin: worker thread panicked in a previous step");
        }
        let hd = self.head_dim;
        let q0_end = (self.kv0_start + self.kv0_count) * self.group * hd;
        let k0_end = (self.kv0_start + self.kv0_count) * hd;
        let g0_end = (self.kv0_start + self.kv0_count) * self.group;

        for (slot, &val) in s.q_buf[q0_end..].iter().zip(&queries[q0_end..]) {
            slot.store(val.to_bits(), Ordering::Relaxed);
        }
        for (slot, &val) in s.k_buf[k0_end..].iter().zip(&keys[k0_end..]) {
            slot.store(val.to_bits(), Ordering::Relaxed);
        }
        for (slot, &val) in s.v_buf[k0_end..].iter().zip(&values[k0_end..]) {
            slot.store(val.to_bits(), Ordering::Relaxed);
        }
        for (slot, &val) in s.g_buf[g0_end..].iter().zip(&gates[g0_end..]) {
            slot.store(val.to_bits(), Ordering::Relaxed);
        }
        s.layer.store(layer as u32, Ordering::Relaxed);
        s.pos.store(position as u32, Ordering::Relaxed);
        s.done.store(0, Ordering::Relaxed);

        self.epoch += 1;
        s.epoch.store(self.epoch, Ordering::SeqCst);
        if s.parked.load(Ordering::SeqCst) > 0 {
            let _guard = s.mu.lock().unwrap_or_else(|e| e.into_inner());
            s.cv.notify_all();
        }

        let slots = self.layer_slots[layer];
        let loff = self.layer_offsets[layer];
        let total_slots = self.k0.len() / (self.kv0_count * hd);
        let count = (position + 1).min(slots);
        let start = position + 1 - count;
        let ring_pos = position % slots;
        for gi in 0..self.kv0_count {
            let h = self.kv0_start + gi;
            let base = (gi * total_slots + loff) * hd;
            let at = base + ring_pos * hd;
            self.k0[at..at + hd].copy_from_slice(&keys[h * hd..(h + 1) * hd]);
            self.v0[at..at + hd].copy_from_slice(&values[h * hd..(h + 1) * hd]);
            let qlo = h * self.group * hd;
            let glo = h * self.group;
            attend_lfm3_group_local(
                &queries[qlo..qlo + self.group * hd],
                &self.k0[base..base + slots * hd],
                &self.v0[base..base + slots * hd],
                &gates[glo..glo + self.group],
                &mut self.probs0[..self.group * count],
                &mut out[qlo..qlo + self.group * hd],
                slots,
                start,
                count,
            );
        }

        let target = self.workers.len() as u32;
        wait_workers_done(&s.done, &s.panicked, target, WORKER_WAIT_TIMEOUT, "dx-lfm3spin");
        for (dst, slot) in out[q0_end..].iter_mut().zip(&s.o_buf[q0_end..]) {
            *dst = f32::from_bits(slot.load(Ordering::Relaxed));
        }
    }
}

impl Drop for Lfm3SpinPool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        {
            let _guard = self.shared.mu.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn lfm3_worker_loop(
    s: Arc<Lfm3Shared>,
    kv_start: usize,
    kv_count: usize,
    group: usize,
    hd: usize,
    layer_slots: Vec<usize>,
    layer_offsets: Vec<usize>,
    total_slots: usize,
    max_slots: usize,
) {
    let _panic_guard = PanicGuard(&s.panicked);
    let mut k_cache = vec![0.0f32; kv_count * total_slots * hd];
    let mut v_cache = vec![0.0f32; kv_count * total_slots * hd];
    let mut probs = vec![0.0f32; group * max_slots];
    let mut q_loc = vec![0.0f32; kv_count * group * hd];
    let mut g_loc = vec![0.0f32; kv_count * group];
    let mut o_loc = vec![0.0f32; kv_count * group * hd];
    let q_off = kv_start * group * hd;
    let q_len = kv_count * group * hd;
    let g_off = kv_start * group;
    let g_len = kv_count * group;
    let mut seen = 0u64;

    loop {
        if s.epoch.load(Ordering::Acquire) == seen {
            let spin_start = Instant::now();
            while s.epoch.load(Ordering::Acquire) == seen {
                if s.stop.load(Ordering::Acquire) {
                    return;
                }
                if spin_start.elapsed() >= Duration::from_millis(SPIN_PARK_MS) {
                    let mut guard = s.mu.lock().unwrap_or_else(|e| e.into_inner());
                    s.parked.fetch_add(1, Ordering::SeqCst);
                    while s.epoch.load(Ordering::SeqCst) == seen && !s.stop.load(Ordering::SeqCst) {
                        guard = s.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                    }
                    drop(guard);
                    s.parked.fetch_sub(1, Ordering::SeqCst);
                    if s.stop.load(Ordering::Acquire) {
                        return;
                    }
                    break;
                }
                std::hint::spin_loop();
            }
        }
        seen = s.epoch.load(Ordering::Acquire);
        let layer = s.layer.load(Ordering::Relaxed) as usize;
        let position = s.pos.load(Ordering::Relaxed) as usize;
        let slots = layer_slots[layer];
        let loff = layer_offsets[layer];
        let count = (position + 1).min(slots);
        let start = position + 1 - count;
        let ring_pos = position % slots;

        for (dst, slot) in q_loc.iter_mut().zip(&s.q_buf[q_off..q_off + q_len]) {
            *dst = f32::from_bits(slot.load(Ordering::Relaxed));
        }
        for (dst, slot) in g_loc.iter_mut().zip(&s.g_buf[g_off..g_off + g_len]) {
            *dst = f32::from_bits(slot.load(Ordering::Relaxed));
        }
        for gi in 0..kv_count {
            let h = kv_start + gi;
            let base = (gi * total_slots + loff) * hd;
            let at = base + ring_pos * hd;
            let koff = h * hd;
            for (dst, slot) in k_cache[at..at + hd].iter_mut().zip(&s.k_buf[koff..koff + hd]) {
                *dst = f32::from_bits(slot.load(Ordering::Relaxed));
            }
            for (dst, slot) in v_cache[at..at + hd].iter_mut().zip(&s.v_buf[koff..koff + hd]) {
                *dst = f32::from_bits(slot.load(Ordering::Relaxed));
            }
            let qlo = gi * group * hd;
            let glo = gi * group;
            attend_lfm3_group_local(
                &q_loc[qlo..qlo + group * hd],
                &k_cache[base..base + slots * hd],
                &v_cache[base..base + slots * hd],
                &g_loc[glo..glo + group],
                &mut probs[..group * count],
                &mut o_loc[qlo..qlo + group * hd],
                slots,
                start,
                count,
            );
        }
        for (slot, &val) in s.o_buf[q_off..q_off + q_len].iter().zip(&o_loc) {
            slot.store(val.to_bits(), Ordering::Relaxed);
        }
        s.done.fetch_add(1, Ordering::Release);
    }
}

/// Head-major KV ring buffer for one unique KV-owning Gemma-4 layer (`[kvh, slots, hd]`).
#[derive(Debug)]
pub(crate) struct Gemma4LayerKv {
    pub hd: usize,
    pub kvh: usize,
    pub slots: usize,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub k_bf16: Vec<u16>,
    pub v_bf16: Vec<u16>,
    pub k_i8: Vec<i8>,
    pub v_i8: Vec<i8>,
    pub ks: Vec<f32>,
    pub vs: Vec<f32>,
}

impl Gemma4LayerKv {
    pub fn new(hd: usize, kvh: usize, slots: usize) -> Self {
        let cache = slots * kvh * hd;
        Self {
            hd,
            kvh,
            slots,
            k: vec![0.0; cache],
            v: vec![0.0; cache],
            k_bf16: Vec::new(),
            v_bf16: Vec::new(),
            k_i8: Vec::new(),
            v_i8: Vec::new(),
            ks: Vec::new(),
            vs: Vec::new(),
        }
    }

    pub fn set_dtype(&mut self, dtype: KvDtype) -> u64 {
        let cache = self.slots * self.kvh * self.hd;
        let scales = self.slots * self.kvh;
        self.k = Vec::new();
        self.v = Vec::new();
        self.k_bf16 = Vec::new();
        self.v_bf16 = Vec::new();
        self.k_i8 = Vec::new();
        self.v_i8 = Vec::new();
        self.ks = Vec::new();
        self.vs = Vec::new();
        match dtype {
            KvDtype::Fp32 => {
                self.k.resize(cache, 0.0);
                self.v.resize(cache, 0.0);
                2 * cache as u64 * 4
            }
            KvDtype::Bf16 => {
                self.k_bf16.resize(cache, 0);
                self.v_bf16.resize(cache, 0);
                2 * cache as u64 * 2
            }
            KvDtype::Int8 => {
                self.k_i8.resize(cache, 0);
                self.v_i8.resize(cache, 0);
                self.ks.resize(scales, 0.0);
                self.vs.resize(scales, 0.0);
                2 * cache as u64 + 2 * scales as u64 * 4
            }
        }
    }

    pub fn write_slot(&mut self, slot_idx: usize, k: &[f32], v: &[f32], dtype: KvDtype) {
        let (hd, block) = (self.hd, self.slots * self.hd);
        match dtype {
            KvDtype::Fp32 => {
                for g in 0..self.kvh {
                    let dst_off = g * block + slot_idx * hd;
                    self.k[dst_off..dst_off + hd].copy_from_slice(&k[g * hd..(g + 1) * hd]);
                    self.v[dst_off..dst_off + hd].copy_from_slice(&v[g * hd..(g + 1) * hd]);
                }
            }
            KvDtype::Bf16 => {
                for g in 0..self.kvh {
                    let dst_off = g * block + slot_idx * hd;
                    for (d, &s) in self.k_bf16[dst_off..dst_off + hd].iter_mut().zip(&k[g * hd..(g + 1) * hd]) {
                        *d = f32_to_bf16(s);
                    }
                    for (d, &s) in self.v_bf16[dst_off..dst_off + hd].iter_mut().zip(&v[g * hd..(g + 1) * hd]) {
                        *d = f32_to_bf16(s);
                    }
                }
            }
            KvDtype::Int8 => {
                for g in 0..self.kvh {
                    let s_off = g * self.slots + slot_idx;
                    let r_off = g * block + slot_idx * hd;
                    self.ks[s_off] = quant_row_i8(&k[g * hd..(g + 1) * hd], &mut self.k_i8[r_off..r_off + hd]);
                    self.vs[s_off] = quant_row_i8(&v[g * hd..(g + 1) * hd], &mut self.v_i8[r_off..r_off + hd]);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn gemma4_attend_q_range_f32(
    kv: &Gemma4LayerKv,
    heads: usize,
    q_start: usize,
    q_end: usize,
    q_slice: &[f32],
    pos: usize,
    window: usize,
    probs: &mut [f32],
    out_slice: &mut [f32],
) {
    let (hd, kvh, slots) = (kv.hd, kv.kvh, kv.slots);
    let group = heads / kvh;
    let block = slots * hd;
    let count = (pos + 1).min(window);
    let mut cur = q_start;
    while cur < q_end {
        let g = cur / group;
        let sub_end = q_end.min((g + 1) * group);
        let sub_n = sub_end - cur;
        let loc_off = (cur - q_start) * hd;
        attend_f32_ring_scaled(
            &q_slice[loc_off..loc_off + sub_n * hd],
            &kv.k[g * block..(g + 1) * block],
            &kv.v[g * block..(g + 1) * block],
            slots,
            pos,
            window,
            hd,
            1.0,
            &mut probs[..sub_n * count],
            &mut out_slice[loc_off..loc_off + sub_n * hd],
        );
        cur = sub_end;
    }
}

#[allow(clippy::too_many_arguments)]
fn gemma4_attend_kv_range(
    kv: &Gemma4LayerKv,
    dtype: KvDtype,
    heads: usize,
    kv_start: usize,
    kv_end: usize,
    q_slice: &[f32],
    pos: usize,
    window: usize,
    probs: &mut [f32],
    out_slice: &mut [f32],
) {
    let (hd, kvh, slots) = (kv.hd, kv.kvh, kv.slots);
    let group = heads / kvh;
    let block = slots * hd;
    let count = (pos + 1).min(window);
    for gi in 0..(kv_end - kv_start) {
        let g = kv_start + gi;
        let q_off = gi * group * hd;
        let qs = &q_slice[q_off..q_off + group * hd];
        let os = &mut out_slice[q_off..q_off + group * hd];
        match dtype {
            KvDtype::Fp32 => attend_f32_ring_scaled(
                qs,
                &kv.k[g * block..(g + 1) * block],
                &kv.v[g * block..(g + 1) * block],
                slots,
                pos,
                window,
                hd,
                1.0,
                &mut probs[..group * count],
                os,
            ),
            KvDtype::Bf16 => attend_bf16_ring_scaled(
                qs,
                &kv.k_bf16[g * block..(g + 1) * block],
                &kv.v_bf16[g * block..(g + 1) * block],
                slots,
                pos,
                window,
                hd,
                1.0,
                true,
                &mut probs[..group * count],
                os,
            ),
            KvDtype::Int8 => attend_q8_ring_scaled(
                qs,
                &kv.k_i8[g * block..(g + 1) * block],
                &kv.ks[g * slots..(g + 1) * slots],
                &kv.v_i8[g * block..(g + 1) * block],
                &kv.vs[g * slots..(g + 1) * slots],
                slots,
                pos,
                window,
                hd,
                1.0,
                true,
                &mut probs[..group * count],
                os,
            ),
        }
    }
}

#[derive(Debug)]
struct Gemma4SpinShared {
    epoch: Aligned<AtomicU64>,
    done: Aligned<AtomicU32>,
    parked: AtomicU32,
    stop: AtomicBool,
    panicked: AtomicBool,
    kv_idx: AtomicUsize,
    pos: AtomicUsize,
    window: AtomicUsize,
    mode: AtomicU32, // 0 = Fp32 (q-sharded), 1 = Bf16 (kv-sharded), 2 = Int8 (kv-sharded)
    active: AtomicUsize,
    kv_store: Arc<Vec<RwLock<Gemma4LayerKv>>>,
    q_buf: Vec<AtomicU64>,
    o_buf: Vec<AtomicU64>,
    mu: Mutex<()>,
    cv: Condvar,
}

/// Persistent zero-futex spinning attention pool for Gemma-4 (100% safe Rust, zero duplicate KV RAM).
/// Shards FP32 attention across query-head chunks (up to 4 threads, bit-exact with `attend_fast`)
/// and BF16/INT8 attention across KV heads (unpacking each KV row once per GQA group).
#[derive(Debug)]
pub(crate) struct Gemma4SpinPool {
    shared: Arc<Gemma4SpinShared>,
    workers: Vec<JoinHandle<()>>,
    epoch: u64,
    heads: usize,
    n_parts: usize,
    probs0: Vec<f32>,
}

impl Gemma4SpinPool {
    pub fn new(
        kv_store: Arc<Vec<RwLock<Gemma4LayerKv>>>,
        heads: usize,
        max_hd: usize,
        max_slots: usize,
        threads: usize,
    ) -> Option<Self> {
        let n_parts = threads.min(heads).min(4);
        if n_parts < 2 || !heads.is_multiple_of(n_parts) || !max_hd.is_multiple_of(2) || kv_store.is_empty() {
            return None;
        }
        let pairs = heads * max_hd / 2;
        let shared = Arc::new(Gemma4SpinShared {
            epoch: Aligned(AtomicU64::new(0)),
            done: Aligned(AtomicU32::new(0)),
            parked: AtomicU32::new(0),
            stop: AtomicBool::new(false),
            panicked: AtomicBool::new(false),
            kv_idx: AtomicUsize::new(0),
            pos: AtomicUsize::new(0),
            window: AtomicUsize::new(0),
            mode: AtomicU32::new(0),
            active: AtomicUsize::new(0),
            kv_store,
            q_buf: (0..pairs).map(|_| AtomicU64::new(0)).collect(),
            o_buf: (0..pairs).map(|_| AtomicU64::new(0)).collect(),
            mu: Mutex::new(()),
            cv: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(n_parts - 1);
        for tid in 1..n_parts {
            let s = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name("dx-g4spin".into())
                .spawn(move || gemma4_worker_loop(s, tid, n_parts, heads, max_hd, max_slots))
                .ok()?;
            workers.push(handle);
        }
        Some(Self { shared, workers, epoch: 0, heads, n_parts, probs0: vec![0.0; heads * max_slots] })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attend(
        &mut self,
        kv_idx: usize,
        dtype: KvDtype,
        q: &[f32],
        pos: usize,
        window: usize,
        out: &mut [f32],
    ) {
        let s = &self.shared;
        if s.panicked.load(Ordering::Acquire) {
            panic!("dx-g4spin: worker thread panicked in a previous step");
        }
        let guard = s.kv_store[kv_idx].read().unwrap_or_else(|e| e.into_inner());
        let (hd, kvh) = (guard.hd, guard.kvh);
        let group = self.heads / kvh;
        if dtype != KvDtype::Fp32 && kvh < 2 {
            gemma4_attend_kv_range(&guard, dtype, self.heads, 0, kvh, q, pos, window, &mut self.probs0, out);
            return;
        }
        let (mode, active, main_q_end) = match dtype {
            KvDtype::Fp32 => (0u32, self.n_parts, self.heads / self.n_parts),
            KvDtype::Bf16 | KvDtype::Int8 => {
                let act = self.n_parts.min(kvh);
                let (kv0_start, kv0_end) = split_range(kvh, act, 0);
                debug_assert_eq!(kv0_start, 0);
                (if dtype == KvDtype::Bf16 { 1u32 } else { 2u32 }, act, kv0_end * group)
            }
        };
        let q0_end = main_q_end * hd;
        let q_total = self.heads * hd;
        for (slot, pair) in s.q_buf[q0_end / 2..q_total / 2].iter().zip(q[q0_end..q_total].as_chunks::<2>().0) {
            slot.store(pack_f32x2(pair[0], pair[1]), Ordering::Relaxed);
        }
        s.kv_idx.store(kv_idx, Ordering::Relaxed);
        s.pos.store(pos, Ordering::Relaxed);
        s.window.store(window, Ordering::Relaxed);
        s.mode.store(mode, Ordering::Relaxed);
        s.active.store(active, Ordering::Relaxed);
        s.done.0.store(0, Ordering::Relaxed);

        self.epoch += 1;
        s.epoch.0.store(self.epoch, Ordering::SeqCst);
        if s.parked.load(Ordering::SeqCst) > 0 {
            let _lock = s.mu.lock().unwrap_or_else(|e| e.into_inner());
            s.cv.notify_all();
        }

        if mode == 0 {
            gemma4_attend_q_range_f32(
                &guard,
                self.heads,
                0,
                main_q_end,
                &q[..q0_end],
                pos,
                window,
                &mut self.probs0,
                &mut out[..q0_end],
            );
        } else {
            let (_, kv0_end) = split_range(kvh, active, 0);
            gemma4_attend_kv_range(
                &guard,
                dtype,
                self.heads,
                0,
                kv0_end,
                &q[..q0_end],
                pos,
                window,
                &mut self.probs0,
                &mut out[..q0_end],
            );
        }
        drop(guard);

        // Every spawned worker acknowledges every epoch so changing `active` across sliding/global
        // layers cannot skew a worker's epoch counter or let it read torn parameters on the next call.
        let target = self.workers.len() as u32;
        wait_workers_done(&s.done.0, &s.panicked, target, WORKER_WAIT_TIMEOUT, "dx-g4spin");
        for (pair, slot) in out[q0_end..q_total].as_chunks_mut::<2>().0.iter_mut().zip(&s.o_buf[q0_end / 2..q_total / 2]) {
            let (a, b) = unpack_f32x2(slot.load(Ordering::Relaxed));
            pair[0] = a;
            pair[1] = b;
        }
    }
}

impl Drop for Gemma4SpinPool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        {
            let _lock = self.shared.mu.lock().unwrap_or_else(|e| e.into_inner());
            self.shared.cv.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

#[inline]
fn split_range(total: usize, parts: usize, idx: usize) -> (usize, usize) {
    let base = total / parts;
    let rem = total % parts;
    let start = idx * base + idx.min(rem);
    let len = base + usize::from(idx < rem);
    (start, start + len)
}

fn gemma4_worker_loop(
    s: Arc<Gemma4SpinShared>,
    tid: usize,
    n_parts: usize,
    heads: usize,
    max_hd: usize,
    max_slots: usize,
) {
    let _panic_guard = PanicGuard(&s.panicked);
    let mut q_loc = vec![0.0f32; heads * max_hd];
    let mut o_loc = vec![0.0f32; heads * max_hd];
    let mut probs = vec![0.0f32; heads * max_slots];
    let mut seen = 0u64;

    loop {
        if s.epoch.0.load(Ordering::Acquire) == seen {
            let spin_start = Instant::now();
            while s.epoch.0.load(Ordering::Acquire) == seen {
                if s.stop.load(Ordering::Acquire) {
                    return;
                }
                if spin_start.elapsed() >= Duration::from_millis(SPIN_PARK_MS) {
                    let mut guard = s.mu.lock().unwrap_or_else(|e| e.into_inner());
                    s.parked.fetch_add(1, Ordering::SeqCst);
                    while s.epoch.0.load(Ordering::SeqCst) == seen && !s.stop.load(Ordering::SeqCst) {
                        guard = s.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                    }
                    drop(guard);
                    s.parked.fetch_sub(1, Ordering::SeqCst);
                    if s.stop.load(Ordering::Acquire) {
                        return;
                    }
                    break;
                }
                std::hint::spin_loop();
            }
        }
        seen = s.epoch.0.load(Ordering::Acquire);
        let active = s.active.load(Ordering::Relaxed);
        if tid >= active {
            s.done.0.fetch_add(1, Ordering::Release);
            continue;
        }
        let kv_idx = s.kv_idx.load(Ordering::Relaxed);
        let pos = s.pos.load(Ordering::Relaxed);
        let window = s.window.load(Ordering::Relaxed);
        let mode = s.mode.load(Ordering::Relaxed);
        let guard = s.kv_store[kv_idx].read().unwrap_or_else(|e| e.into_inner());
        let (hd, kvh) = (guard.hd, guard.kvh);
        if mode == 0 {
            let q_chunk = heads / n_parts;
            let (q_start, q_end) = (tid * q_chunk, (tid + 1) * q_chunk);
            let off = q_start * hd;
            let len = q_chunk * hd;
            for (pair, slot) in q_loc[..len].as_chunks_mut::<2>().0.iter_mut().zip(&s.q_buf[off / 2..(off + len) / 2]) {
                let (a, b) = unpack_f32x2(slot.load(Ordering::Relaxed));
                pair[0] = a;
                pair[1] = b;
            }
            gemma4_attend_q_range_f32(
                &guard,
                heads,
                q_start,
                q_end,
                &q_loc[..len],
                pos,
                window,
                &mut probs,
                &mut o_loc[..len],
            );
            drop(guard);
            for (slot, pair) in s.o_buf[off / 2..(off + len) / 2].iter().zip(o_loc[..len].as_chunks::<2>().0) {
                slot.store(pack_f32x2(pair[0], pair[1]), Ordering::Relaxed);
            }
            s.done.0.fetch_add(1, Ordering::Release);
        } else {
            let dtype = if mode == 1 { KvDtype::Bf16 } else { KvDtype::Int8 };
            let group = heads / kvh;
            let (kv_start, kv_end) = split_range(kvh, active, tid);
            let off = kv_start * group * hd;
            let len = (kv_end - kv_start) * group * hd;
            for (pair, slot) in q_loc[..len].as_chunks_mut::<2>().0.iter_mut().zip(&s.q_buf[off / 2..(off + len) / 2]) {
                let (a, b) = unpack_f32x2(slot.load(Ordering::Relaxed));
                pair[0] = a;
                pair[1] = b;
            }
            gemma4_attend_kv_range(
                &guard,
                dtype,
                heads,
                kv_start,
                kv_end,
                &q_loc[..len],
                pos,
                window,
                &mut probs,
                &mut o_loc[..len],
            );
            drop(guard);
            for (slot, pair) in s.o_buf[off / 2..(off + len) / 2].iter().zip(o_loc[..len].as_chunks::<2>().0) {
                slot.store(pack_f32x2(pair[0], pair[1]), Ordering::Relaxed);
            }
            s.done.0.fetch_add(1, Ordering::Release);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{attend_bf16, f32_to_bf16};

    fn assert_close(tag: &str, a: &[f32], b: &[f32]) {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        let mut max_err = 0.0f32;
        for (&x, &y) in a.iter().zip(b) {
            dot += f64::from(x) * f64::from(y);
            na += f64::from(x) * f64::from(x);
            nb += f64::from(y) * f64::from(y);
            max_err = max_err.max((x - y).abs());
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
        assert!(cos > 0.9995 && max_err < 0.025, "{tag}: cos={cos:.6} max_err={max_err:.5}");
    }

    fn check_shape(kv_heads: usize, q_heads: usize, hd: usize, threads: usize) {
        let ctx = 64;
        let conv = [false, false];
        let mut pool = SpinKvPool::new(&conv, ctx, kv_heads, q_heads, hd, threads).unwrap();
        let mut k_ref = vec![0u16; kv_heads * ctx * hd];
        let mut v_ref = vec![0u16; kv_heads * ctx * hd];
        let mut probs = vec![0.0f32; ctx];
        let mut out_ref = vec![0.0f32; q_heads * hd];
        let mut out_pool = vec![0.0f32; q_heads * hd];
        for pos in 0..20 {
            let qs: Vec<f32> = (0..q_heads * hd).map(|i| (((i * 7 + pos * 13) % 97) as f32 - 48.0) * 0.02).collect();
            let ks: Vec<f32> = (0..kv_heads * hd).map(|i| (((i * 5 + pos * 11) % 89) as f32 - 44.0) * 0.02).collect();
            let vs: Vec<f32> = (0..kv_heads * hd).map(|i| (((i * 3 + pos * 17) % 83) as f32 - 41.0) * 0.02).collect();
            for h in 0..kv_heads {
                let at = h * ctx * hd + pos * hd;
                for j in 0..hd {
                    k_ref[at + j] = f32_to_bf16(ks[h * hd + j]);
                    v_ref[at + j] = f32_to_bf16(vs[h * hd + j]);
                }
            }
            attend_bf16(&qs, &k_ref, &v_ref, &mut probs[..=pos], &mut out_ref, kv_heads, hd);
            pool.step_attend(0, pos, &qs, &ks, &vs, &mut out_pool);
            assert_close(&format!("kv={kv_heads} q={q_heads} pos={pos}"), &out_ref, &out_pool);
        }
    }

    #[test]
    fn matches_reference_for_both_kv_and_q_sharding() {
        check_shape(8, 32, 64, 4);
        check_shape(8, 24, 128, 4);
        check_shape(8, 24, 128, 5);
        check_shape(8, 24, 128, 6);
        check_shape(8, 32, 64, 6);
        check_shape(8, 16, 128, 4);
        check_shape(2, 12, 128, 4);
        check_shape(2, 16, 128, 4);
    }

    #[test]
    fn lfm3_spin_pool_is_bit_exact_for_full_and_sliding() {
        use crate::kernels::attend_lfm3_f32;
        let (kv_heads, q_heads, hd) = (4, 16, 128);
        let slots_per_layer = [0, 8, 24];
        let mut pool = Lfm3SpinPool::new(&slots_per_layer, kv_heads, q_heads, hd, 4).unwrap();
        let mut k_ref = [Vec::new(), vec![0.0f32; kv_heads * 8 * hd], vec![0.0f32; kv_heads * 24 * hd]];
        let mut v_ref = [Vec::new(), vec![0.0f32; kv_heads * 8 * hd], vec![0.0f32; kv_heads * 24 * hd]];
        let mut probs = vec![0.0f32; q_heads * 24];
        let mut out_ref = vec![0.0f32; q_heads * hd];
        let mut out_pool = vec![0.0f32; q_heads * hd];
        for pos in 0..15 {
            for &li in &[1usize, 2usize] {
                let slots = slots_per_layer[li];
                let qs: Vec<f32> =
                    (0..q_heads * hd).map(|i| (((i * 7 + pos * 13 + li) % 97) as f32 - 48.0) * 0.02).collect();
                let ks: Vec<f32> =
                    (0..kv_heads * hd).map(|i| (((i * 5 + pos * 11 + li) % 89) as f32 - 44.0) * 0.02).collect();
                let vs: Vec<f32> =
                    (0..kv_heads * hd).map(|i| (((i * 3 + pos * 17 + li) % 83) as f32 - 41.0) * 0.02).collect();
                let gs: Vec<f32> = (0..q_heads).map(|i| ((i as f32) - 7.5) * 0.1).collect();
                for h in 0..kv_heads {
                    let at = (h * slots + pos % slots) * hd;
                    k_ref[li][at..at + hd].copy_from_slice(&ks[h * hd..(h + 1) * hd]);
                    v_ref[li][at..at + hd].copy_from_slice(&vs[h * hd..(h + 1) * hd]);
                }
                let count = (pos + 1).min(slots);
                let start = pos + 1 - count;
                attend_lfm3_f32(
                    &qs,
                    &k_ref[li],
                    &v_ref[li],
                    &gs,
                    &mut probs[..4 * count],
                    &mut out_ref,
                    kv_heads,
                    slots,
                    start,
                );
                pool.step_attend(li, pos, &qs, &ks, &vs, &gs, &mut out_pool);
                for (a, b) in out_ref.iter().zip(&out_pool) {
                    assert_eq!(a.to_bits(), b.to_bits(), "li={li} pos={pos}: {a} vs {b}");
                }
            }
        }
    }

    #[test]
    fn step_attend_rope_matches_sequential_rotate_and_attend() {
        let (kv_heads, q_heads, hd, ctx) = (8, 24, 128, 64);
        let conv = [false];
        let mut pool = SpinKvPool::new(&conv, ctx, kv_heads, q_heads, hd, 4).unwrap();
        let mut k_ref = vec![0u16; kv_heads * ctx * hd];
        let mut v_ref = vec![0u16; kv_heads * ctx * hd];
        let mut probs = vec![0.0f32; ctx];
        let mut out_ref = vec![0.0f32; q_heads * hd];
        let mut out_pool = vec![0.0f32; q_heads * hd];
        for pos in 0..16 {
            let qs: Vec<f32> = (0..q_heads * hd).map(|i| (((i * 7 + pos * 13) % 97) as f32 - 48.0) * 0.02).collect();
            let ks: Vec<f32> = (0..kv_heads * hd).map(|i| (((i * 5 + pos * 11) % 89) as f32 - 44.0) * 0.02).collect();
            let vs: Vec<f32> = (0..kv_heads * hd).map(|i| (((i * 3 + pos * 17) % 83) as f32 - 41.0) * 0.02).collect();
            let cos: Vec<f32> = (0..hd / 2).map(|j| ((pos as f32 + 1.0) * (j as f32 + 0.5) * 0.03).cos()).collect();
            let sin: Vec<f32> = (0..hd / 2).map(|j| ((pos as f32 + 1.0) * (j as f32 + 0.5) * 0.03).sin()).collect();
            let mut qs_rot = qs.clone();
            let mut ks_rot = ks.clone();
            for q in qs_rot.chunks_exact_mut(hd) {
                rotate(q, &cos, &sin);
            }
            for k in ks_rot.chunks_exact_mut(hd) {
                rotate(k, &cos, &sin);
            }
            for h in 0..kv_heads {
                let at = h * ctx * hd + pos * hd;
                for j in 0..hd {
                    k_ref[at + j] = f32_to_bf16(ks_rot[h * hd + j]);
                    v_ref[at + j] = f32_to_bf16(vs[h * hd + j]);
                }
            }
            attend_bf16(&qs_rot, &k_ref, &v_ref, &mut probs[..=pos], &mut out_ref, kv_heads, hd);
            pool.step_attend_rope(0, pos, &qs, &ks, &vs, &cos, &sin, &mut out_pool);
            assert_close(&format!("rope pos={pos}"), &out_ref, &out_pool);
        }
    }

    #[test]
    fn spin_kv_qknorm_matches_scalar() {
        let conv = [true, false, true, false];
        let (ctx, kv_h, q_h, hd) = (32, 8, 32, 64);
        let qk_norms: Vec<f32> = (0..2 * 2 * hd).map(|i| 0.8 + ((i * 7) % 13) as f32 * 0.03).collect();
        let eps = 1e-5;
        let mut pool = SpinKvPool::new_with_qknorm(&conv, ctx, kv_h, q_h, hd, 6, qk_norms.clone(), eps).expect("pool");
        let mut ref_pool = SpinKvPool::new(&conv, ctx, kv_h, q_h, hd, 4).expect("ref");
        let cos: Vec<f32> = (0..hd / 2).map(|i| ((i as f32) * 0.13).cos()).collect();
        let sin: Vec<f32> = (0..hd / 2).map(|i| ((i as f32) * 0.13).sin()).collect();
        for pos in 0..8 {
            for (al, &layer_idx) in [1usize, 3usize].iter().enumerate() {
                let q: Vec<f32> =
                    (0..q_h * hd).map(|i| (((i * 11 + pos * 3 + layer_idx) % 29) as f32 - 14.0) * 0.15).collect();
                let k: Vec<f32> =
                    (0..kv_h * hd).map(|i| (((i * 17 + pos * 5 + layer_idx) % 23) as f32 - 11.0) * 0.15).collect();
                let v: Vec<f32> =
                    (0..kv_h * hd).map(|i| (((i * 19 + pos * 7 + layer_idx) % 31) as f32 - 15.0) * 0.15).collect();
                let mut q_ref = q.clone();
                let mut k_ref = k.clone();
                let base = al * 2 * hd;
                for qh in q_ref.chunks_exact_mut(hd) {
                    rms_in_place_fast(qh, &qk_norms[base..base + hd], eps);
                    rotate(qh, &cos, &sin);
                }
                for kh in k_ref.chunks_exact_mut(hd) {
                    rms_in_place_fast(kh, &qk_norms[base + hd..base + 2 * hd], eps);
                    rotate(kh, &cos, &sin);
                }
                let mut out_ref = vec![0.0f32; q_h * hd];
                let mut out_qkn = vec![0.0f32; q_h * hd];
                ref_pool.step_attend(layer_idx, pos, &q_ref, &k_ref, &v, &mut out_ref);
                pool.step_attend_rope(layer_idx, pos, &q, &k, &v, &cos, &sin, &mut out_qkn);
                let max_err = out_ref.iter().zip(&out_qkn).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(max_err < 1e-5, "pos={pos} layer={layer_idx} max_err={max_err}");
            }
        }
    }

    #[test]
    fn worker_wait_exits_promptly_on_worker_panic() {
        let done = Arc::new(AtomicU32::new(0));
        let panicked = Arc::new(AtomicBool::new(false));
        let p = Arc::clone(&panicked);
        let h = thread::spawn(move || {
            let _guard = PanicGuard(&p);
            panic!("simulated worker panic");
        });
        let t0 = Instant::now();
        let res = std::panic::catch_unwind(|| {
            wait_workers_done(&done, &panicked, 1, Duration::from_secs(5), "dx-spinkv");
        });
        assert!(res.is_err(), "coordinator must fail cleanly when a worker panics");
        assert!(t0.elapsed() < Duration::from_secs(1), "panic detection took {:?}", t0.elapsed());
        assert!(h.join().is_err());
    }

    #[test]
    fn worker_wait_times_out_when_worker_stalls() {
        let done = AtomicU32::new(0);
        let panicked = AtomicBool::new(false);
        let t0 = Instant::now();
        let res = std::panic::catch_unwind(|| {
            wait_workers_done(&done, &panicked, 1, Duration::from_millis(25), "dx-lfm3spin");
        });
        assert!(res.is_err(), "stalled completion loop must time out instead of hanging");
        assert!(t0.elapsed() < Duration::from_secs(1), "timeout detection took {:?}", t0.elapsed());
    }

    #[test]
    fn gemma4_spin_pool_alternating_kvh_has_no_epoch_skew() {
        let (heads, hd, slots) = (8usize, 64usize, 32usize);
        let mut kv0 = Gemma4LayerKv::new(hd, 4, slots); // sliding: active = 4 on 4 threads
        let mut kv1 = Gemma4LayerKv::new(hd, 2, slots); // global:  active = 2 on 4 threads
        for dtype in [KvDtype::Bf16, KvDtype::Int8] {
            kv0.set_dtype(dtype);
            kv1.set_dtype(dtype);
            for pos in 0..24 {
                let k0: Vec<f32> = (0..4 * hd).map(|i| (((i * 7 + pos * 3) % 29) as f32 - 14.0) * 0.08).collect();
                let v0: Vec<f32> = (0..4 * hd).map(|i| (((i * 11 + pos * 5) % 27) as f32 - 13.0) * 0.08).collect();
                kv0.write_slot(pos % slots, &k0, &v0, dtype);
                let k1: Vec<f32> = (0..2 * hd).map(|i| (((i * 13 + pos * 7) % 31) as f32 - 15.0) * 0.08).collect();
                let v1: Vec<f32> = (0..2 * hd).map(|i| (((i * 17 + pos * 2) % 23) as f32 - 11.0) * 0.08).collect();
                kv1.write_slot(pos % slots, &k1, &v1, dtype);
            }
            let store = Arc::new(vec![RwLock::new(kv0), RwLock::new(kv1)]);
            let mut pool = Gemma4SpinPool::new(Arc::clone(&store), heads, hd, slots, 4).expect("gemma4 spin pool");
            let mut probs_ref = vec![0.0f32; heads * slots];
            let mut out_pool = vec![0.0f32; heads * hd];
            let mut out_ref = vec![0.0f32; heads * hd];
            for step in 0..200usize {
                let kv_idx = step % 2;
                let pos = 16 + (step % 8);
                let q: Vec<f32> = (0..heads * hd).map(|i| (((i * 5 + step * 3) % 29) as f32 - 14.0) * 0.07).collect();
                pool.attend(kv_idx, dtype, &q, pos, slots, &mut out_pool);
                let guard = store[kv_idx].read().unwrap();
                gemma4_attend_kv_range(&guard, dtype, heads, 0, guard.kvh, &q, pos, slots, &mut probs_ref, &mut out_ref);
                for (i, (&got, &want)) in out_pool.iter().zip(&out_ref).enumerate() {
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "epoch skew mismatch dtype={dtype:?} step={step} kv_idx={kv_idx} idx={i}"
                    );
                }
            }
            drop(pool);
            // Re-extract layers for next dtype iteration.
            let mut v = Arc::try_unwrap(store).unwrap();
            kv1 = v.pop().unwrap().into_inner().unwrap();
            kv0 = v.pop().unwrap().into_inner().unwrap();
        }
    }
}
