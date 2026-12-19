// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Host math with a fixed evaluation order.
//!
//! Every reduction and fused multiply-add below is spelled out, so results do not depend
//! on the compiler or CPU. The order matches the C++ 3.0 runtime built as documented
//! (GCC, `-O3 -march=native -fopenmp-simd` on the Zen 5 DX-M1 hosts): `omp simd`
//! reductions there run 16 lanes, the loop tail lands in lane 0, and the lanes are summed
//! in index order. The dense decoders were compiled with FMA contraction, LFM3 without.

use std::hint::black_box;

pub(crate) fn fp24_trunc(v: f32) -> f32 {
    f32::from_bits(v.to_bits() & !0xff)
}

/// Round a wide intermediate to 16 significant bits, ties to even. Forming the product
/// of two FP32 values in f64 is exact and avoids rounding it first to f32.
pub(crate) fn fp24_round_wide(v: f64) -> f32 {
    let u = v.to_bits();
    let (drop, half) = (1u64 << 37, 1u64 << 36);
    let rest = u & (drop - 1);
    let mut rounded = u - rest;
    if rest > half || (rest == half && rounded & drop != 0) {
        rounded += drop;
    }
    f64::from_bits(rounded) as f32
}

pub(crate) fn fp24_mul(a: f32, b: f32) -> f32 {
    fp24_round_wide(f64::from(a) * f64::from(b))
}

/// Lanes of every vectorised reduction.
pub const LANES: usize = 16;

/// Dense-decoder dot product: 16 f32 lanes of separately rounded products, the tail
/// fused into lane 0, lanes summed in order from zero.
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let (xs, x_tail) = a.as_chunks::<LANES>();
    let (ys, y_tail) = b[..a.len()].as_chunks::<LANES>();
    let mut lanes = [0.0f32; LANES];
    for (x, y) in xs.iter().zip(ys) {
        for l in 0..LANES {
            lanes[l] += x[l] * y[l];
        }
    }
    for (x, y) in x_tail.iter().zip(y_tail) {
        lanes[0] = x.mul_add(*y, lanes[0]);
    }
    // Keeping the lanes opaque makes LLVM sum them from memory like GCC does; it otherwise
    // spills the running sum around every add. The order and values are unchanged.
    let mut sum = 0.0f32;
    for l in black_box(lanes) {
        sum += l;
    }
    sum
}

/// Four [`dot`] products of `q` with `k[0..4]`, each in the order of [`dot`]. The four
/// in-order lane sums interleave, which hides their add latency.
#[inline]
pub fn dot4(q: &[f32], k: [&[f32]; 4]) -> [f32; 4] {
    let n = q.len();
    let (qs, q_tail) = q.as_chunks::<LANES>();
    let ks = k.map(|k| k[..n].as_chunks::<LANES>());
    let mut lanes = [[0.0f32; LANES]; 4];
    for (c, qc) in qs.iter().enumerate() {
        for (lane, (kc, _)) in lanes.iter_mut().zip(&ks) {
            let kc = &kc[c];
            for l in 0..LANES {
                lane[l] += qc[l] * kc[l];
            }
        }
    }
    // As in `dot`: the opaque lanes are summed from memory.
    let lanes = black_box(lanes);
    let mut sums = [0.0f32; 4];
    for ((sum, lane), (_, k_tail)) in sums.iter_mut().zip(&lanes).zip(&ks) {
        let mut first = lane[0];
        for (x, y) in q_tail.iter().zip(*k_tail) {
            first = x.mul_add(*y, first);
        }
        *sum += first;
    }
    for l in 1..LANES {
        for (sum, lane) in sums.iter_mut().zip(&lanes) {
            *sum += lane[l];
        }
    }
    sums
}

/// Fast-math dot product: deterministic 8-lane FMA reduction matching across NEON, AVX2+FMA,
/// scalar fallback, and [`crate::host_simd::dot4_f32_fast`]. Differs from non-FMA ordered [`dot`]
/// only by FMA rounding in cancellation cases.
#[inline]
pub fn dot_fast(a: &[f32], b: &[f32]) -> f32 {
    crate::host_simd::dot_f32_fast(a, b)
}

/// [`rms`] with SIMD [`crate::host_simd::sum_sq_f32`].
#[inline]
pub fn rms_fast(input: &[f32], weight: &[f32], out: &mut [f32], epsilon: f32) {
    if input.is_empty() {
        return;
    }
    let factor = 1.0 / (crate::host_simd::sum_sq_f32(input) / input.len() as f32 + epsilon).sqrt();
    for ((o, &x), &w) in out.iter_mut().zip(input).zip(weight) {
        *o = (x * factor) * w;
    }
}

/// [`rms_in_place`] with SIMD [`crate::host_simd::sum_sq_f32`].
#[inline]
pub fn rms_in_place_fast(x: &mut [f32], weight: &[f32], epsilon: f32) {
    if x.is_empty() {
        return;
    }
    let factor = 1.0 / (crate::host_simd::sum_sq_f32(x) / x.len() as f32 + epsilon).sqrt();
    for (v, &w) in x.iter_mut().zip(weight) {
        *v = (*v * factor) * w;
    }
}

/// Dense-decoder RMSNorm into `out`.
#[inline]
pub fn rms(input: &[f32], weight: &[f32], out: &mut [f32], epsilon: f32) {
    let factor = 1.0 / (dot(input, input) / input.len() as f32 + epsilon).sqrt();
    for ((o, &x), &w) in out.iter_mut().zip(input).zip(weight) {
        *o = (x * factor) * w;
    }
}

/// In-place dense-decoder RMSNorm.
#[inline]
pub fn rms_in_place(x: &mut [f32], weight: &[f32], epsilon: f32) {
    let factor = 1.0 / (dot(x, x) / x.len() as f32 + epsilon).sqrt();
    for (v, &w) in x.iter_mut().zip(weight) {
        *v = (*v * factor) * w;
    }
}

/// Dense-decoder rotary embedding on one head (`cos`, `sin` hold `len / 2` values):
/// `x = fma(a, c, -(b * s))`, `y = fma(b, c, a * s)`.
#[inline]
pub fn rotate(v: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = v.len() / 2;
    let (lo, hi) = v.split_at_mut(half);
    for (((a, b), &c), &s) in lo.iter_mut().zip(hi.iter_mut()).zip(&cos[..half]).zip(&sin[..half]) {
        let (x, y) = (*a, *b);
        *a = x.mul_add(c, -(y * s));
        *b = y.mul_add(c, x * s);
    }
}

/// `r[i] = fma(p, v[i], r[i])`.
#[inline]
pub fn axpy(p: f32, v: &[f32], r: &mut [f32]) {
    for (r, &v) in r.iter_mut().zip(v) {
        *r = p.mul_add(v, *r);
    }
}

/// SiLU(gate) * up, evaluated as `(g / (1 + exp(-g))) * u`.
#[inline]
pub fn swiglu(gate: &[f32], up: &[f32], out: &mut [f32]) {
    for ((o, &g), &u) in out.iter_mut().zip(gate).zip(up) {
        *o = (g / (1.0 + (-g).exp())) * u;
    }
}

/// `max(1e-8, max |x[i] * s[i]|)`. A maximum does not depend on the order it is taken in
/// (NaN products are skipped either way), so 16 lanes run independently.
#[inline]
pub fn scaled_absmax(x: &[f32], s: &[f32]) -> f32 {
    let n = x.len().min(s.len());
    let (xs, x_tail) = x[..n].as_chunks::<LANES>();
    let (ss, s_tail) = s[..n].as_chunks::<LANES>();
    let mut lanes = [1.0e-8f32; LANES];
    for (xc, sc) in xs.iter().zip(ss) {
        for l in 0..LANES {
            let a = (xc[l] * sc[l]).abs();
            lanes[l] = if lanes[l] < a { a } else { lanes[l] };
        }
    }
    let mut gain = 1.0e-8f32;
    for (&x, &s) in x_tail.iter().zip(s_tail) {
        let a = (x * s).abs();
        if gain < a {
            gain = a;
        }
    }
    for v in lanes {
        if gain < v {
            gain = v;
        }
    }
    gain
}

/// Per-token input normalisation before an INT8 projection: `scaled = (x * s) * (1 / gain)`
/// where `gain = max(1e-8, max |x * s|)`. Returns the gain.
#[inline]
pub fn normalize(input: &[f32], scale: &[f32], scaled: &mut [f32]) -> f32 {
    let gain = scaled_absmax(input, scale);
    let inverse = 1.0 / gain;
    for ((o, &x), &s) in scaled.iter_mut().zip(input).zip(scale) {
        *o = (x * s) * inverse;
    }
    gain
}

/// Index of the first maximum (`x[0]` when it is NaN; later NaNs are skipped). The
/// maximum is found over 16 independent lanes first, which does not depend on order, then
/// the first index holding it.
#[inline]
pub fn argmax(x: &[f32]) -> usize {
    let first = x[0];
    if first.is_nan() {
        return 0;
    }
    let (blocks, tail) = x.as_chunks::<LANES>();
    let mut lanes = [first; LANES];
    for b in blocks {
        for l in 0..LANES {
            lanes[l] = if lanes[l] < b[l] { b[l] } else { lanes[l] };
        }
    }
    let mut high = first;
    for &v in lanes.iter().chain(tail) {
        if high < v {
            high = v;
        }
    }
    x.iter().position(|&v| v == high).unwrap_or(0)
}

/// Dense-decoder attention for one token. `queries` holds `heads` rows of `head_dim`;
/// `keys` and `values` are head-major caches (`kv_heads` blocks of equal length, each a
/// run of `head_dim` rows by position) and `probs.len()` positions are live; `out` receives
/// `heads` rows. Scores use [`dot`] (four positions per call), the softmax sums in order,
/// and values accumulate with [`axpy`]. With `fast`, scores use [`dot_fast`] and the
/// softmax [`exp_cephes`].
#[allow(clippy::too_many_arguments)]
pub fn attend(
    queries: &[f32],
    keys: &[f32],
    values: &[f32],
    probs: &mut [f32],
    out: &mut [f32],
    kv_heads: usize,
    head_dim: usize,
    fast: bool,
) {
    let positions = probs.len();
    let heads = queries.len() / head_dim;
    if fast && heads > kv_heads && kv_heads > 0 {
        let group = heads / kv_heads;
        let block = keys.len() / kv_heads;
        let need = group * positions;
        let mut stack = [0.0f32; 4096];
        let mut heap = Vec::new();
        let gprobs: &mut [f32] = if need <= stack.len() {
            &mut stack[..need]
        } else {
            heap.resize(need, 0.0);
            &mut heap[..need]
        };
        for g in 0..kv_heads {
            let k = &keys[g * block..g * block + positions * head_dim];
            let v = &values[g * block..g * block + positions * head_dim];
            let qs = &queries[g * group * head_dim..(g + 1) * group * head_dim];
            let os = &mut out[g * group * head_dim..(g + 1) * group * head_dim];
            attend_group_fast(qs, k, v, positions, head_dim, gprobs, os);
        }
        return;
    }
    for (head, result) in out[..heads * head_dim].chunks_exact_mut(head_dim).enumerate() {
        let (k, v) = head_kv(keys, values, heads, kv_heads, head_dim, positions, head);
        attend_head(&queries[head * head_dim..(head + 1) * head_dim], k, v, probs, result, fast);
    }
}

/// [`attend`] with the KV groups (when `fast` and `kv_heads >= 2`) or heads spread over `pool`;
/// `probs` holds one row of `positions` scores per head.
#[allow(clippy::too_many_arguments)]
pub fn attend_on(
    pool: &rayon::ThreadPool,
    queries: &[f32],
    keys: &[f32],
    values: &[f32],
    positions: usize,
    probs: &mut [f32],
    out: &mut [f32],
    kv_heads: usize,
    head_dim: usize,
    fast: bool,
) {
    use rayon::prelude::*;
    let heads = queries.len() / head_dim;
    if fast && heads > kv_heads && kv_heads >= 2 {
        let group = heads / kv_heads;
        let block = keys.len() / kv_heads;
        pool.install(|| {
            out[..heads * head_dim]
                .par_chunks_mut(group * head_dim)
                .zip(probs[..heads * positions].par_chunks_mut(group * positions))
                .enumerate()
                .for_each(|(g, (os, gp))| {
                    let k = &keys[g * block..g * block + positions * head_dim];
                    let v = &values[g * block..g * block + positions * head_dim];
                    let qs = &queries[g * group * head_dim..(g + 1) * group * head_dim];
                    attend_group_fast(qs, k, v, positions, head_dim, gp, os);
                });
        });
        return;
    }
    pool.install(|| {
        out[..heads * head_dim]
            .par_chunks_mut(head_dim)
            .zip(probs[..heads * positions].par_chunks_mut(positions))
            .enumerate()
            .for_each(|(head, (result, p))| {
                let (k, v) = head_kv(keys, values, heads, kv_heads, head_dim, positions, head);
                attend_head(&queries[head * head_dim..(head + 1) * head_dim], k, v, p, result, fast);
            });
    });
}

/// GQA-grouped fast attention: reads each 4-row cached K and V tile once across all `group` Q
/// heads, cutting KV memory traffic by `group`x (2x-8x) with bit-identical SIMD math to
/// [`attend_head`].
fn attend_group_fast(
    qs: &[f32],
    k: &[f32],
    v: &[f32],
    positions: usize,
    head_dim: usize,
    probs: &mut [f32],
    out: &mut [f32],
) {
    if head_dim == 0 || positions == 0 {
        out.fill(0.0);
        return;
    }
    let group = qs.len() / head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut pos = 0;
    while pos + 4 <= positions {
        let r = [
            &k[pos * head_dim..(pos + 1) * head_dim],
            &k[(pos + 1) * head_dim..(pos + 2) * head_dim],
            &k[(pos + 2) * head_dim..(pos + 3) * head_dim],
            &k[(pos + 3) * head_dim..(pos + 4) * head_dim],
        ];
        for qh in 0..group {
            let q = &qs[qh * head_dim..(qh + 1) * head_dim];
            let scores = crate::host_simd::dot4_f32_fast(q, r);
            let p = &mut probs[qh * positions + pos..qh * positions + pos + 4];
            for (dst, s) in p.iter_mut().zip(scores) {
                *dst = s * scale;
            }
        }
        pos += 4;
    }
    while pos < positions {
        let krow = &k[pos * head_dim..(pos + 1) * head_dim];
        for qh in 0..group {
            let q = &qs[qh * head_dim..(qh + 1) * head_dim];
            probs[qh * positions + pos] = crate::host_simd::dot_f32_fast(q, krow) * scale;
        }
        pos += 1;
    }
    for qh in 0..group {
        crate::host_simd::softmax_fast_in_place(&mut probs[qh * positions..(qh + 1) * positions]);
    }
    out.fill(0.0);
    let mut pos = 0;
    while pos + 4 <= positions {
        let vr = [
            &v[pos * head_dim..(pos + 1) * head_dim],
            &v[(pos + 1) * head_dim..(pos + 2) * head_dim],
            &v[(pos + 2) * head_dim..(pos + 3) * head_dim],
            &v[(pos + 3) * head_dim..(pos + 4) * head_dim],
        ];
        for qh in 0..group {
            let p = &probs[qh * positions + pos..qh * positions + pos + 4];
            crate::host_simd::axpy4_f32([p[0], p[1], p[2], p[3]], vr, &mut out[qh * head_dim..(qh + 1) * head_dim]);
        }
        pos += 4;
    }
    while pos < positions {
        let vrow = &v[pos * head_dim..(pos + 1) * head_dim];
        for qh in 0..group {
            let w = probs[qh * positions + pos];
            axpy(w, vrow, &mut out[qh * head_dim..(qh + 1) * head_dim]);
        }
        pos += 1;
    }
}

/// Round f32 to IEEE-754 bfloat16 (round-to-nearest-even).
#[inline]
pub fn f32_to_bf16(x: f32) -> u16 {
    let u = x.to_bits();
    let r = u.wrapping_add(0x7fff + ((u >> 16) & 1));
    (r >> 16) as u16
}

#[inline]
fn softmax_cephes_fast(p: &mut [f32]) {
    let high = max(p);
    let (chunks, tail) = p.as_chunks_mut::<LANES>();
    let mut sum_lanes = [0.0f32; LANES];
    for ch in chunks {
        for l in 0..LANES {
            let e = exp_cephes(ch[l] - high);
            ch[l] = e;
            sum_lanes[l] += e;
        }
    }
    let mut half = [0.0f32; 8];
    for l in 0..8 {
        half[l] = sum_lanes[l] + sum_lanes[l + 8];
    }
    let mut total = hsum8(half);
    for x in tail {
        let e = exp_cephes(*x - high);
        *x = e;
        total += e;
    }
    let inv = 1.0 / total;
    for x in p.iter_mut() {
        *x *= inv;
    }
}

#[inline(always)]
fn dot1_bf16(q: &[f32], k0: &[u16]) -> f32 {
    let n = q.len();
    let (qs, qt) = q.as_chunks::<LANES>();
    let (k0s, k0t) = k0[..n].as_chunks::<LANES>();
    let mut a0 = [0.0f32; LANES];
    for (qc, c0) in qs.iter().zip(k0s) {
        for l in 0..LANES {
            a0[l] = qc[l].mul_add(f32::from_bits(u32::from(c0[l]) << 16), a0[l]);
        }
    }
    let mut h0 = [0.0f32; 8];
    for l in 0..8 {
        h0[l] = a0[l] + a0[l + 8];
    }
    let mut sum = hsum8(h0);
    for (&qv, &kv) in qt.iter().zip(k0t) {
        sum = qv.mul_add(f32::from_bits(u32::from(kv) << 16), sum);
    }
    sum
}

#[inline(always)]
fn dot4_bf16(q: &[f32], k0: &[u16], k1: &[u16], k2: &[u16], k3: &[u16]) -> [f32; 4] {
    let n = q.len();
    let (qs, qt) = q.as_chunks::<LANES>();
    let (k0s, k0t) = k0[..n].as_chunks::<LANES>();
    let (k1s, k1t) = k1[..n].as_chunks::<LANES>();
    let (k2s, k2t) = k2[..n].as_chunks::<LANES>();
    let (k3s, k3t) = k3[..n].as_chunks::<LANES>();
    let mut a0 = [0.0f32; LANES];
    let mut a1 = [0.0f32; LANES];
    let mut a2 = [0.0f32; LANES];
    let mut a3 = [0.0f32; LANES];
    for c in 0..qs.len() {
        let qc = &qs[c];
        let (c0, c1, c2, c3) = (&k0s[c], &k1s[c], &k2s[c], &k3s[c]);
        for l in 0..LANES {
            let qv = qc[l];
            a0[l] = qv.mul_add(f32::from_bits(u32::from(c0[l]) << 16), a0[l]);
            a1[l] = qv.mul_add(f32::from_bits(u32::from(c1[l]) << 16), a1[l]);
            a2[l] = qv.mul_add(f32::from_bits(u32::from(c2[l]) << 16), a2[l]);
            a3[l] = qv.mul_add(f32::from_bits(u32::from(c3[l]) << 16), a3[l]);
        }
    }
    let (mut h0, mut h1, mut h2, mut h3) = ([0.0f32; 8], [0.0f32; 8], [0.0f32; 8], [0.0f32; 8]);
    for l in 0..8 {
        h0[l] = a0[l] + a0[l + 8];
        h1[l] = a1[l] + a1[l + 8];
        h2[l] = a2[l] + a2[l + 8];
        h3[l] = a3[l] + a3[l + 8];
    }
    let mut out = [hsum8(h0), hsum8(h1), hsum8(h2), hsum8(h3)];
    for i in 0..qt.len() {
        let qv = qt[i];
        out[0] = qv.mul_add(f32::from_bits(u32::from(k0t[i]) << 16), out[0]);
        out[1] = qv.mul_add(f32::from_bits(u32::from(k1t[i]) << 16), out[1]);
        out[2] = qv.mul_add(f32::from_bits(u32::from(k2t[i]) << 16), out[2]);
        out[3] = qv.mul_add(f32::from_bits(u32::from(k3t[i]) << 16), out[3]);
    }
    out
}

#[inline(always)]
fn axpy1_bf16(w: f32, v0: &[u16], r: &mut [f32]) {
    let n = r.len();
    let (rs, rt) = r.as_chunks_mut::<LANES>();
    let (v0s, v0t) = v0[..n].as_chunks::<LANES>();
    for (rc, c0) in rs.iter_mut().zip(v0s) {
        for l in 0..LANES {
            rc[l] = w.mul_add(f32::from_bits(u32::from(c0[l]) << 16), rc[l]);
        }
    }
    for (rv, &vv) in rt.iter_mut().zip(v0t) {
        *rv = w.mul_add(f32::from_bits(u32::from(vv) << 16), *rv);
    }
}

#[inline(always)]
fn axpy4_bf16(w: [f32; 4], v0: &[u16], v1: &[u16], v2: &[u16], v3: &[u16], r: &mut [f32]) {
    let n = r.len();
    let (rs, rt) = r.as_chunks_mut::<LANES>();
    let (v0s, v0t) = v0[..n].as_chunks::<LANES>();
    let (v1s, v1t) = v1[..n].as_chunks::<LANES>();
    let (v2s, v2t) = v2[..n].as_chunks::<LANES>();
    let (v3s, v3t) = v3[..n].as_chunks::<LANES>();
    for c in 0..rs.len() {
        let rc = &mut rs[c];
        let (c0, c1, c2, c3) = (&v0s[c], &v1s[c], &v2s[c], &v3s[c]);
        for l in 0..LANES {
            let mut acc = rc[l];
            acc = w[0].mul_add(f32::from_bits(u32::from(c0[l]) << 16), acc);
            acc = w[1].mul_add(f32::from_bits(u32::from(c1[l]) << 16), acc);
            acc = w[2].mul_add(f32::from_bits(u32::from(c2[l]) << 16), acc);
            acc = w[3].mul_add(f32::from_bits(u32::from(c3[l]) << 16), acc);
            rc[l] = acc;
        }
    }
    for i in 0..rt.len() {
        let mut acc = rt[i];
        acc = w[0].mul_add(f32::from_bits(u32::from(v0t[i]) << 16), acc);
        acc = w[1].mul_add(f32::from_bits(u32::from(v1t[i]) << 16), acc);
        acc = w[2].mul_add(f32::from_bits(u32::from(v2t[i]) << 16), acc);
        acc = w[3].mul_add(f32::from_bits(u32::from(v3t[i]) << 16), acc);
        rt[i] = acc;
    }
}

#[inline(always)]
fn unpack_bf16_slice(src: &[u16], dst: &mut [f32]) {
    let (sc, st) = src.as_chunks::<LANES>();
    let (dc, dt) = dst.as_chunks_mut::<LANES>();
    for (s, d) in sc.iter().zip(dc.iter_mut()) {
        for l in 0..LANES {
            d[l] = f32::from_bits(u32::from(s[l]) << 16);
        }
    }
    for (&s, d) in st.iter().zip(dt.iter_mut()) {
        *d = f32::from_bits(u32::from(s) << 16);
    }
}

#[inline(always)]
fn dot1_f32(q: &[f32], k0: &[f32]) -> f32 {
    let n = q.len();
    let (qs, qt) = q.as_chunks::<LANES>();
    let (k0s, k0t) = k0[..n].as_chunks::<LANES>();
    let mut a0 = [0.0f32; LANES];
    for (qc, c0) in qs.iter().zip(k0s) {
        for l in 0..LANES {
            a0[l] = qc[l].mul_add(c0[l], a0[l]);
        }
    }
    let mut h0 = [0.0f32; 8];
    for l in 0..8 {
        h0[l] = a0[l] + a0[l + 8];
    }
    let mut sum = hsum8(h0);
    for (&qv, &kv) in qt.iter().zip(k0t) {
        sum = qv.mul_add(kv, sum);
    }
    sum
}

#[inline(always)]
fn dot4_f32(q: &[f32], k0: &[f32], k1: &[f32], k2: &[f32], k3: &[f32]) -> [f32; 4] {
    let n = q.len();
    let (qs, qt) = q.as_chunks::<LANES>();
    let (k0s, k0t) = k0[..n].as_chunks::<LANES>();
    let (k1s, k1t) = k1[..n].as_chunks::<LANES>();
    let (k2s, k2t) = k2[..n].as_chunks::<LANES>();
    let (k3s, k3t) = k3[..n].as_chunks::<LANES>();
    let mut a0 = [0.0f32; LANES];
    let mut a1 = [0.0f32; LANES];
    let mut a2 = [0.0f32; LANES];
    let mut a3 = [0.0f32; LANES];
    for c in 0..qs.len() {
        let qc = &qs[c];
        let (c0, c1, c2, c3) = (&k0s[c], &k1s[c], &k2s[c], &k3s[c]);
        for l in 0..LANES {
            let qv = qc[l];
            a0[l] = qv.mul_add(c0[l], a0[l]);
            a1[l] = qv.mul_add(c1[l], a1[l]);
            a2[l] = qv.mul_add(c2[l], a2[l]);
            a3[l] = qv.mul_add(c3[l], a3[l]);
        }
    }
    let (mut h0, mut h1, mut h2, mut h3) = ([0.0f32; 8], [0.0f32; 8], [0.0f32; 8], [0.0f32; 8]);
    for l in 0..8 {
        h0[l] = a0[l] + a0[l + 8];
        h1[l] = a1[l] + a1[l + 8];
        h2[l] = a2[l] + a2[l + 8];
        h3[l] = a3[l] + a3[l + 8];
    }
    let mut out = [hsum8(h0), hsum8(h1), hsum8(h2), hsum8(h3)];
    for i in 0..qt.len() {
        let qv = qt[i];
        out[0] = qv.mul_add(k0t[i], out[0]);
        out[1] = qv.mul_add(k1t[i], out[1]);
        out[2] = qv.mul_add(k2t[i], out[2]);
        out[3] = qv.mul_add(k3t[i], out[3]);
    }
    out
}

#[inline(always)]
fn axpy1_f32(w: f32, v0: &[f32], r: &mut [f32]) {
    let n = r.len();
    let (rs, rt) = r.as_chunks_mut::<LANES>();
    let (v0s, v0t) = v0[..n].as_chunks::<LANES>();
    for (rc, c0) in rs.iter_mut().zip(v0s) {
        for l in 0..LANES {
            rc[l] = w.mul_add(c0[l], rc[l]);
        }
    }
    for (rv, &vv) in rt.iter_mut().zip(v0t) {
        *rv = w.mul_add(vv, *rv);
    }
}

#[inline(always)]
fn axpy4_f32(w: [f32; 4], v0: &[f32], v1: &[f32], v2: &[f32], v3: &[f32], r: &mut [f32]) {
    let n = r.len();
    let (rs, rt) = r.as_chunks_mut::<LANES>();
    let (v0s, v0t) = v0[..n].as_chunks::<LANES>();
    let (v1s, v1t) = v1[..n].as_chunks::<LANES>();
    let (v2s, v2t) = v2[..n].as_chunks::<LANES>();
    let (v3s, v3t) = v3[..n].as_chunks::<LANES>();
    for c in 0..rs.len() {
        let rc = &mut rs[c];
        let (c0, c1, c2, c3) = (&v0s[c], &v1s[c], &v2s[c], &v3s[c]);
        for l in 0..LANES {
            let mut acc = rc[l];
            acc = w[0].mul_add(c0[l], acc);
            acc = w[1].mul_add(c1[l], acc);
            acc = w[2].mul_add(c2[l], acc);
            acc = w[3].mul_add(c3[l], acc);
            rc[l] = acc;
        }
    }
    for i in 0..rt.len() {
        let mut acc = rt[i];
        acc = w[0].mul_add(v0t[i], acc);
        acc = w[1].mul_add(v1t[i], acc);
        acc = w[2].mul_add(v2t[i], acc);
        acc = w[3].mul_add(v3t[i], acc);
        rt[i] = acc;
    }
}

/// One KV group of BF16-KV attention in safe AVX-512 Rust:
/// - For GQA groups >= 2 with head_dim <= 256, unpack 4 BF16 rows once into L1 and reuse
///   across all queries in the group with 4-way unrolled dot4_f32 + axpy4_f32.
/// - Otherwise fall back to direct BF16 dot4_bf16 / axpy4_bf16.
fn attend_group_bf16(
    qs: &[f32],
    k: &[u16],
    v: &[u16],
    positions: usize,
    head_dim: usize,
    probs: &mut [f32],
    out: &mut [f32],
) {
    let group = qs.len() / head_dim;
    let scale = 1.0 / (head_dim as f32).sqrt();
    out.fill(0.0);
    if group >= 2 && head_dim <= 256 {
        let mut b0 = [0.0f32; 256];
        let mut b1 = [0.0f32; 256];
        let mut b2 = [0.0f32; 256];
        let mut b3 = [0.0f32; 256];
        let mut i = 0;
        while i + 4 <= positions {
            unpack_bf16_slice(&k[i * head_dim..(i + 1) * head_dim], &mut b0[..head_dim]);
            unpack_bf16_slice(&k[(i + 1) * head_dim..(i + 2) * head_dim], &mut b1[..head_dim]);
            unpack_bf16_slice(&k[(i + 2) * head_dim..(i + 3) * head_dim], &mut b2[..head_dim]);
            unpack_bf16_slice(&k[(i + 3) * head_dim..(i + 4) * head_dim], &mut b3[..head_dim]);
            for qh in 0..group {
                let q = &qs[qh * head_dim..(qh + 1) * head_dim];
                let d = dot4_f32(q, &b0[..head_dim], &b1[..head_dim], &b2[..head_dim], &b3[..head_dim]);
                let p = &mut probs[qh * positions + i..qh * positions + i + 4];
                p[0] = d[0] * scale;
                p[1] = d[1] * scale;
                p[2] = d[2] * scale;
                p[3] = d[3] * scale;
            }
            i += 4;
        }
        while i < positions {
            unpack_bf16_slice(&k[i * head_dim..(i + 1) * head_dim], &mut b0[..head_dim]);
            for qh in 0..group {
                let q = &qs[qh * head_dim..(qh + 1) * head_dim];
                probs[qh * positions + i] = dot1_f32(q, &b0[..head_dim]) * scale;
            }
            i += 1;
        }
        for qh in 0..group {
            softmax_cephes_fast(&mut probs[qh * positions..(qh + 1) * positions]);
        }
        let mut i = 0;
        while i + 4 <= positions {
            unpack_bf16_slice(&v[i * head_dim..(i + 1) * head_dim], &mut b0[..head_dim]);
            unpack_bf16_slice(&v[(i + 1) * head_dim..(i + 2) * head_dim], &mut b1[..head_dim]);
            unpack_bf16_slice(&v[(i + 2) * head_dim..(i + 3) * head_dim], &mut b2[..head_dim]);
            unpack_bf16_slice(&v[(i + 3) * head_dim..(i + 4) * head_dim], &mut b3[..head_dim]);
            for qh in 0..group {
                let base = qh * positions + i;
                let w = [probs[base], probs[base + 1], probs[base + 2], probs[base + 3]];
                axpy4_f32(
                    w,
                    &b0[..head_dim],
                    &b1[..head_dim],
                    &b2[..head_dim],
                    &b3[..head_dim],
                    &mut out[qh * head_dim..(qh + 1) * head_dim],
                );
            }
            i += 4;
        }
        while i < positions {
            unpack_bf16_slice(&v[i * head_dim..(i + 1) * head_dim], &mut b0[..head_dim]);
            for qh in 0..group {
                let w = probs[qh * positions + i];
                axpy1_f32(w, &b0[..head_dim], &mut out[qh * head_dim..(qh + 1) * head_dim]);
            }
            i += 1;
        }
        return;
    }
    for qh in 0..group {
        let q = &qs[qh * head_dim..(qh + 1) * head_dim];
        let p = &mut probs[qh * positions..(qh + 1) * positions];
        let mut i = 0;
        while i + 4 <= positions {
            let d = dot4_bf16(
                q,
                &k[i * head_dim..(i + 1) * head_dim],
                &k[(i + 1) * head_dim..(i + 2) * head_dim],
                &k[(i + 2) * head_dim..(i + 3) * head_dim],
                &k[(i + 3) * head_dim..(i + 4) * head_dim],
            );
            p[i] = d[0] * scale;
            p[i + 1] = d[1] * scale;
            p[i + 2] = d[2] * scale;
            p[i + 3] = d[3] * scale;
            i += 4;
        }
        while i < positions {
            p[i] = dot1_bf16(q, &k[i * head_dim..(i + 1) * head_dim]) * scale;
            i += 1;
        }
        softmax_cephes_fast(p);
        let o = &mut out[qh * head_dim..(qh + 1) * head_dim];
        let mut i = 0;
        while i + 4 <= positions {
            axpy4_bf16(
                [p[i], p[i + 1], p[i + 2], p[i + 3]],
                &v[i * head_dim..(i + 1) * head_dim],
                &v[(i + 1) * head_dim..(i + 2) * head_dim],
                &v[(i + 2) * head_dim..(i + 3) * head_dim],
                &v[(i + 3) * head_dim..(i + 4) * head_dim],
                o,
            );
            i += 4;
        }
        while i < positions {
            axpy1_bf16(p[i], &v[i * head_dim..(i + 1) * head_dim], o);
            i += 1;
        }
    }
}

/// Quantize one FP32 head row symmetrically to INT8 (`[-127, 127]`), returning the dequant scale.
#[inline]
pub(crate) fn quant_row_i8(src: &[f32], dst: &mut [i8]) -> f32 {
    debug_assert_eq!(src.len(), dst.len());
    let mut mx = 0.0f32;
    for &x in src {
        let a = x.abs();
        if a > mx {
            mx = a;
        }
    }
    if mx == 0.0 {
        dst.fill(0);
        return 0.0;
    }
    let scale = mx / 127.0;
    let inv = 127.0 / mx;
    for (d, &x) in dst.iter_mut().zip(src) {
        *d = (x * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
    }
    scale
}

/// Signed INT8 dot product using 16-bit products so LLVM emits AVX-512 VNNI `vpmaddwd`/`vpdpwssd`.
#[inline(always)]
fn dot_i8_vnni(a: &[i8], b: &[i8]) -> i32 {
    let mut s = 0i32;
    for (&x, &y) in a.iter().zip(b) {
        s += i32::from(i16::from(x) * i16::from(y));
    }
    s
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn attend_q8_g3_hd128(
    qs: &[f32],
    k: &[i8],
    ks: &[f32],
    v: &[i8],
    vs: &[f32],
    positions: usize,
    probs: &mut [f32],
    out: &mut [f32],
) {
    let scale = 1.0f32 / (128.0f32).sqrt();
    let mut qi8 = [[0i8; 128]; 3];
    let mut qsc = [0.0f32; 3];
    for qi in 0..3 {
        qsc[qi] = quant_row_i8(&qs[qi * 128..(qi + 1) * 128], &mut qi8[qi]) * scale;
    }
    let krows = k[..positions * 128].as_chunks::<128>().0;
    let mut pos = 0;
    while pos + 2 <= positions {
        let (kr0, kr1) = (&krows[pos], &krows[pos + 1]);
        let (s0, s1) = (ks[pos], ks[pos + 1]);
        probs[pos] = (dot_i8_vnni(&qi8[0], kr0) as f32) * (qsc[0] * s0);
        probs[pos + 1] = (dot_i8_vnni(&qi8[0], kr1) as f32) * (qsc[0] * s1);
        probs[positions + pos] = (dot_i8_vnni(&qi8[1], kr0) as f32) * (qsc[1] * s0);
        probs[positions + pos + 1] = (dot_i8_vnni(&qi8[1], kr1) as f32) * (qsc[1] * s1);
        probs[2 * positions + pos] = (dot_i8_vnni(&qi8[2], kr0) as f32) * (qsc[2] * s0);
        probs[2 * positions + pos + 1] = (dot_i8_vnni(&qi8[2], kr1) as f32) * (qsc[2] * s1);
        pos += 2;
    }
    if pos < positions {
        let (kr0, s0) = (&krows[pos], ks[pos]);
        probs[pos] = (dot_i8_vnni(&qi8[0], kr0) as f32) * (qsc[0] * s0);
        probs[positions + pos] = (dot_i8_vnni(&qi8[1], kr0) as f32) * (qsc[1] * s0);
        probs[2 * positions + pos] = (dot_i8_vnni(&qi8[2], kr0) as f32) * (qsc[2] * s0);
    }
    for qi in 0..3 {
        let p = &mut probs[qi * positions..(qi + 1) * positions];
        softmax_cephes_fast(p);
        for (pv, &sv) in p.iter_mut().zip(&vs[..positions]) {
            *pv *= sv;
        }
    }
    let mut o0a = [[0.0f32; LANES]; 4];
    let mut o1a = [[0.0f32; LANES]; 4];
    let mut o2a = [[0.0f32; LANES]; 4];
    let mut o0b = [[0.0f32; LANES]; 4];
    let mut o1b = [[0.0f32; LANES]; 4];
    let mut o2b = [[0.0f32; LANES]; 4];
    for pos in 0..positions {
        let (vc, _) = v[pos * 128..(pos + 1) * 128].as_chunks::<LANES>();
        let (w0, w1, w2) = (probs[pos], probs[positions + pos], probs[2 * positions + pos]);
        for c in 0..4 {
            for l in 0..LANES {
                let f = f32::from(vc[c][l]);
                o0a[c][l] = w0.mul_add(f, o0a[c][l]);
                o1a[c][l] = w1.mul_add(f, o1a[c][l]);
                o2a[c][l] = w2.mul_add(f, o2a[c][l]);
            }
        }
        for c in 0..4 {
            for l in 0..LANES {
                let f = f32::from(vc[4 + c][l]);
                o0b[c][l] = w0.mul_add(f, o0b[c][l]);
                o1b[c][l] = w1.mul_add(f, o1b[c][l]);
                o2b[c][l] = w2.mul_add(f, o2b[c][l]);
            }
        }
    }
    for c in 0..4 {
        out[c * 16..(c + 1) * 16].copy_from_slice(&o0a[c]);
        out[64 + c * 16..64 + (c + 1) * 16].copy_from_slice(&o0b[c]);
        out[128 + c * 16..128 + (c + 1) * 16].copy_from_slice(&o1a[c]);
        out[192 + c * 16..192 + (c + 1) * 16].copy_from_slice(&o1b[c]);
        out[256 + c * 16..256 + (c + 1) * 16].copy_from_slice(&o2a[c]);
        out[320 + c * 16..320 + (c + 1) * 16].copy_from_slice(&o2b[c]);
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn attend_q8_g2_hd128(
    qs: &[f32],
    k: &[i8],
    ks: &[f32],
    v: &[i8],
    vs: &[f32],
    positions: usize,
    probs: &mut [f32],
    out: &mut [f32],
) {
    let scale = 1.0f32 / (128.0f32).sqrt();
    let mut qi8 = [[0i8; 128]; 2];
    let mut qsc = [0.0f32; 2];
    for qi in 0..2 {
        qsc[qi] = quant_row_i8(&qs[qi * 128..(qi + 1) * 128], &mut qi8[qi]) * scale;
    }
    for (pos, kr) in k[..positions * 128].as_chunks::<128>().0.iter().enumerate() {
        let s = ks[pos];
        probs[pos] = (dot_i8_vnni(&qi8[0], kr) as f32) * (qsc[0] * s);
        probs[positions + pos] = (dot_i8_vnni(&qi8[1], kr) as f32) * (qsc[1] * s);
    }
    for qi in 0..2 {
        let p = &mut probs[qi * positions..(qi + 1) * positions];
        softmax_cephes_fast(p);
        for (pv, &sv) in p.iter_mut().zip(&vs[..positions]) {
            *pv *= sv;
        }
    }
    let mut o0 = [[0.0f32; LANES]; 8];
    let mut o1 = [[0.0f32; LANES]; 8];
    for pos in 0..positions {
        let (vc, _) = v[pos * 128..(pos + 1) * 128].as_chunks::<LANES>();
        let (w0, w1) = (probs[pos], probs[positions + pos]);
        for c in 0..8 {
            for l in 0..LANES {
                let f = f32::from(vc[c][l]);
                o0[c][l] = w0.mul_add(f, o0[c][l]);
                o1[c][l] = w1.mul_add(f, o1[c][l]);
            }
        }
    }
    for c in 0..8 {
        out[c * 16..(c + 1) * 16].copy_from_slice(&o0[c]);
        out[128 + c * 16..128 + (c + 1) * 16].copy_from_slice(&o1[c]);
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn attend_q8_g4_hd64(
    qs: &[f32],
    k: &[i8],
    ks: &[f32],
    v: &[i8],
    vs: &[f32],
    positions: usize,
    probs: &mut [f32],
    out: &mut [f32],
) {
    let scale = 1.0f32 / (64.0f32).sqrt();
    let mut qi8 = [[0i8; 64]; 4];
    let mut qsc = [0.0f32; 4];
    for qi in 0..4 {
        qsc[qi] = quant_row_i8(&qs[qi * 64..(qi + 1) * 64], &mut qi8[qi]) * scale;
    }
    for (pos, kr) in k[..positions * 64].as_chunks::<64>().0.iter().enumerate() {
        let s = ks[pos];
        probs[pos] = (dot_i8_vnni(&qi8[0], kr) as f32) * (qsc[0] * s);
        probs[positions + pos] = (dot_i8_vnni(&qi8[1], kr) as f32) * (qsc[1] * s);
        probs[2 * positions + pos] = (dot_i8_vnni(&qi8[2], kr) as f32) * (qsc[2] * s);
        probs[3 * positions + pos] = (dot_i8_vnni(&qi8[3], kr) as f32) * (qsc[3] * s);
    }
    for qi in 0..4 {
        let p = &mut probs[qi * positions..(qi + 1) * positions];
        softmax_cephes_fast(p);
        for (pv, &sv) in p.iter_mut().zip(&vs[..positions]) {
            *pv *= sv;
        }
    }
    let mut o = [[[0.0f32; LANES]; 4]; 4];
    for pos in 0..positions {
        let (vc, _) = v[pos * 64..(pos + 1) * 64].as_chunks::<LANES>();
        let w = [probs[pos], probs[positions + pos], probs[2 * positions + pos], probs[3 * positions + pos]];
        for c in 0..4 {
            for l in 0..LANES {
                let f = f32::from(vc[c][l]);
                o[0][c][l] = w[0].mul_add(f, o[0][c][l]);
                o[1][c][l] = w[1].mul_add(f, o[1][c][l]);
                o[2][c][l] = w[2].mul_add(f, o[2][c][l]);
                o[3][c][l] = w[3].mul_add(f, o[3][c][l]);
            }
        }
    }
    for qi in 0..4 {
        for c in 0..4 {
            out[qi * 64 + c * 16..qi * 64 + (c + 1) * 16].copy_from_slice(&o[qi][c]);
        }
    }
}

/// Direct per-row symmetric INT8-KV attention over a single KV head slice `[positions, head_dim]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_q8_slice(
    qs: &[f32],
    k: &[i8],
    ks: &[f32],
    v: &[i8],
    vs: &[f32],
    positions: usize,
    head_dim: usize,
    probs: &mut [f32],
    out: &mut [f32],
) {
    let group = qs.len() / head_dim;
    if head_dim == 128 && group == 3 {
        attend_q8_g3_hd128(qs, k, ks, v, vs, positions, probs, out);
        return;
    }
    if head_dim == 128 && group == 2 {
        attend_q8_g2_hd128(qs, k, ks, v, vs, positions, probs, out);
        return;
    }
    if head_dim == 64 && group == 4 {
        attend_q8_g4_hd64(qs, k, ks, v, vs, positions, probs, out);
        return;
    }
    if positions == 0 || head_dim == 0 {
        out.fill(0.0);
        return;
    }
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    attend_q8_ring_scaled(qs, k, ks, v, vs, positions, positions - 1, positions, head_dim, scale, true, probs, out);
}

/// Grouped FP32-KV causal attention over one KV head's head-major ring buffer
/// `[slots, head_dim]` with explicit `scale`, covering the last `min(pos + 1, window)` entries.
/// Reuses 4 K/V rows across every query head in `qs` and shares the exact 4-way FMA dot,
/// softmax, and AXPY order of [`crate::vlm::math::attend_fast`] (bit-exact).
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_f32_ring_scaled(
    qs: &[f32],
    k: &[f32],
    v: &[f32],
    slots: usize,
    pos: usize,
    window: usize,
    head_dim: usize,
    scale: f32,
    probs: &mut [f32],
    out: &mut [f32],
) {
    let count = (pos + 1).min(window);
    if count == 0 || slots == 0 || head_dim == 0 {
        out.fill(0.0);
        return;
    }
    let group = qs.len() / head_dim;
    let start = pos + 1 - count;
    let ring_start = start % slots;
    let first = count.min(slots - ring_start);
    let second = count - first;

    let mut score_span = |base_slot: usize, dst_off: usize, len: usize| {
        let mut j = 0;
        while j + 4 <= len {
            let s0 = base_slot + j;
            let ks = [
                &k[s0 * head_dim..(s0 + 1) * head_dim],
                &k[(s0 + 1) * head_dim..(s0 + 2) * head_dim],
                &k[(s0 + 2) * head_dim..(s0 + 3) * head_dim],
                &k[(s0 + 3) * head_dim..(s0 + 4) * head_dim],
            ];
            for qh in 0..group {
                let q = &qs[qh * head_dim..(qh + 1) * head_dim];
                let d = crate::host_simd::dot4_f32_fast(q, ks);
                let p = &mut probs[qh * count + dst_off + j..qh * count + dst_off + j + 4];
                p[0] = d[0] * scale;
                p[1] = d[1] * scale;
                p[2] = d[2] * scale;
                p[3] = d[3] * scale;
            }
            j += 4;
        }
        while j < len {
            let s0 = base_slot + j;
            let kr = &k[s0 * head_dim..(s0 + 1) * head_dim];
            for qh in 0..group {
                let q = &qs[qh * head_dim..(qh + 1) * head_dim];
                probs[qh * count + dst_off + j] = crate::host_simd::dot_f32_fast(q, kr) * scale;
            }
            j += 1;
        }
    };
    score_span(ring_start, 0, first);
    if second > 0 {
        score_span(0, first, second);
    }
    for qh in 0..group {
        crate::host_simd::softmax_fast_in_place(&mut probs[qh * count..(qh + 1) * count]);
    }
    out.fill(0.0);
    let mut accum_span = |base_slot: usize, src_off: usize, len: usize| {
        let mut j = 0;
        while j + 4 <= len {
            let s0 = base_slot + j;
            let vs = [
                &v[s0 * head_dim..(s0 + 1) * head_dim],
                &v[(s0 + 1) * head_dim..(s0 + 2) * head_dim],
                &v[(s0 + 2) * head_dim..(s0 + 3) * head_dim],
                &v[(s0 + 3) * head_dim..(s0 + 4) * head_dim],
            ];
            for qh in 0..group {
                let base = qh * count + src_off + j;
                let w = [probs[base], probs[base + 1], probs[base + 2], probs[base + 3]];
                crate::host_simd::axpy4_f32(w, vs, &mut out[qh * head_dim..(qh + 1) * head_dim]);
            }
            j += 4;
        }
        while j < len {
            let s0 = base_slot + j;
            let vr = &v[s0 * head_dim..(s0 + 1) * head_dim];
            for qh in 0..group {
                let w = probs[qh * count + src_off + j];
                axpy(w, vr, &mut out[qh * head_dim..(qh + 1) * head_dim]);
            }
            j += 1;
        }
    };
    accum_span(ring_start, 0, first);
    if second > 0 {
        accum_span(0, first, second);
    }
}

/// Unpack one INT8 head row into FP32 (vectorizes to `vpmovsxbd` + `vcvtdq2ps` on AVX2 / `sxtl` + `scvtf` on NEON).
#[inline(always)]
fn unpack_i8_slice(src: &[i8], dst: &mut [f32]) {
    let n = src.len();
    let (sc, st) = src.as_chunks::<LANES>();
    let (dc, dt) = dst[..n].as_chunks_mut::<LANES>();
    for (s, d) in sc.iter().zip(dc) {
        for l in 0..LANES {
            d[l] = f32::from(s[l]);
        }
    }
    for (&s, d) in st.iter().zip(dt) {
        *d = f32::from(s);
    }
}

#[inline]
fn softmax_ring_in_place(p: &mut [f32], fast: bool) {
    if fast {
        crate::host_simd::softmax_fast_in_place(p);
        return;
    }
    let high = p.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for x in p.iter_mut() {
        let e = (*x - high).exp();
        *x = e;
        sum += e;
    }
    let inv = 1.0 / sum;
    for x in p.iter_mut() {
        *x *= inv;
    }
}

/// Grouped per-row symmetric INT8-KV causal attention over one KV head's ring buffer
/// `[slots, head_dim]` with explicit `scale`, covering the last `min(pos + 1, window)` entries.
/// Keeps queries in FP32 and unpacks 4 INT8 K/V rows once into L1 buffers reused across every
/// query head in the GQA group via 4-way SIMD `dot4_f32` / `axpy4_f32`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_q8_ring_scaled(
    qs: &[f32],
    k: &[i8],
    ks: &[f32],
    v: &[i8],
    vs: &[f32],
    slots: usize,
    pos: usize,
    window: usize,
    head_dim: usize,
    scale: f32,
    fast: bool,
    probs: &mut [f32],
    out: &mut [f32],
) {
    let count = (pos + 1).min(window);
    if count == 0 || slots == 0 || head_dim == 0 {
        out.fill(0.0);
        return;
    }
    let group = qs.len() / head_dim;
    let start = pos + 1 - count;
    let ring_start = start % slots;
    let first = count.min(slots - ring_start);
    let second = count - first;

    let mut b0_stack = [0.0f32; 512];
    let mut b1_stack = [0.0f32; 512];
    let mut b2_stack = [0.0f32; 512];
    let mut b3_stack = [0.0f32; 512];
    let mut b_heap = Vec::new();
    let (b0, b1, b2, b3): (&mut [f32], &mut [f32], &mut [f32], &mut [f32]) = if head_dim <= 512 {
        (&mut b0_stack[..head_dim], &mut b1_stack[..head_dim], &mut b2_stack[..head_dim], &mut b3_stack[..head_dim])
    } else {
        b_heap.resize(4 * head_dim, 0.0);
        let (r0, rest) = b_heap.split_at_mut(head_dim);
        let (r1, rest) = rest.split_at_mut(head_dim);
        let (r2, r3) = rest.split_at_mut(head_dim);
        (r0, r1, r2, r3)
    };

    let mut score_span = |base_slot: usize, dst_off: usize, len: usize| {
        let mut j = 0;
        while j + 4 <= len {
            let s0 = base_slot + j;
            unpack_i8_slice(&k[s0 * head_dim..(s0 + 1) * head_dim], b0);
            unpack_i8_slice(&k[(s0 + 1) * head_dim..(s0 + 2) * head_dim], b1);
            unpack_i8_slice(&k[(s0 + 2) * head_dim..(s0 + 3) * head_dim], b2);
            unpack_i8_slice(&k[(s0 + 3) * head_dim..(s0 + 4) * head_dim], b3);
            let ksc = [ks[s0] * scale, ks[s0 + 1] * scale, ks[s0 + 2] * scale, ks[s0 + 3] * scale];
            for qh in 0..group {
                let q = &qs[qh * head_dim..(qh + 1) * head_dim];
                let d = crate::host_simd::dot4_f32_fast(q, [b0, b1, b2, b3]);
                let p = &mut probs[qh * count + dst_off + j..qh * count + dst_off + j + 4];
                p[0] = d[0] * ksc[0];
                p[1] = d[1] * ksc[1];
                p[2] = d[2] * ksc[2];
                p[3] = d[3] * ksc[3];
            }
            j += 4;
        }
        while j < len {
            let s0 = base_slot + j;
            unpack_i8_slice(&k[s0 * head_dim..(s0 + 1) * head_dim], b0);
            let ksc = ks[s0] * scale;
            for qh in 0..group {
                let q = &qs[qh * head_dim..(qh + 1) * head_dim];
                probs[qh * count + dst_off + j] = crate::host_simd::dot_f32_fast(q, b0) * ksc;
            }
            j += 1;
        }
    };
    score_span(ring_start, 0, first);
    if second > 0 {
        score_span(0, first, second);
    }
    for qh in 0..group {
        let p = &mut probs[qh * count..(qh + 1) * count];
        softmax_ring_in_place(p, fast);
        for (pv, &sv) in p[..first].iter_mut().zip(&vs[ring_start..ring_start + first]) {
            *pv *= sv;
        }
        if second > 0 {
            for (pv, &sv) in p[first..].iter_mut().zip(&vs[..second]) {
                *pv *= sv;
            }
        }
    }
    out.fill(0.0);
    let mut accum_span = |base_slot: usize, src_off: usize, len: usize| {
        let mut j = 0;
        while j + 4 <= len {
            let s0 = base_slot + j;
            unpack_i8_slice(&v[s0 * head_dim..(s0 + 1) * head_dim], b0);
            unpack_i8_slice(&v[(s0 + 1) * head_dim..(s0 + 2) * head_dim], b1);
            unpack_i8_slice(&v[(s0 + 2) * head_dim..(s0 + 3) * head_dim], b2);
            unpack_i8_slice(&v[(s0 + 3) * head_dim..(s0 + 4) * head_dim], b3);
            for qh in 0..group {
                let base = qh * count + src_off + j;
                let w = [probs[base], probs[base + 1], probs[base + 2], probs[base + 3]];
                crate::host_simd::axpy4_f32(w, [b0, b1, b2, b3], &mut out[qh * head_dim..(qh + 1) * head_dim]);
            }
            j += 4;
        }
        while j < len {
            let s0 = base_slot + j;
            unpack_i8_slice(&v[s0 * head_dim..(s0 + 1) * head_dim], b0);
            for qh in 0..group {
                let w = probs[qh * count + src_off + j];
                axpy(w, b0, &mut out[qh * head_dim..(qh + 1) * head_dim]);
            }
            j += 1;
        }
    };
    accum_span(ring_start, 0, first);
    if second > 0 {
        accum_span(0, first, second);
    }
}

/// Grouped BF16-KV causal attention over one KV head's ring buffer `[slots, head_dim]`
/// with explicit `scale`, covering the last `min(pos + 1, window)` entries.
/// Unpacks 4 BF16 K/V rows once into L1 buffers reused across every query head in the group.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_bf16_ring_scaled(
    qs: &[f32],
    k: &[u16],
    v: &[u16],
    slots: usize,
    pos: usize,
    window: usize,
    head_dim: usize,
    scale: f32,
    fast: bool,
    probs: &mut [f32],
    out: &mut [f32],
) {
    let count = (pos + 1).min(window);
    if count == 0 || slots == 0 || head_dim == 0 {
        out.fill(0.0);
        return;
    }
    let group = qs.len() / head_dim;
    let start = pos + 1 - count;
    let ring_start = start % slots;
    let first = count.min(slots - ring_start);
    let second = count - first;

    let mut b0_stack = [0.0f32; 512];
    let mut b1_stack = [0.0f32; 512];
    let mut b2_stack = [0.0f32; 512];
    let mut b3_stack = [0.0f32; 512];
    let mut b_heap = Vec::new();
    let (b0, b1, b2, b3): (&mut [f32], &mut [f32], &mut [f32], &mut [f32]) = if head_dim <= 512 {
        (&mut b0_stack[..head_dim], &mut b1_stack[..head_dim], &mut b2_stack[..head_dim], &mut b3_stack[..head_dim])
    } else {
        b_heap.resize(4 * head_dim, 0.0);
        let (r0, rest) = b_heap.split_at_mut(head_dim);
        let (r1, rest) = rest.split_at_mut(head_dim);
        let (r2, r3) = rest.split_at_mut(head_dim);
        (r0, r1, r2, r3)
    };

    let mut score_span = |base_slot: usize, dst_off: usize, len: usize| {
        let mut j = 0;
        while j + 4 <= len {
            let s0 = base_slot + j;
            unpack_bf16_slice(&k[s0 * head_dim..(s0 + 1) * head_dim], b0);
            unpack_bf16_slice(&k[(s0 + 1) * head_dim..(s0 + 2) * head_dim], b1);
            unpack_bf16_slice(&k[(s0 + 2) * head_dim..(s0 + 3) * head_dim], b2);
            unpack_bf16_slice(&k[(s0 + 3) * head_dim..(s0 + 4) * head_dim], b3);
            for qh in 0..group {
                let q = &qs[qh * head_dim..(qh + 1) * head_dim];
                let d = crate::host_simd::dot4_f32_fast(q, [b0, b1, b2, b3]);
                let p = &mut probs[qh * count + dst_off + j..qh * count + dst_off + j + 4];
                p[0] = d[0] * scale;
                p[1] = d[1] * scale;
                p[2] = d[2] * scale;
                p[3] = d[3] * scale;
            }
            j += 4;
        }
        while j < len {
            let s0 = base_slot + j;
            unpack_bf16_slice(&k[s0 * head_dim..(s0 + 1) * head_dim], b0);
            for qh in 0..group {
                let q = &qs[qh * head_dim..(qh + 1) * head_dim];
                probs[qh * count + dst_off + j] = crate::host_simd::dot_f32_fast(q, b0) * scale;
            }
            j += 1;
        }
    };
    score_span(ring_start, 0, first);
    if second > 0 {
        score_span(0, first, second);
    }
    for qh in 0..group {
        softmax_ring_in_place(&mut probs[qh * count..(qh + 1) * count], fast);
    }
    out.fill(0.0);
    let mut accum_span = |base_slot: usize, src_off: usize, len: usize| {
        let mut j = 0;
        while j + 4 <= len {
            let s0 = base_slot + j;
            unpack_bf16_slice(&v[s0 * head_dim..(s0 + 1) * head_dim], b0);
            unpack_bf16_slice(&v[(s0 + 1) * head_dim..(s0 + 2) * head_dim], b1);
            unpack_bf16_slice(&v[(s0 + 2) * head_dim..(s0 + 3) * head_dim], b2);
            unpack_bf16_slice(&v[(s0 + 3) * head_dim..(s0 + 4) * head_dim], b3);
            for qh in 0..group {
                let base = qh * count + src_off + j;
                let w = [probs[base], probs[base + 1], probs[base + 2], probs[base + 3]];
                crate::host_simd::axpy4_f32(w, [b0, b1, b2, b3], &mut out[qh * head_dim..(qh + 1) * head_dim]);
            }
            j += 4;
        }
        while j < len {
            let s0 = base_slot + j;
            unpack_bf16_slice(&v[s0 * head_dim..(s0 + 1) * head_dim], b0);
            for qh in 0..group {
                let w = probs[qh * count + src_off + j];
                axpy(w, b0, &mut out[qh * head_dim..(qh + 1) * head_dim]);
            }
            j += 1;
        }
    };
    accum_span(ring_start, 0, first);
    if second > 0 {
        accum_span(0, first, second);
    }
}

/// Single-threaded BF16-KV attention over `[kv_heads, context, head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn attend_bf16(
    queries: &[f32],
    keys: &[u16],
    values: &[u16],
    probs: &mut [f32],
    out: &mut [f32],
    kv_heads: usize,
    head_dim: usize,
) {
    let positions = probs.len();
    let heads = queries.len() / head_dim;
    let group = heads / kv_heads;
    let block = keys.len() / kv_heads;
    let need = group * positions;
    let mut stack = [0.0f32; 4096];
    let mut heap = Vec::new();
    let gprobs: &mut [f32] = if need <= stack.len() {
        &mut stack[..need]
    } else {
        heap.resize(need, 0.0);
        &mut heap[..need]
    };
    for g in 0..kv_heads {
        let k = &keys[g * block..g * block + positions * head_dim];
        let v = &values[g * block..g * block + positions * head_dim];
        let qs = &queries[g * group * head_dim..(g + 1) * group * head_dim];
        let os = &mut out[g * group * head_dim..(g + 1) * group * head_dim];
        attend_group_bf16(qs, k, v, positions, head_dim, gprobs, os);
    }
}

/// Parallel BF16-KV attention over `[kv_heads, context, head_dim]`.
#[allow(clippy::too_many_arguments)]
pub fn attend_bf16_on(
    pool: &rayon::ThreadPool,
    queries: &[f32],
    keys: &[u16],
    values: &[u16],
    positions: usize,
    probs: &mut [f32],
    out: &mut [f32],
    kv_heads: usize,
    head_dim: usize,
) {
    use rayon::prelude::*;
    let heads = queries.len() / head_dim;
    let group = heads / kv_heads;
    let block = keys.len() / kv_heads;
    if kv_heads >= 2 {
        pool.install(|| {
            out[..heads * head_dim]
                .par_chunks_mut(group * head_dim)
                .zip(probs[..heads * positions].par_chunks_mut(group * positions))
                .enumerate()
                .for_each(|(g, (os, gp))| {
                    let k = &keys[g * block..g * block + positions * head_dim];
                    let v = &values[g * block..g * block + positions * head_dim];
                    let qs = &queries[g * group * head_dim..(g + 1) * group * head_dim];
                    attend_group_bf16(qs, k, v, positions, head_dim, gp, os);
                });
        });
    } else {
        attend_bf16(queries, keys, values, &mut probs[..positions], out, kv_heads, head_dim);
    }
}

/// The live key and value rows that query head `head` reads.
fn head_kv<'a>(
    keys: &'a [f32],
    values: &'a [f32],
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    positions: usize,
    head: usize,
) -> (&'a [f32], &'a [f32]) {
    let block = keys.len() / kv_heads;
    let g = head / (heads / kv_heads) * block;
    (&keys[g..g + positions * head_dim], &values[g..g + positions * head_dim])
}

fn attend_head(query: &[f32], k: &[f32], v: &[f32], probs: &mut [f32], result: &mut [f32], fast: bool) {
    let head_dim = query.len();
    if head_dim == 0 || probs.is_empty() {
        result.fill(0.0);
        return;
    }
    let scale = 1.0 / (head_dim as f32).sqrt();
    if fast {
        let (blocks, tail) = probs.as_chunks_mut::<4>();
        let mut rows = k.chunks_exact(head_dim);
        for p in blocks {
            let r: [&[f32]; 4] = std::array::from_fn(|_| rows.next().unwrap_or(&[]));
            for (p, s) in p.iter_mut().zip(crate::host_simd::dot4_f32_fast(query, r)) {
                *p = s * scale;
            }
        }
        for (p, row) in tail.iter_mut().zip(rows) {
            *p = crate::host_simd::dot_f32_fast(query, row) * scale;
        }
        crate::host_simd::softmax_fast_in_place(probs);
        result.fill(0.0);
        let (p_blocks, p_tail) = probs.as_chunks::<4>();
        let mut v_rows = v.chunks_exact(head_dim);
        for &p in p_blocks {
            let vr: [&[f32]; 4] = std::array::from_fn(|_| v_rows.next().unwrap_or(&[]));
            crate::host_simd::axpy4_f32(p, vr, result);
        }
        for (&p, row) in p_tail.iter().zip(v_rows) {
            axpy(p, row, result);
        }
        return;
    }
    let (blocks, tail) = probs.as_chunks_mut::<4>();
    let mut rows = k.chunks_exact(head_dim);
    for p in blocks {
        let r: [&[f32]; 4] = std::array::from_fn(|_| rows.next().unwrap_or(&[]));
        for (p, s) in p.iter_mut().zip(dot4(query, r)) {
            *p = s * scale;
        }
    }
    for (p, row) in tail.iter_mut().zip(rows) {
        *p = dot(query, row) * scale;
    }
    let high = max(probs);
    let mut total = 0.0f32;
    for p in probs.iter_mut() {
        *p = (*p - high).exp();
        total += *p;
    }
    result.fill(0.0);
    for (&p, row) in probs.iter().zip(v.chunks_exact(head_dim)) {
        axpy(p / total, row, result);
    }
}

/// LFM3 attention for one token over head-major rings of `slots` cached positions per KV
/// head (`start` is the oldest live position): [`dot_f64`] scores, an f64 softmax total,
/// f64 value sums and a sigmoid output gate per head.
#[allow(clippy::too_many_arguments)]
pub fn attend_lfm3(
    queries: &[f32],
    keys: &[f32],
    values: &[f32],
    gates: &[f32],
    probs: &mut [f32],
    out: &mut [f32],
    kv_heads: usize,
    slots: usize,
    start: usize,
) {
    const HEAD_DIM: usize = 128;
    let heads = queries.len() / HEAD_DIM;
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    for h in 0..heads {
        let base = h / (heads / kv_heads) * slots * HEAD_DIM;
        let q = &queries[h * HEAD_DIM..(h + 1) * HEAD_DIM];
        for (j, p) in probs.iter_mut().enumerate() {
            let kv = base + (start + j) % slots * HEAD_DIM;
            *p = dot_f64(q, &keys[kv..kv + HEAD_DIM]) * scale;
        }
        let peak = max(probs);
        let mut total = 0.0f64;
        for p in probs.iter_mut() {
            *p = (*p - peak).exp();
            total += f64::from(*p);
        }
        let mut sum = [0.0f64; HEAD_DIM];
        for (j, &p) in probs.iter().enumerate() {
            let kv = base + (start + j) % slots * HEAD_DIM;
            let p = f64::from(p / total as f32);
            for (s, &v) in sum.iter_mut().zip(&values[kv..kv + HEAD_DIM]) {
                *s += p * f64::from(v);
            }
        }
        let gate = 1.0 / (1.0 + (-gates[h]).exp());
        for (o, &s) in out[h * HEAD_DIM..(h + 1) * HEAD_DIM].iter_mut().zip(&sum) {
            *o = s as f32 * gate;
        }
    }
}

/// Maximum element (the first one on ties).
#[inline]
pub fn max(x: &[f32]) -> f32 {
    x[argmax(x)]
}

/// Cephes-style `exp` of the LFM3 host kernels (about 2 ulp): the argument is clamped to
/// [-87.3, 88.3], split as `n ln 2 + r` with `n` rounded to even, and the degree-6
/// polynomial runs as fused multiply-adds. Each step is one lane of the 8-wide AVX2 code of
/// the shipped LFM3 runtime, so results match it bit for bit.
#[inline]
pub fn exp_cephes(x: f32) -> f32 {
    let x = if x > -87.3 { x } else { -87.3 };
    let x = if x < 88.3 { x } else { 88.3 };
    exp_cephes_normal(x)
}

#[inline]
#[allow(clippy::excessive_precision)] // the literals are the reference's float constants
pub(crate) fn exp_cephes_normal(x: f32) -> f32 {
    let n = (x * std::f32::consts::LOG2_E).round_ties_even();
    let r = (-n).mul_add(0.693_359_375, x);
    let r = (-n).mul_add(-2.121_944_40e-4, r);
    let mut y = 1.987_569_150_0e-4_f32;
    y = y.mul_add(r, 1.398_199_950_7e-3);
    y = y.mul_add(r, 8.333_451_907_3e-3);
    y = y.mul_add(r, 4.166_579_589_4e-2);
    y = y.mul_add(r, 1.666_666_545_9e-1);
    y = y.mul_add(r, 5.000_000_120_1e-1);
    // 2^n for the integral n in [-126, 127]: adding 1.5 * 2^23 leaves n exactly in the low
    // mantissa bits, which avoids a saturating float-to-int conversion (that one does not
    // vectorise). Same bits as `(n as i32 + 127) << 23`.
    let bits = (n + 12_582_912.0).to_bits().wrapping_sub(0x4B40_0000 - 127) << 23;
    y.mul_add(r * r, r + 1.0) * f32::from_bits(bits)
}

/// Horizontal sum of 8 lanes in the AVX2 order: `((0+4)+(2+6)) + ((1+5)+(3+7))`.
#[inline]
pub fn hsum8(v: [f32; 8]) -> f32 {
    let lo = [v[0] + v[4], v[1] + v[5], v[2] + v[6], v[3] + v[7]];
    (lo[0] + lo[2]) + (lo[1] + lo[3])
}

/// `1 / (1 + exp(-x))` with the C library `exp`.
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// LFM3 SwiGLU, `out = (g / (1 + exp(-g))) * u`: blocks of 8 use [`exp_cephes`] of `0 - g`,
/// the tail the C library `exp`.
pub fn swiglu_lfm3(gate: &[f32], up: &[f32], out: &mut [f32]) {
    let blocks = gate.len() / 8 * 8;
    for ((o, &g), &u) in out[..blocks].iter_mut().zip(&gate[..blocks]).zip(&up[..blocks]) {
        *o = (g / (1.0 + exp_cephes(0.0 - g))) * u;
    }
    for ((o, &g), &u) in out[blocks..gate.len()].iter_mut().zip(&gate[blocks..]).zip(&up[blocks..]) {
        *o = (g / (1.0 + (-g).exp())) * u;
    }
}

/// Query heads that share one KV head, at most.
pub const MAX_GROUP: usize = 8;

/// LFM3 attention in f32 for one token over head-major rings of `slots` cached positions
/// per KV head (`start` is the oldest live one). The query heads of each KV head run
/// together: scores accumulate in 8 fused lanes over `head_dim` and reduce with [`hsum8`];
/// the softmax exponentiates blocks of 8 positions with [`exp_cephes`] into per-lane sums
/// (the tail uses the C library `exp`), values accumulate as fused multiply-adds by
/// position, and the sigmoid gate scales each head. `probs` holds one row per head of a
/// group; its length fixes the live count.
#[allow(clippy::too_many_arguments)]
pub fn attend_lfm3_f32(
    queries: &[f32],
    keys: &[f32],
    values: &[f32],
    gates: &[f32],
    probs: &mut [f32],
    out: &mut [f32],
    kv_heads: usize,
    slots: usize,
    start: usize,
) {
    let group = lfm3_group(queries, kv_heads);
    let count = probs.len() / group;
    for (g, o) in out[..queries.len()].chunks_exact_mut(group * LFM3_HD).enumerate() {
        attend_lfm3_group(queries, keys, values, gates, probs, o, g, slots, start, count);
    }
}

/// [`attend_lfm3_f32`] with the KV heads spread over `pool`; `probs` holds `count` scores
/// per query head. Each KV head computes exactly as in [`attend_lfm3_f32`].
#[allow(clippy::too_many_arguments)]
pub fn attend_lfm3_f32_on(
    pool: &rayon::ThreadPool,
    queries: &[f32],
    keys: &[f32],
    values: &[f32],
    gates: &[f32],
    count: usize,
    probs: &mut [f32],
    out: &mut [f32],
    kv_heads: usize,
    slots: usize,
    start: usize,
) {
    use rayon::prelude::*;
    let group = lfm3_group(queries, kv_heads);
    pool.install(|| {
        out[..queries.len()]
            .par_chunks_mut(group * LFM3_HD)
            .zip(probs[..kv_heads * group * count].par_chunks_mut(group * count))
            .enumerate()
            .for_each(|(g, (o, p))| attend_lfm3_group(queries, keys, values, gates, p, o, g, slots, start, count));
    });
}

const LFM3_HD: usize = 128;

fn lfm3_group(queries: &[f32], kv_heads: usize) -> usize {
    let heads = queries.len() / LFM3_HD;
    let group = heads / kv_heads;
    assert!((1..=MAX_GROUP).contains(&group) && group * kv_heads == heads, "unsupported LFM3 head grouping");
    group
}

/// Query heads per KV head in LFM3-1.7B.
const LFM3_GROUP: usize = 4;

/// Rows `start..start + count` of a local `[slots * 128]` ring slice: at most two contiguous
/// runs, so the loops below need neither `%` nor per-row bounds checks.
fn ring_rows_local(m: &[f32], slots: usize, start: usize, count: usize) -> (&[[f32; LFM3_HD]], &[[f32; LFM3_HD]]) {
    let rows = m[..slots * LFM3_HD].as_chunks::<LFM3_HD>().0;
    let first = count.min(slots - start);
    (&rows[start..start + first], &rows[..count - first])
}

/// Single KV-head group attention for LFM3 using local `[slots * 128]` K/V ring slices.
#[allow(clippy::too_many_arguments)]
pub(crate) fn attend_lfm3_group_local(
    qs: &[f32],
    keys: &[f32],
    values: &[f32],
    gates: &[f32],
    probs: &mut [f32],
    out: &mut [f32],
    slots: usize,
    start: usize,
    count: usize,
) {
    if out.len() == LFM3_GROUP * LFM3_HD {
        attend_group_local::<LFM3_GROUP>(qs, keys, values, gates, probs, out, slots, start, count);
    } else {
        attend_group_any_local(qs, keys, values, gates, probs, out, slots, start, count);
    }
}

/// One KV group of `G` query heads. Per score: 8 fused lanes over the head dimension in index
/// order and the [`hsum8`] tree; softmax over blocks of 8 with [`exp_cephes`] and a C-library
/// tail; values summed over positions in order with fused multiply-adds. The fixed sizes let
/// the compiler keep the accumulators in vector registers.
#[allow(clippy::too_many_arguments)]
fn attend_group_local<const G: usize>(
    qs: &[f32],
    keys: &[f32],
    values: &[f32],
    gates: &[f32],
    probs: &mut [f32],
    out: &mut [f32],
    slots: usize,
    start: usize,
    count: usize,
) {
    const HD: usize = LFM3_HD;
    let scale = 1.0 / (HD as f32).sqrt();
    let q: [&[[f32; 8]]; G] = std::array::from_fn(|h| qs[h * HD..(h + 1) * HD].as_chunks::<8>().0);
    let (k1, k2) = ring_rows_local(keys, slots, start, count);
    let (v1, v2) = ring_rows_local(values, slots, start, count);
    let probs = &mut probs[..G * count];
    for (j, k) in k1.iter().chain(k2).enumerate() {
        let k = k.as_chunks::<8>().0;
        let mut acc = [[0.0f32; 8]; G];
        for (c, kc) in k.iter().enumerate() {
            for (a, qh) in acc.iter_mut().zip(&q) {
                *a = std::array::from_fn(|l| qh[c][l].mul_add(kc[l], a[l]));
            }
        }
        for (h, a) in acc.into_iter().enumerate() {
            probs[h * count + j] = hsum8(a) * scale;
        }
    }
    for p in probs.chunks_exact_mut(count) {
        softmax_cephes(p);
    }
    let mut acc = [[0.0f32; HD]; G];
    for (j, v) in v1.iter().chain(v2).enumerate() {
        for (h, a) in acc.iter_mut().enumerate() {
            let p = probs[h * count + j];
            for (s, &x) in a.iter_mut().zip(v) {
                *s = p.mul_add(x, *s);
            }
        }
    }
    for (h, (a, o)) in acc.iter().zip(out.as_chunks_mut::<HD>().0).enumerate() {
        let gate = sigmoid(gates[h]);
        for (o, &s) in o.iter_mut().zip(a) {
            *o = s * gate;
        }
    }
}

/// Softmax of one score row in place: peak, `exp_cephes` on blocks of 8 with 8 lane sums and
/// the [`hsum8`] tree, C-library `exp` on the tail, then each weight times `1 / total`.
fn softmax_cephes(p: &mut [f32]) {
    let mut peak = f32::NEG_INFINITY;
    for &x in p.iter() {
        if peak < x {
            peak = x;
        }
    }
    let (blocks, tail) = p.as_chunks_mut::<8>();
    let mut sums = [0.0f32; 8];
    for b in blocks {
        for l in 0..8 {
            b[l] = exp_cephes(b[l] - peak);
            sums[l] += b[l];
        }
    }
    let mut total = hsum8(sums);
    for x in tail {
        *x = (*x - peak).exp();
        total += *x;
    }
    let inv = 1.0 / total;
    for x in p.iter_mut() {
        *x *= inv;
    }
}

/// [`attend_group_local`] for any number of query heads per KV head.
#[allow(clippy::too_many_arguments)]
fn attend_group_any_local(
    qs: &[f32],
    keys: &[f32],
    values: &[f32],
    gates: &[f32],
    probs: &mut [f32],
    out: &mut [f32],
    slots: usize,
    start: usize,
    count: usize,
) {
    const HD: usize = LFM3_HD;
    let group = out.len() / HD;
    let scale = 1.0 / (HD as f32).sqrt();
    let (k1, k2) = ring_rows_local(keys, slots, start, count);
    let (v1, v2) = ring_rows_local(values, slots, start, count);
    let probs = &mut probs[..group * count];
    for (j, k) in k1.iter().chain(k2).enumerate() {
        for (h, q) in qs.as_chunks::<HD>().0.iter().enumerate() {
            let mut acc = [0.0f32; 8];
            for (qc, kc) in q.as_chunks::<8>().0.iter().zip(k.as_chunks::<8>().0) {
                acc = std::array::from_fn(|l| qc[l].mul_add(kc[l], acc[l]));
            }
            probs[h * count + j] = hsum8(acc) * scale;
        }
    }
    for p in probs.chunks_exact_mut(count) {
        softmax_cephes(p);
    }
    for (h, o) in out.as_chunks_mut::<HD>().0.iter_mut().enumerate() {
        let mut acc = [0.0f32; HD];
        for (j, v) in v1.iter().chain(v2).enumerate() {
            let p = probs[h * count + j];
            for (s, &x) in acc.iter_mut().zip(v) {
                *s = p.mul_add(x, *s);
            }
        }
        let gate = sigmoid(gates[h]);
        for (o, &s) in o.iter_mut().zip(&acc) {
            *o = s * gate;
        }
    }
}

/// The query heads of KV head `g`: scores, softmax and gated values into `out`.
#[allow(clippy::too_many_arguments)]
fn attend_lfm3_group(
    queries: &[f32],
    keys: &[f32],
    values: &[f32],
    gates: &[f32],
    probs: &mut [f32],
    out: &mut [f32],
    g: usize,
    slots: usize,
    start: usize,
    count: usize,
) {
    const HD: usize = LFM3_HD;
    let group = out.len() / HD;
    let base = g * slots * HD;
    attend_lfm3_group_local(
        &queries[g * group * HD..(g + 1) * group * HD],
        &keys[base..base + slots * HD],
        &values[base..base + slots * HD],
        &gates[g * group..(g + 1) * group],
        probs,
        out,
        slots,
        start,
        count,
    );
}

/// LFM3 dot product: 16 f64 lanes of exact products, tail into lane 0, lanes summed in
/// order from zero, rounded to f32.
#[inline]
pub fn dot_f64(a: &[f32], b: &[f32]) -> f32 {
    let (xs, x_tail) = a.as_chunks::<LANES>();
    let (ys, y_tail) = b[..a.len()].as_chunks::<LANES>();
    let mut lanes = [0.0f64; LANES];
    for (x, y) in xs.iter().zip(ys) {
        for l in 0..LANES {
            lanes[l] += f64::from(x[l]) * f64::from(y[l]);
        }
    }
    for (x, y) in x_tail.iter().zip(y_tail) {
        lanes[0] += f64::from(*x) * f64::from(*y);
    }
    let mut sum = 0.0f64;
    for l in black_box(lanes) {
        sum += l;
    }
    sum as f32
}

/// [`dot_f64`] against a bfloat16 row.
#[inline]
pub fn dot_bf16(a: &[f32], b: &[u16]) -> f32 {
    let (xs, x_tail) = a.as_chunks::<LANES>();
    let (ys, y_tail) = b[..a.len()].as_chunks::<LANES>();
    let mut lanes = [0.0f64; LANES];
    for (x, y) in xs.iter().zip(ys) {
        for l in 0..LANES {
            lanes[l] += f64::from(x[l]) * f64::from(bf16(y[l]));
        }
    }
    for (x, y) in x_tail.iter().zip(y_tail) {
        lanes[0] += f64::from(*x) * f64::from(bf16(*y));
    }
    let mut sum = 0.0f64;
    for l in black_box(lanes) {
        sum += l;
    }
    sum as f32
}

/// LFM3 RMSNorm (`dot_f64`, no fused operations).
#[inline]
pub fn rms_f64(input: &[f32], weight: &[f32], out: &mut [f32], epsilon: f32) {
    let gain = 1.0 / (dot_f64(input, input) / input.len() as f32 + epsilon).sqrt();
    for ((o, &x), &w) in out.iter_mut().zip(input).zip(weight) {
        *o = (x * gain) * w;
    }
}

#[inline]
pub fn rms_f64_in_place(x: &mut [f32], weight: &[f32], epsilon: f32) {
    let gain = 1.0 / (dot_f64(x, x) / x.len() as f32 + epsilon).sqrt();
    for (v, &w) in x.iter_mut().zip(weight) {
        *v = (*v * gain) * w;
    }
}

/// bfloat16 to f32.
#[inline]
pub fn bf16(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// IEEE half to f32 (subnormals scaled exactly, infinities and NaNs kept).
#[inline]
pub fn f16(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from(bits >> 10) & 31;
    let fraction = u32::from(bits & 1023);
    if exponent == 0 {
        let positive = fraction as f32 * f32::from_bits(0x3380_0000); // 2^-24
        return if sign != 0 { -positive } else { positive };
    }
    let shifted = if exponent == 31 { 255 } else { exponent + 112 };
    f32::from_bits(sign | (shifted << 23) | (fraction << 13))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sequential(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).fold(0.0, |s, (x, y)| s + x * y)
    }

    #[test]
    fn lane_order_is_explicit() {
        // With 16 equal lanes the result is the in-order lane sum, not a tree.
        let a: Vec<f32> = (0..32).map(|i| 1.0 + i as f32 * 1e-3).collect();
        let lanes: Vec<f32> = (0..16).map(|l| a[l] * a[l] + a[l + 16] * a[l + 16]).collect();
        let want = lanes.iter().fold(0.0f32, |s, &x| s + x);
        assert_eq!(dot(&a, &a).to_bits(), want.to_bits());
        // Short vectors are a sequential fused chain in lane 0.
        let short = [1.5f32, -2.25, 3.0];
        let chain = short.iter().fold(0.0f32, |s, &x| x.mul_add(x, s));
        assert_eq!(dot(&short, &short).to_bits(), chain.to_bits());
        assert!((dot(&a, &a) - sequential(&a, &a)).abs() < 1e-3);
    }

    #[test]
    fn halves_convert_exactly() {
        assert_eq!(f16(0x3c00), 1.0);
        assert_eq!(f16(0xc000), -2.0);
        assert_eq!(f16(0x0001), 2f32.powi(-24));
        assert_eq!(f16(0x83ff), -(1023.0 * 2f32.powi(-24)));
        assert!(f16(0x7c00).is_infinite() && f16(0x7e00).is_nan());
        assert_eq!(bf16(0x3f80), 1.0);
    }

    #[test]
    fn normalize_scales_to_unit_peak() {
        let mut out = [0.0; 3];
        let g = normalize(&[1.0, -4.0, 2.0], &[1.0, 0.5, 1.0], &mut out);
        assert_eq!(g, 2.0);
        assert_eq!(out, [0.5, -1.0, 1.0]);
        let g = normalize(&[0.0; 2], &[1.0; 2], &mut out[..2]);
        assert_eq!(g, 1.0e-8);
    }

    #[test]
    fn threaded_attention_equals_the_serial_one() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(3).build().unwrap();
        let (heads, kv, hd, ctx, n) = (16, 8, 128, 80, 70);
        let (q, k, v) = (data(31, heads * hd), data(32, kv * ctx * hd), data(33, kv * ctx * hd));
        for fast in [false, true] {
            let (mut p1, mut p2) = (vec![0.0; n], vec![0.0; heads * n]);
            let (mut a, mut b) = (vec![0.0; heads * hd], vec![0.0; heads * hd]);
            attend(&q, &k, &v, &mut p1, &mut a, kv, hd, fast);
            attend_on(&pool, &q, &k, &v, n, &mut p2, &mut b, kv, hd, fast);
            assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "fast={fast}");
        }
        let (heads, kv, slots, live, start) = (16, 4, 40, 33, 9);
        let (q, k, v, gates) =
            (data(34, heads * hd), data(35, kv * slots * hd), data(36, kv * slots * hd), data(37, heads));
        let (mut p1, mut p2) = (vec![0.0; live * heads / kv], vec![0.0; live * heads]);
        let (mut a, mut b) = (vec![0.0; heads * hd], vec![0.0; heads * hd]);
        attend_lfm3_f32(&q, &k, &v, &gates, &mut p1, &mut a, kv, slots, start);
        attend_lfm3_f32_on(&pool, &q, &k, &v, &gates, live, &mut p2, &mut b, kv, slots, start);
        assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()));
    }

    #[test]
    fn lane_argmax_equals_the_running_one() {
        let running = |x: &[f32]| {
            let (mut best, mut value) = (0, x[0]);
            for (i, &v) in x.iter().enumerate().skip(1) {
                if value < v {
                    (best, value) = (i, v);
                }
            }
            best
        };
        for n in [1usize, 5, 16, 33, 49_152] {
            let mut x = data(17 + n as u32, n);
            assert_eq!(argmax(&x), running(&x), "{n}");
            if n > 40 {
                (x[3], x[30], x[n - 1]) = (f32::NAN, 7.0, 7.0);
                assert_eq!(argmax(&x), running(&x), "{n} with NaN and ties");
                (x[0], x[9]) = (-0.0, 0.0);
                x.iter_mut().skip(1).for_each(|v| *v = if v.is_nan() { *v } else { v.min(0.0) });
                assert_eq!(argmax(&x), running(&x), "{n} signed zeros");
            }
        }
        assert_eq!(argmax(&[f32::NAN, 1.0, 2.0]), 0);
    }

    #[test]
    fn four_dots_equal_four_single_dots() {
        for n in [3usize, 16, 17, 64, 100, 128] {
            let q = data(3 + n as u32, n);
            let k: Vec<Vec<f32>> = (0..4).map(|d| data(11 * d + n as u32, n)).collect();
            let got = dot4(&q, [&k[0], &k[1], &k[2], &k[3]]);
            for d in 0..4 {
                assert_eq!(got[d].to_bits(), dot(&q, &k[d]).to_bits(), "{n} {d}");
            }
        }
    }

    #[test]
    fn lane_maximum_equals_the_sequential_one() {
        let sequential = |x: &[f32], s: &[f32]| {
            x.iter().zip(s).fold(1.0e-8f32, |g, (&x, &s)| if g < (x * s).abs() { (x * s).abs() } else { g })
        };
        for n in [0usize, 3, 16, 17, 2048, 7681] {
            let (mut x, s) = (data(5 + n as u32, n), data(9 + n as u32, n));
            if n > 20 {
                x[7] = f32::NAN;
                x[n - 2] = -40.0;
            }
            assert_eq!(scaled_absmax(&x, &s).to_bits(), sequential(&x, &s).to_bits(), "{n}");
        }
    }

    fn data(seed: u32, n: usize) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (s >> 8) as f32 / 8_388_608.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn dispatched_attention_equals_the_scalar_composition() {
        let (heads, kv, hd, n, ctx) = (9, 3, 64, 77, 90);
        let (q, k, v) = (data(1, heads * hd), data(2, n * kv * hd), data(3, n * kv * hd));
        // Head-major copies with `ctx` rows per head, `n` of them live.
        let head_major = |x: &[f32]| {
            let mut h = vec![0.0f32; kv * ctx * hd];
            for j in 0..n {
                for g in 0..kv {
                    h[(g * ctx + j) * hd..(g * ctx + j + 1) * hd].copy_from_slice(&x[(j * kv + g) * hd..][..hd]);
                }
            }
            h
        };
        let (kh, vh) = (head_major(&k), head_major(&v));
        let (mut probs, mut out, mut fast) = (vec![0.0; n], vec![0.0; heads * hd], vec![0.0; heads * hd]);
        attend(&q, &kh, &vh, &mut probs, &mut out, kv, hd, false);
        attend(&q, &kh, &vh, &mut probs, &mut fast, kv, hd, true);
        assert!(out.iter().zip(&fast).all(|(a, b)| (a - b).abs() < 1e-5));
        let mut want = vec![0.0f32; heads * hd];
        for h in 0..heads {
            let g = h / (heads / kv) * hd;
            let mut p: Vec<f32> =
                (0..n).map(|j| dot(&q[h * hd..(h + 1) * hd], &k[j * kv * hd + g..][..hd]) * (1.0 / 8.0)).collect();
            let high = max(&p);
            let mut total = 0.0f32;
            for x in &mut p {
                *x = (*x - high).exp();
                total += *x;
            }
            for (j, &x) in p.iter().enumerate() {
                axpy(x / total, &v[j * kv * hd + g..][..hd], &mut want[h * hd..(h + 1) * hd]);
            }
        }
        assert!(out.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()));

        let (heads, kv, hd, slots, live) = (16, 4, 128, 9, 7);
        let (q, k, v, gates) =
            (data(4, heads * hd), data(5, slots * kv * hd), data(6, slots * kv * hd), data(7, heads));
        let ring = |x: &[f32]| {
            let mut h = vec![0.0f32; slots * kv * hd];
            for s in 0..slots {
                for g in 0..kv {
                    h[(g * slots + s) * hd..(g * slots + s + 1) * hd].copy_from_slice(&x[(s * kv + g) * hd..][..hd]);
                }
            }
            h
        };
        let (mut probs, mut out) = (vec![0.0; live], vec![0.0; heads * hd]);
        attend_lfm3(&q, &ring(&k), &ring(&v), &gates, &mut probs, &mut out, kv, slots, 5);
        for h in 0..heads {
            let g = h / (heads / kv) * hd;
            let slot = |j: usize| (5 + j) % slots * kv * hd + g;
            let mut p: Vec<f32> = (0..live)
                .map(|j| dot_f64(&q[h * hd..(h + 1) * hd], &k[slot(j)..][..hd]) * (1.0 / (hd as f32).sqrt()))
                .collect();
            let peak = max(&p);
            let mut total = 0.0f64;
            for x in &mut p {
                *x = (*x - peak).exp();
                total += f64::from(*x);
            }
            let mut sum = [0.0f64; 128];
            for (j, &x) in p.iter().enumerate() {
                for (s, &val) in sum.iter_mut().zip(&v[slot(j)..][..hd]) {
                    *s += f64::from(x / total as f32) * f64::from(val);
                }
            }
            let gate = 1.0 / (1.0 + (-gates[h]).exp());
            for (i, &s) in sum.iter().enumerate() {
                assert_eq!(out[h * hd + i].to_bits(), (s as f32 * gate).to_bits());
            }
        }
    }

    #[test]
    fn argmax_takes_the_first_peak() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, -1.0]), 1);
        assert_eq!(argmax(&[5.0]), 0);
    }

    #[test]
    fn attend_fast_grouped_is_bit_exact_with_attend_head() {
        for (heads, kv_heads, hd, positions) in [(16, 8, 128, 37), (14, 2, 64, 53)] {
            let ctx = positions + 7;
            let val = |i: usize| ((i * 7919 % 1009) as f32 - 504.0) / 313.0;
            let q: Vec<f32> = (0..heads * hd).map(|i| val(i + 1)).collect();
            let k: Vec<f32> = (0..kv_heads * ctx * hd).map(|i| val(i + 101)).collect();
            let v: Vec<f32> = (0..kv_heads * ctx * hd).map(|i| val(i + 211)).collect();
            let mut probs_ref = vec![0.0f32; positions];
            let mut out_ref = vec![0.0f32; heads * hd];
            for (head, res) in out_ref.chunks_exact_mut(hd).enumerate() {
                let (kh, vh) = head_kv(&k, &v, heads, kv_heads, hd, positions, head);
                attend_head(&q[head * hd..(head + 1) * hd], kh, vh, &mut probs_ref, res, true);
            }
            let mut probs_fast = vec![0.0f32; positions];
            let mut out_fast = vec![0.0f32; heads * hd];
            attend(&q, &k, &v, &mut probs_fast, &mut out_fast, kv_heads, hd, true);
            for i in 0..out_ref.len() {
                assert_eq!(out_fast[i].to_bits(), out_ref[i].to_bits(), "mismatch at ({heads},{kv_heads},{hd})[{i}]");
            }
        }
    }

    #[test]
    fn attend_fast_matches_ordered_reference_within_tolerance() {
        for (heads, kv_heads, hd, positions) in [(16, 8, 128, 37), (14, 2, 64, 53)] {
            let ctx = positions + 7;
            let val = |i: usize| ((i * 7919 % 1009) as f32 - 504.0) / 313.0;
            let q: Vec<f32> = (0..heads * hd).map(|i| val(i + 1)).collect();
            let k: Vec<f32> = (0..kv_heads * ctx * hd).map(|i| val(i + 101)).collect();
            let v: Vec<f32> = (0..kv_heads * ctx * hd).map(|i| val(i + 211)).collect();
            let mut probs_ord = vec![0.0f32; positions];
            let mut out_ord = vec![0.0f32; heads * hd];
            attend(&q, &k, &v, &mut probs_ord, &mut out_ord, kv_heads, hd, false);
            let mut probs_fast = vec![0.0f32; positions];
            let mut out_fast = vec![0.0f32; heads * hd];
            attend(&q, &k, &v, &mut probs_fast, &mut out_fast, kv_heads, hd, true);
            let max_err = out_ord.iter().zip(&out_fast).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err < 1e-5, "fast vs ordered attention max_err={max_err} for ({heads},{kv_heads},{hd})");
        }
    }

    #[test]
    fn attend_ring_scaled_bf16_and_int8_match_fp32_including_wrap() {
        for (group, hd, slots, window, pos, scale) in [
            (4, 256, 32, 32, 19, 1.0f32),
            (4, 256, 32, 32, 45, 1.0f32),
            (4, 512, 48, 48, 37, 1.0f32),
            (4, 128, 32, 32, 23, 1.0 / (128.0f32).sqrt()),
        ] {
            let val = |i: usize| ((i * 7919 % 1009) as f32 - 504.0) / 800.0;
            let q: Vec<f32> = (0..group * hd).map(|i| val(i + 17)).collect();
            let k_fp32: Vec<f32> = (0..slots * hd).map(|i| val(i + 131)).collect();
            let v_fp32: Vec<f32> = (0..slots * hd).map(|i| val(i + 257)).collect();
            let k_bf16: Vec<u16> = k_fp32.iter().map(|&x| f32_to_bf16(x)).collect();
            let v_bf16: Vec<u16> = v_fp32.iter().map(|&x| f32_to_bf16(x)).collect();
            let mut k_i8 = vec![0i8; slots * hd];
            let mut v_i8 = vec![0i8; slots * hd];
            let mut ks = vec![0.0f32; slots];
            let mut vs = vec![0.0f32; slots];
            for s in 0..slots {
                ks[s] = quant_row_i8(&k_fp32[s * hd..(s + 1) * hd], &mut k_i8[s * hd..(s + 1) * hd]);
                vs[s] = quant_row_i8(&v_fp32[s * hd..(s + 1) * hd], &mut v_i8[s * hd..(s + 1) * hd]);
            }
            let count = (pos + 1).min(window);
            let mut out_ref = vec![0.0f32; group * hd];
            let mut p_ref = vec![0.0f32; count];
            for g in 0..group {
                crate::vlm::math::attend(
                    &q[g * hd..(g + 1) * hd],
                    &k_fp32,
                    &v_fp32,
                    hd,
                    slots,
                    pos,
                    window,
                    scale,
                    &mut p_ref,
                    &mut out_ref[g * hd..(g + 1) * hd],
                );
            }
            let mut out_bf16 = vec![0.0f32; group * hd];
            let mut p_bf16 = vec![0.0f32; group * count];
            attend_bf16_ring_scaled(
                &q, &k_bf16, &v_bf16, slots, pos, window, hd, scale, true, &mut p_bf16, &mut out_bf16,
            );
            let mut out_i8 = vec![0.0f32; group * hd];
            let mut p_i8 = vec![0.0f32; group * count];
            attend_q8_ring_scaled(
                &q, &k_i8, &ks, &v_i8, &vs, slots, pos, window, hd, scale, true, &mut p_i8, &mut out_i8,
            );
            let max_bf16 = out_ref.iter().zip(&out_bf16).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let max_i8 = out_ref.iter().zip(&out_i8).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_bf16 < 3e-3, "bf16 ring max_err={max_bf16} (hd={hd}, pos={pos})");
            assert!(max_i8 < 1.5e-2, "int8 ring max_err={max_i8} (hd={hd}, pos={pos})");
            let mut out_f32_fast = vec![0.0f32; group * hd];
            let mut p_fast = vec![0.0f32; count];
            for g in 0..group {
                crate::vlm::math::attend_fast(
                    &q[g * hd..(g + 1) * hd],
                    &k_fp32,
                    &v_fp32,
                    hd,
                    slots,
                    pos,
                    window,
                    scale,
                    &mut p_fast,
                    &mut out_f32_fast[g * hd..(g + 1) * hd],
                );
            }
            let mut out_f32_ring = vec![0.0f32; group * hd];
            let mut p_ring = vec![0.0f32; group * count];
            attend_f32_ring_scaled(&q, &k_fp32, &v_fp32, slots, pos, window, hd, scale, &mut p_ring, &mut out_f32_ring);
            for i in 0..out_f32_fast.len() {
                assert_eq!(
                    out_f32_ring[i].to_bits(),
                    out_f32_fast[i].to_bits(),
                    "f32 ring bit mismatch at (hd={hd}, pos={pos})[{i}]"
                );
            }
        }
    }

    #[test]
    fn ring_kernels_hd_gt_512_heap_path_and_exact_softmax() {
        let (hd, group, slots, window, pos) = (576usize, 2usize, 6usize, 6usize, 9usize);
        let scale = 1.0f32 / (hd as f32).sqrt();
        let count = (pos + 1).min(window);
        let q: Vec<f32> = (0..group * hd).map(|i| (((i * 7 + 3) % 29) as f32 - 14.0) * 0.05).collect();
        let mut k_fp32 = vec![0.0f32; slots * hd];
        let mut v_fp32 = vec![0.0f32; slots * hd];
        let mut k_bf16 = vec![0u16; slots * hd];
        let mut v_bf16 = vec![0u16; slots * hd];
        let mut k_i8 = vec![0i8; slots * hd];
        let mut v_i8 = vec![0i8; slots * hd];
        let mut ks = vec![0.0f32; slots];
        let mut vs = vec![0.0f32; slots];
        for t in 0..=pos {
            let slot = t % slots;
            let kr: Vec<f32> = (0..hd).map(|i| (((i * 11 + t * 5) % 31) as f32 - 15.0) * 0.05).collect();
            let vr: Vec<f32> = (0..hd).map(|i| (((i * 13 + t * 3) % 27) as f32 - 13.0) * 0.05).collect();
            k_fp32[slot * hd..(slot + 1) * hd].copy_from_slice(&kr);
            v_fp32[slot * hd..(slot + 1) * hd].copy_from_slice(&vr);
            for j in 0..hd {
                k_bf16[slot * hd + j] = f32_to_bf16(kr[j]);
                v_bf16[slot * hd + j] = f32_to_bf16(vr[j]);
            }
            ks[slot] = quant_row_i8(&kr, &mut k_i8[slot * hd..(slot + 1) * hd]);
            vs[slot] = quant_row_i8(&vr, &mut v_i8[slot * hd..(slot + 1) * hd]);
        }
        let mut out_ref = vec![0.0f32; group * hd];
        let mut p_ref = vec![0.0f32; count];
        for g in 0..group {
            crate::vlm::math::attend(
                &q[g * hd..(g + 1) * hd],
                &k_fp32,
                &v_fp32,
                hd,
                slots,
                pos,
                window,
                scale,
                &mut p_ref,
                &mut out_ref[g * hd..(g + 1) * hd],
            );
        }
        let mut out_bf16 = vec![0.0f32; group * hd];
        let mut out_i8 = vec![0.0f32; group * hd];
        let mut probs = vec![0.0f32; group * count];
        attend_bf16_ring_scaled(&q, &k_bf16, &v_bf16, slots, pos, window, hd, scale, false, &mut probs, &mut out_bf16);
        attend_q8_ring_scaled(
            &q, &k_i8, &ks, &v_i8, &vs, slots, pos, window, hd, scale, false, &mut probs, &mut out_i8,
        );
        let max_bf16 = out_ref.iter().zip(&out_bf16).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_i8 = out_ref.iter().zip(&out_i8).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_bf16 < 3e-3, "hd=576 bf16 max_err={max_bf16}");
        assert!(max_i8 < 1.5e-2, "hd=576 int8 max_err={max_i8}");
    }
}
