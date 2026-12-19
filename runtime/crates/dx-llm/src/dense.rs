// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.
//! Decoder for Llama-style packs: SmolLM2 and Qwen3 (`qkv_scales.f32`), and "zoo" packs
//! (`zoo.txt`): Qwen2.5 with FP32 Q/K/V bias, Llama-3.2 and MiniCPM5 through their RoPE
//! tables, and LFM2.5 with causal depthwise ShortConv layers.
//!
//! Single-token graphs may fuse the FFN (`lXX_ffn2` for all layers, or per-layer `lXX_ffn`;
//! layers without `lXX_ffn` keep `mlp_in` and `mlp_out`, and `DENSE_NO_FUSED=1` ignores every
//! `lXX_ffn`), ShortConv, a full post-attention block through the next QKV, or chained hybrid
//! blocks (`chains.txt`).
//! With `head_scale.f32` in a Llama-style pack, the LM-head input gets per-token
//! normalisation (zoo packs always have it). `outlier_k.txt` + `down_wt.bf16` split the top
//! `k <= 16` down-projection outliers onto the host. Batched prefill has its own graph layout
//! (optionally using `balanced_prefill.f32`) and shares the KV cache, convolution rings and
//! LM head with decode, swapping banks when combined graphs exceed ~3.82 GiB or need more
//! slots than execution ABI 3 allows in fast mode.

use crate::kernels::{
    attend, attend_bf16, attend_bf16_on, attend_on, bf16, f16, f32_to_bf16, normalize, rms, rms_fast, rms_in_place,
    rms_in_place_fast, rotate, swiglu, swiglu_lfm3,
};
use crate::multimodal::PromptPlan;
use crate::pack::{Table16, floats, invalid, positive, words};
use crate::prefill::{Rows, each_row, prefill_fused_ffn_rms, prefill_project, prefill_project_fused};
use crate::shortconv::{ChainSpec, ShortConv, load_chains};
use crate::spinkv::SpinKvPool;
use crate::{
    DeviceOptions, Engine, Error, KvDtype, Numerics, Result, RowSink, Timing, add_residual, flag,
    fused_ffn as run_fused_ffn, ms, scaled_input,
};
use dx_profiler::{GraphMeta, HostOpKind, Profiler};
use dx_rt::{DType, Residency, Session, SessionMemory, SessionPlan, Submission};
use rayon::prelude::*;
use std::cell::Cell;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// Contents of `dims.txt` (and `zoo.txt`).
#[derive(Clone, Debug, PartialEq)]
pub struct Dimensions {
    pub layers: usize,
    pub width: usize,
    pub ffn: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub shard: usize,
    pub rotary_rows: usize,
    pub context: usize,
    pub qk_norm: bool,
    pub epsilon: f32,
    pub theta: f32,
    pub eos: Vec<u32>,
    /// Per layer: ShortConv instead of attention.
    pub convolution: Vec<bool>,
    pub filter: usize,
    pub zoo: bool,
}

const SMOL: [i64; 8] = [30, 576, 1536, 9, 3, 64, 49152, 0];
const QWEN: [i64; 8] = [28, 1024, 3072, 16, 8, 128, 151936, 1];
/// Longest context of a zoo pack whose RoPE table is shorter.
const ZOO_CONTEXT: i64 = 4096;

impl Dimensions {
    pub fn load(pack: &Path, context: usize) -> Result<Self> {
        let file = pack.join("dims.txt");
        let zoo_file = pack.join("zoo.txt");
        let zoo = zoo_file.exists();
        let w = words(&file)?;
        let bad = || invalid(&file);
        let int = |i: usize| -> Result<i64> { w.get(i).and_then(|s| s.parse::<i64>().ok()).ok_or_else(bad) };
        let shape = [int(0)?, int(1)?, int(2)?, int(3)?, int(4)?, int(5)?, int(6)?, int(9)?];
        let shard = int(7)?;
        let rotary_rows = int(8)?;
        let epsilon: f32 = w.get(10).and_then(|s| s.parse().ok()).ok_or_else(bad)?;
        let n_eos = int(11)?;
        let [layers, width, ffn, heads, kv_heads, head_dim, vocab, qnorm] = shape;
        let is_smol = shape == SMOL;
        if (!zoo && !is_smol && shape != QWEN) || !(1..=8).contains(&n_eos) || !epsilon.is_finite() || epsilon <= 0.0 {
            return Err(bad());
        }
        // Positions past a zoo pack's RoPE table continue its frequencies (see `rotary_table`).
        let max_context = if zoo {
            rotary_rows.max(ZOO_CONTEXT)
        } else if is_smol {
            8192
        } else {
            40960
        };
        let context = context as i64;
        if context < 1 || context > max_context || rotary_rows < 1 || rotary_rows > max_context {
            return Err(Error::invalid("context or RoPE table exceeds model limits"));
        }
        if !(1..=128).contains(&layers)
            || !(1..=8192).contains(&width)
            || !(1..=32768).contains(&ffn)
            || !(1..=64).contains(&heads)
            || kv_heads < 1
            || heads % kv_heads != 0
            || !(2..=256).contains(&head_dim)
            || head_dim % 2 != 0
            || !(1..=262_144).contains(&vocab)
            || !(1..=65472).contains(&shard)
            || !(0..=1).contains(&qnorm)
        {
            return Err(bad());
        }
        let mut eos = Vec::new();
        for i in 0..n_eos as usize {
            let id = int(12 + i)?;
            if id < 0 || id >= vocab {
                return Err(bad());
            }
            eos.push(id as u32);
        }
        if w.len() != 12 + n_eos as usize {
            return Err(bad());
        }
        let mut convolution = vec![false; layers as usize];
        let mut filter = 0;
        if zoo {
            let z = words(&zoo_file)?;
            let zbad = || invalid(&zoo_file);
            filter = z.first().and_then(|s| s.parse::<i64>().ok()).filter(|f| (0..=8).contains(f)).ok_or_else(zbad)?
                as usize;
            if z.len() != 1 + convolution.len() {
                return Err(zbad());
            }
            for (kind, s) in convolution.iter_mut().zip(&z[1..]) {
                match s.parse::<i64>() {
                    Ok(0) => *kind = false,
                    Ok(1) if filter > 0 => *kind = true,
                    _ => return Err(zbad()),
                }
            }
        }
        Ok(Self {
            layers: layers as usize,
            width: width as usize,
            ffn: ffn as usize,
            heads: heads as usize,
            kv_heads: kv_heads as usize,
            head_dim: head_dim as usize,
            vocab: vocab as usize,
            shard: shard as usize,
            rotary_rows: rotary_rows as usize,
            context: context as usize,
            qk_norm: qnorm != 0,
            epsilon,
            theta: if is_smol { 100_000.0 } else { 1_000_000.0 },
            eos,
            convolution,
            filter,
            zoo,
        })
    }

    pub fn query_width(&self) -> usize {
        self.heads * self.head_dim
    }

    pub fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    pub fn qkv_width(&self) -> usize {
        self.query_width() + 2 * self.kv_width()
    }

    pub fn operator_in(&self, layer: usize) -> usize {
        if self.convolution[layer] { 3 * self.width } else { self.qkv_width() }
    }

    pub fn operator_out(&self, layer: usize) -> usize {
        if self.convolution[layer] { self.width } else { self.query_width() }
    }

    pub fn norms_per_layer(&self, layer: usize) -> usize {
        2 * self.width + if self.qk_norm && !self.convolution[layer] { 2 * self.head_dim } else { 0 }
    }

    pub fn scales_per_layer(&self, layer: usize, ffn2: bool) -> usize {
        if ffn2 {
            // qkv (width + op_in), o (op_out + width), ffn2 (width + width)
            4 * self.width + self.operator_in(layer) + self.operator_out(layer)
        } else {
            4 * self.width + self.operator_in(layer) + self.operator_out(layer) + 3 * self.ffn
        }
    }

    pub fn conv_layers(&self) -> usize {
        self.convolution.iter().filter(|&&c| c).count()
    }

    pub fn norm_count(&self) -> usize {
        (2 * self.layers + 1) * self.width
            + if self.qk_norm { 2 * self.head_dim * (self.layers - self.conv_layers()) } else { 0 }
    }

    pub fn scale_count(&self, ffn2: bool) -> usize {
        (0..self.layers).map(|i| self.scales_per_layer(i, ffn2)).sum()
    }

    pub fn head_shards(&self) -> usize {
        self.vocab.div_ceil(self.shard)
    }
}

pub const GRAPHS_PER_LAYER: usize = 4;
/// The projections of a layer, in session order.
const KINDS: [&str; GRAPHS_PER_LAYER] = ["qkv", "o", "mlp_in", "mlp_out"];
/// Device bytes up to which the decode and prefill graphs stay resident together (about 3.82 GiB).
const CO_RESIDENT_LIMIT: u64 = 4_100_000_000;

fn body_kinds(ffn2: bool) -> &'static [&'static str] {
    if ffn2 { &["qkv", "o", "ffn2"] } else { &["qkv", "o", "mlp_in", "mlp_out"] }
}

/// Whether `folder` holds fused feed-forward graphs (`l00_ffn2.dxnn` or `l00_ffn.dxnn`).
pub fn fused_ffn_graphs(folder: &Path) -> bool {
    folder.join("l00_ffn2.dxnn").is_file()
        || (folder.join("l00_ffn.dxnn").is_file() && std::env::var_os("DENSE_NO_FUSED").is_none())
}

/// Per layer, whether its feed-forward block runs as one fused graph: `l00_ffn2.dxnn` is
/// present, or `lXX_ffn.dxnn` is in `folder` and `DENSE_NO_FUSED` is not set.
pub fn fused_layers(folder: &Path, d: &Dimensions) -> Vec<bool> {
    if folder.join("l00_ffn2.dxnn").is_file() {
        return vec![true; d.layers];
    }
    let enabled = std::env::var_os("DENSE_NO_FUSED").is_none();
    (0..d.layers).map(|layer| enabled && folder.join(format!("l{layer:02}_ffn.dxnn")).is_file()).collect()
}

/// Whether `folder` holds fused feed-forward graphs that the decoder will use (for any layer).
pub fn fused_ffn(folder: &Path, d: &Dimensions) -> bool {
    fused_layers(folder, d).iter().any(|&f| f)
}

/// Whether `mega_path` ends at `h2` (`--no-final-norm`, outputting `d.width` floats instead of
/// `d.qkv_width() + d.width`) and therefore needs a standalone `l{i+1}_qkv.dxnn` graph.
/// Distinguishes DeepStack-boundary mega graphs from full fused mega graphs in packs that also ship
/// standalone `l{i+1}_qkv.dxnn` files for `--prefill` or `DX_NO_MEGA=1`.
fn mega_needs_standalone_next_qkv(mega_path: &Path, d: &Dimensions) -> bool {
    let Ok(model) = dxnn::inspect(mega_path) else {
        return false;
    };
    let out_elems: usize = model.outputs.iter().map(dxnn::Tensor::elements).sum();
    out_elems > 0 && out_elems < d.width + d.qkv_width()
}

#[derive(Clone, Copy, Debug)]
struct LayerGraphs {
    first: usize,
    shortconv: bool,
    fused_ffn: bool,
    /// Optional standalone `l{i+1}_qkv.dxnn` graph when `l{i}_mega` ends at `h2` (`--no-final-norm`),
    /// allowing host-side DeepStack residual injection between layers `i` and `i + 1`.
    next_qkv: Option<usize>,
}

#[derive(Debug)]
struct DecodePlan {
    paths: Vec<PathBuf>,
    layers: Vec<LayerGraphs>,
    chains: Vec<ChainSpec>,
    head_paths: Vec<PathBuf>,
    head_offset: usize,
    fused_head: bool,
    mega: bool,
    split_mega: bool,
    hybrid_mega: bool,
    ffn2: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HeadMode {
    None,
    Logits,
    Argmax,
}

impl DecodePlan {
    fn detect(folder: &Path, d: &Dimensions) -> Self {
        Self::build(folder, d, !flag("DX_NO_MEGA"), !flag("DX_NO_SHORTCONV"))
    }

    fn build(folder: &Path, d: &Dimensions, allow_mega: bool, allow_shortconv: bool) -> Self {
        let chains = if allow_mega
            && !flag("DX_NO_CHAIN")
            && d.convolution.iter().any(|&c| c)
            && folder.join("chains.txt").is_file()
        {
            load_chains(folder).unwrap_or_default()
        } else {
            Vec::new()
        };
        let hybrid_mega = !chains.is_empty()
            || (allow_mega && d.convolution.iter().any(|&c| c) && folder.join("l00_conv_mega.dxnn").is_file());
        let split_mega = allow_mega
            && !d.convolution.iter().any(|&c| c)
            && folder.join("l00_mega_a.dxnn").is_file()
            && folder.join("l00_mega_b.dxnn").is_file();
        let mega =
            split_mega || (allow_mega && !d.convolution.iter().any(|&c| c) && folder.join("l00_mega.dxnn").is_file());
        let all_ffn2 = !mega && !hybrid_mega && folder.join("l00_ffn2.dxnn").is_file();
        let allow_fused_ffn = !mega && !hybrid_mega && !all_ffn2 && std::env::var_os("DENSE_NO_FUSED").is_none();
        let head_paths: Vec<PathBuf> = (0..d.head_shards()).map(|s| folder.join(format!("head{s:02}.dxnn"))).collect();
        let allow_fused_head = !flag("DX_NO_FUSED_HEAD");
        let mut paths = Vec::new();
        let mut layers = Vec::with_capacity(d.layers);
        if !chains.is_empty() {
            let fused_path = folder.join(format!("chain{:02}_head.dxnn", chains.len() - 1));
            let fused_head = allow_fused_head && fused_path.is_file();
            for (idx, ch) in chains.iter().enumerate() {
                if fused_head && idx + 1 == chains.len() {
                    paths.push(fused_path.clone());
                } else {
                    paths.push(ch.path.clone());
                }
            }
            for _ in 0..d.layers {
                layers.push(LayerGraphs { first: 0, shortconv: false, fused_ffn: false, next_qkv: None });
            }
            let head_offset = paths.len();
            if !fused_head {
                paths.extend(head_paths.iter().cloned());
            }
            return Self {
                paths,
                layers,
                chains,
                head_paths,
                head_offset,
                fused_head,
                mega,
                split_mega,
                hybrid_mega,
                ffn2: false,
            };
        }
        if mega {
            paths.push(folder.join("l00_qkv.dxnn"));
        }
        let fused_mega_path =
            if d.layers > 0 { folder.join(format!("l{:02}_mega_head.dxnn", d.layers - 1)) } else { PathBuf::new() };
        let fused_head =
            allow_fused_head && mega && !split_mega && !hybrid_mega && d.layers > 0 && fused_mega_path.is_file();
        for (i, &conv) in d.convolution.iter().enumerate() {
            let file = |name: &str| folder.join(format!("l{i:02}_{name}.dxnn"));
            let shortconv = allow_shortconv && conv && file("shortconv").is_file();
            let ffn_kind = if all_ffn2 {
                Some("ffn2")
            } else if allow_fused_ffn && file("ffn").is_file() {
                Some("ffn")
            } else {
                None
            };
            let first = paths.len();
            let mut next_qkv = None;
            if hybrid_mega {
                paths.push(file(if conv { "conv_mega" } else { "mega" }));
            } else if split_mega {
                paths.push(file("mega_a"));
                paths.push(file("mega_b"));
            } else if mega {
                if fused_head && i + 1 == d.layers {
                    paths.push(fused_mega_path.clone());
                } else {
                    let mega_path = file("mega");
                    let next_qkv_path = (i + 1 < d.layers)
                        .then(|| folder.join(format!("l{:02}_qkv.dxnn", i + 1)))
                        .filter(|p| p.is_file() && mega_needs_standalone_next_qkv(&mega_path, d));
                    paths.push(mega_path);
                    if let Some(p) = next_qkv_path {
                        next_qkv = Some(paths.len());
                        paths.push(p);
                    }
                }
            } else {
                if shortconv {
                    paths.push(file("shortconv"));
                } else {
                    paths.extend([file("qkv"), file("o")]);
                }
                if let Some(kind) = ffn_kind {
                    paths.push(file(kind));
                } else {
                    paths.extend([file("mlp_in"), file("mlp_out")]);
                }
            }
            layers.push(LayerGraphs { first, shortconv, fused_ffn: ffn_kind.is_some(), next_qkv });
        }
        let ffn2 = d.layers > 0 && layers.iter().all(|l| l.fused_ffn);
        let head_offset = paths.len();
        if !fused_head {
            paths.extend(head_paths.iter().cloned());
        }
        Self { paths, layers, chains, head_paths, head_offset, fused_head, mega, split_mega, hybrid_mega, ffn2 }
    }

    fn prefill_bank(&self, mut paths: Vec<PathBuf>) -> Vec<PathBuf> {
        paths.extend_from_slice(&self.head_paths);
        paths
    }
}

/// Decode graphs followed by the LM head, in session order.
pub fn graph_paths(folder: &Path, d: &Dimensions) -> Vec<PathBuf> {
    DecodePlan::detect(folder, d).paths
}

#[derive(Debug, Default)]
struct PrefillPlan {
    paths: Vec<PathBuf>,
    ffn2: bool,
}

impl PrefillPlan {
    fn detect(folder: &Path, d: &Dimensions) -> Self {
        // In a shared directory, pXX_mlp_in takes precedence over a decode-only lXX_ffn2.
        let ffn2 = folder.join("p00_ffn2.dxnn").is_file()
            || (!folder.join("p00_mlp_in.dxnn").is_file() && folder.join("l00_ffn2.dxnn").is_file());
        let mut paths = Vec::new();
        for i in 0..d.layers {
            for kind in body_kinds(ffn2) {
                let p = folder.join(format!("p{i:02}_{kind}.dxnn"));
                paths.push(if p.is_file() { p } else { folder.join(format!("l{i:02}_{kind}.dxnn")) });
            }
        }
        if paths.iter().all(|p| p.is_file()) { Self { paths, ffn2 } } else { Self::default() }
    }
}

/// Offsets always follow the scale file, even when a single graph replaces several projections.
fn balanced_scales(pack: &Path, d: &Dimensions, decode: &DecodePlan, pf: &PrefillPlan) -> Result<(Vec<f32>, bool)> {
    let file = pack.join("balanced.f32");
    let bytes = file.metadata().map_err(|_| invalid(&file))?.len();
    let qkv = d.width + d.qkv_width();
    let has_next_qkv = decode.layers.iter().any(|l| l.next_qkv.is_some());
    let standalone_qkvs = 1 + decode.layers.iter().filter(|l| l.next_qkv.is_some()).count();
    if decode.mega && pf.paths.is_empty() && bytes == 4 * (standalone_qkvs * qkv) as u64 {
        return Ok((positive(&file, standalone_qkvs * qkv)?, false));
    }
    if has_next_qkv {
        return Err(Error::invalid(
            "DeepStack-boundary mega packs with standalone next-layer QKV require compact standalone-QKV balanced.f32 and cannot use full-table / --prefill scales",
        ));
    }
    let compact = (decode.ffn2 || (decode.mega && pf.ffn2))
        && (pf.paths.is_empty() || pf.ffn2)
        && bytes == 4 * d.scale_count(true) as u64;
    Ok((positive(&file, d.scale_count(compact))?, compact))
}

fn mega_input(dst: &mut [f32], attention: &[f32], scale: &[f32], hidden: &[f32]) {
    let (attn, residual) = dst.split_at_mut(attention.len());
    scaled_input(attn, attention, scale);
    residual.copy_from_slice(hidden);
}

/// Whether `folder` holds batched prefill graphs (`p00_qkv.dxnn`).
pub fn has_prefill(folder: &Path) -> bool {
    folder.join("p00_qkv.dxnn").is_file()
}

/// Prefill graph files in session order: `pXX_{qkv,o,mlp_in,mlp_out}` for every layer.
pub fn prefill_paths(folder: &Path, d: &Dimensions) -> Vec<PathBuf> {
    (0..d.layers).flat_map(|i| KINDS.map(|kind| folder.join(format!("p{i:02}_{kind}.dxnn")))).collect()
}

fn co_resident(memory: SessionMemory) -> bool {
    memory.device_bytes() <= CO_RESIDENT_LIMIT
}

/// RoPE cosine/sine rows; positions past the pack's table continue its frequencies (see
/// [`extension_frequencies`]).
fn rotary_table(pack: &Path, d: &Dimensions) -> Result<Vec<f32>> {
    let mut table = floats(&pack.join("rotary.f32"), d.rotary_rows * d.head_dim)?;
    if d.context > d.rotary_rows {
        let inverse = extension_frequencies(&table, d);
        table.resize(d.context * d.head_dim, 0.0);
        let half = d.head_dim / 2;
        for (j, &inverse) in inverse.iter().enumerate() {
            for position in d.rotary_rows..d.context {
                let (sine, cosine) = dx_uapi::sincosf(position as f32 * inverse);
                let index = position * d.head_dim + j;
                table[index] = cosine;
                table[index + half] = sine;
            }
        }
    }
    Ok(table)
}

/// Inverse frequencies of the RoPE pairs for positions past a table of rows `[cos | sin]`:
/// `theta`'s (1e6, or 1e5 for SmolLM2) when the table follows them to 0.1 %, else the table's
/// own, read from the angles of row 1 and of the last row. Packs with another base (MiniCPM5)
/// or scaled frequencies (Llama-3.2) take the second path.
fn extension_frequencies(table: &[f32], d: &Dimensions) -> Vec<f32> {
    let (hd, half) = (d.head_dim, d.head_dim / 2);
    let from_theta: Vec<f32> = (0..half).map(|j| 1.0 / d.theta.powf((2 * j) as f32 / hd as f32)).collect();
    let last = d.rotary_rows - 1;
    if last == 0 {
        return from_theta;
    }
    let angle = |row: usize, j: usize| f64::from(table[row * hd + half + j]).atan2(f64::from(table[row * hd + j]));
    let from_table: Vec<f64> = (0..half)
        .map(|j| {
            // Row 1 gives the frequency within half a turn; the last row refines it.
            let end = angle(last, j);
            let turns = ((last as f64 * angle(1, j) - end) / std::f64::consts::TAU).round();
            (end + std::f64::consts::TAU * turns) / last as f64
        })
        .collect();
    let follows = from_table.iter().zip(&from_theta).all(|(&t, &f)| (t - f64::from(f)).abs() <= 1e-3 * f64::from(f));
    if follows { from_theta } else { from_table.iter().map(|&t| t as f32).collect() }
}

/// ShortConv filters from `short_conv.f32` order (per layer, `channel * filter + tap`) to tap-major
/// order (`tap * width + channel`), so each tap is one contiguous row.
#[cfg(test)]
fn tap_major(filters: &[f32], width: usize, filter: usize) -> Vec<f32> {
    let n = width * filter;
    filters.chunks_exact(n).flat_map(|block| (0..n).map(move |j| block[j % width * filter + j / width])).collect()
}

/// One position of a causal depthwise ShortConv. `input` is the `[B | C | x]` projection; B*x joins
/// `history` (a ring of `filter` rows), and each channel sums `taps` (tap-major, the last tap for
/// the current row) times its rows from the oldest to the current one, starting from zero, before
/// the C gate.
#[cfg(test)]
fn short_conv_row(history: &mut [f32], taps: &[f32], input: &[f32], out: &mut [f32], position: usize) {
    let width = out.len();
    let filter = taps.len() / width;
    let (b, rest) = input.split_at(width);
    let (c, x) = rest.split_at(width);
    let slot = position % filter * width;
    for ((h, &b), &x) in history[slot..slot + width].iter_mut().zip(b).zip(x) {
        *h = b * x;
    }
    out.fill(0.0);
    for t in (position + 1).saturating_sub(filter)..=position {
        let row = &history[t % filter * width..][..width];
        let tap = &taps[(t + filter - 1 - position) * width..][..width];
        for ((o, &h), &k) in out.iter_mut().zip(row).zip(tap) {
            *o += h * k;
        }
    }
    for (o, &c) in out.iter_mut().zip(c) {
        *o *= c;
    }
}

/// Most outlier inputs per down projection.
const MAX_OUTLIERS: usize = 16;

/// Host outlier inputs of the down projection.
#[derive(Debug)]
struct Outliers {
    k: usize,
    /// BF16 rows `layer * ffn + input`, `width` values each.
    weights: Table16,
}

/// The count in `outlier_k.txt`: a single integer from 0 to [`MAX_OUTLIERS`].
fn outlier_count(path: &Path) -> Result<usize> {
    match words(path)?.as_slice() {
        [k] => k.parse::<usize>().ok().filter(|&k| k <= MAX_OUTLIERS).ok_or_else(|| invalid(path)),
        _ => Err(invalid(path)),
    }
}

/// `outlier_k.txt` and `down_wt.bf16`, or none when the pack has no outliers (or `k` is 0).
fn load_outliers(pack: &Path, d: &Dimensions) -> Result<Option<Outliers>> {
    let file = pack.join("outlier_k.txt");
    if !file.exists() {
        return Ok(None);
    }
    let k = outlier_count(&file)?;
    if k == 0 {
        return Ok(None);
    }
    let weights = Table16::open(&pack.join("down_wt.bf16"), d.layers * d.ffn, d.width)?;
    Ok(Some(Outliers { k, weights }))
}

/// Take the `k` inputs with the largest `|x * scale|` off the INT8 down projection: `masked` is
/// `x` with them zeroed, and `extra` gets their products with the BF16 weight rows `first + i`,
/// largest first. Ties keep the lower index; zero products are never taken.
fn split_outliers(
    x: &[f32],
    scale: &[f32],
    k: usize,
    weights: &Table16,
    first: usize,
    masked: &mut [f32],
    extra: &mut [f32],
) {
    masked.copy_from_slice(x);
    extra.fill(0.0);
    if k == 0 {
        return;
    }
    let mut top = [(0.0f32, 0usize); MAX_OUTLIERS];
    let top = &mut top[..k];
    for (i, (&v, &s)) in x.iter().zip(scale).enumerate() {
        let magnitude = (v * s).abs();
        if magnitude > top[k - 1].0 {
            let mut at = k - 1;
            while at > 0 && magnitude > top[at - 1].0 {
                top[at] = top[at - 1];
                at -= 1;
            }
            top[at] = (magnitude, i);
        }
    }
    for &(magnitude, i) in top.iter() {
        if magnitude == 0.0 {
            continue;
        }
        let v = x[i];
        masked[i] = 0.0;
        for (e, &bits) in extra.iter_mut().zip(weights.row(first + i)) {
            *e += v * bf16(bits);
        }
    }
}

#[derive(Debug)]
struct Layer {
    keys: Vec<f32>,
    values: Vec<f32>,
    keys_bf16: Vec<u16>,
    values_bf16: Vec<u16>,
    conv: Option<ShortConv>,
    norm: usize,
    scale: usize,
}

#[derive(Debug, Default)]
struct PrefillBufs {
    rows: usize,
    first_graph: usize,
    ffn2: bool,
    paths: Vec<PathBuf>,
    scales: Option<Vec<f32>>,
    h: Vec<f32>,
    n: Vec<f32>,
    op: Vec<f32>,
    attn: Vec<f32>,
    proj: Vec<f32>,
    gu: Vec<f32>,
    pr: Vec<f32>,
    gain: Vec<f32>,
    masked: Vec<f32>,
    extra: Vec<f32>,
}

/// Dense decoder over one resident [`Session`] (or 2-phase bank swap when decode + prefill > 3.82 GiB).
#[derive(Debug)]
pub struct Decoder {
    dims: Dimensions,
    decode: DecodePlan,
    mega_o_scales: Vec<f32>,
    mega_host_bias: bool,
    embedding: Table16,
    norms: Vec<f32>,
    qkv_scales: Vec<f32>,
    scales: Vec<f32>,
    rotary: Vec<f32>,
    qkv_bias: Vec<f32>,
    head_scale: Vec<f32>,
    outliers: Option<Outliers>,
    /// The host part of a down projection with outliers.
    extra: Vec<f32>,
    layers: Vec<Layer>,
    hidden: Vec<f32>,
    normalized: Vec<f32>,
    qkv: Vec<f32>,
    attention: Vec<f32>,
    projected: Vec<f32>,
    probabilities: Vec<f32>,
    scaled: Vec<f32>,
    gate_up: Vec<f32>,
    product: Vec<f32>,
    logits: Vec<f32>,
    /// None only after a failed bank swap.
    session: Option<Session>,
    prefill_bank: Vec<PathBuf>,
    device: DeviceOptions,
    decode_resident: bool,
    head_offset: usize,
    prefill: PrefillBufs,
    batch: bool,
    /// Reordered sums and a polynomial `exp` (not bit-identical; see [`Numerics::Fast`]).
    fast: bool,
    /// KV-cache storage precision (defaults to [`KvDtype::Fp32`], independent of `fast`).
    kv_dtype: KvDtype,
    /// Opt-in async submit+reap on dxm1-open 3.2+ (defaults to `false`).
    async_reap: bool,
    pool: Option<rayon::ThreadPool>,
    spin_kv: Option<SpinKvPool>,
    threads: usize,
    vision_token: Option<i64>,
    vision_embeds: Vec<f32>,
    vision_cursor: usize,
    deepstack: Vec<Vec<f32>>,
    mrope: Option<([usize; 3], [usize; 3])>,
    rotary_base: Vec<f32>,
    conv_past: Vec<f32>,
    profiler: Option<Arc<Profiler>>,
    /// Graph stems indexed by active session graph ID (populated only when profiler is attached).
    graph_names: Vec<String>,
    cur_pos: Option<u32>,
}

/// Load raw channel-major ShortConv filter weights (`short_conv.f32`: per conv layer,
/// `channel * filter + tap`). `ShortConv::new` performs the single transpose to tap-major order.
fn load_conv_filters(pack: &Path, d: &Dimensions) -> Result<Vec<f32>> {
    if d.conv_layers() != 0 {
        floats(&pack.join("short_conv.f32"), d.conv_layers() * d.width * d.filter)
    } else {
        Ok(Vec::new())
    }
}

/// Build per-layer KV / ShortConv state from raw channel-major `conv_filters`.
fn build_layers(d: &Dimensions, conv_filters: &[f32], compact: bool) -> Vec<Layer> {
    let mut layers = Vec::with_capacity(d.layers);
    let (mut norm, mut scale, mut kernels) = (0, 0, conv_filters);
    for i in 0..d.layers {
        let conv = d.convolution[i].then(|| {
            let (kernel, rest) = kernels.split_at(d.width * d.filter);
            kernels = rest;
            ShortConv::new(kernel, d.width, d.filter)
        });
        let kv = if conv.is_some() { 0 } else { d.context * d.kv_width() };
        layers.push(Layer {
            keys: vec![0.0; kv],
            values: vec![0.0; kv],
            keys_bf16: Vec::new(),
            values_bf16: Vec::new(),
            conv,
            norm,
            scale,
        });
        norm += d.norms_per_layer(i);
        scale += d.scales_per_layer(i, compact);
    }
    layers
}

/// `balanced_prefill.f32` (positive, laid out like `balanced.f32`), or none without the file.
fn prefill_scales(pack: &Path, d: &Dimensions, compact: bool) -> Result<Option<Vec<f32>>> {
    let file = pack.join("balanced_prefill.f32");
    if !file.exists() {
        return Ok(None);
    }
    positive(&file, d.scale_count(compact)).map(Some)
}

/// Plan the initial session. The bank paths are set when prefill runs in a separate session.
#[cfg(test)]
fn prefill_plan(
    paths: &[PathBuf],
    decode_paths: &[PathBuf],
    d: &Dimensions,
    submission: Submission,
) -> Result<(SessionPlan, usize, Vec<PathBuf>)> {
    if let Some(missing) = paths.iter().find(|path| !path.is_file()) {
        return Err(Error::invalid(format!("missing prefill graph {}", missing.display())));
    }
    if submission != Submission::Fast || decode_paths.len() + paths.len() <= dx_uapi::FAST_MAX_PLANS as usize {
        let plan = SessionPlan::open(&[decode_paths, paths].concat())?;
        if co_resident(plan.memory_for(submission, &[], None)?) {
            let rows = prefill_rows(paths, &plan.models()[decode_paths.len()..], d)?;
            return Ok((plan, rows, Vec::new()));
        }
    }

    SessionPlan::open(decode_paths)?.memory_for(submission, &[], None)?;
    let decode_head = decode_paths.len() - d.head_shards();
    let bank = [paths, &decode_paths[decode_head..]].concat();
    let plan = SessionPlan::open(&bank)?;
    plan.memory_for(submission, &[], None)?;
    let rows = prefill_rows(paths, &plan.models()[..paths.len()], d)?;
    Ok((plan, rows, bank))
}

#[cfg(test)]
fn prefill_rows(paths: &[PathBuf], models: &[dx_rt::Model], d: &Dimensions) -> Result<usize> {
    let rows = models.first().and_then(|m| m.inputs.first()).map_or(0, |t| t.rows);
    for (index, (path, m)) in paths.iter().zip(models).enumerate() {
        let layer = index / GRAPHS_PER_LAYER;
        let (k, n) = match index % GRAPHS_PER_LAYER {
            0 => (d.width, d.operator_in(layer)),
            1 => (d.operator_out(layer), d.width),
            2 => (d.width, 2 * d.ffn),
            _ => (d.ffn, d.width),
        };
        if rows < 2 || !crate::prefill::check_rows(m, rows, k, n) {
            return Err(Error::runtime(format!("prefill tensor size or type mismatch in {}", path.display())));
        }
    }
    Ok(rows)
}

/// The session, or an error after a failed bank swap.
fn active(session: &mut Option<Session>) -> Result<&mut Session> {
    session.as_mut().ok_or_else(|| Error::runtime("no device session after a failed graph bank swap"))
}

fn active_ref(session: &Option<Session>) -> Result<&Session> {
    session.as_ref().ok_or_else(|| Error::runtime("no device session after a failed graph bank swap"))
}

/// RMSNorm into `out`, exact or fast.
fn rms_mode(fast: bool, input: &[f32], weight: &[f32], out: &mut [f32], epsilon: f32) {
    if fast { rms_fast(input, weight, out, epsilon) } else { rms(input, weight, out, epsilon) }
}

impl Decoder {
    pub fn new(
        pack: &Path,
        graphs: &Path,
        context: usize,
        submission: Submission,
        spin_us: u32,
        batch: bool,
    ) -> Result<Self> {
        Self::with_prefill(pack, graphs, None, context, submission, spin_us, batch)
    }

    pub fn new_with_prefill(
        pack: &Path,
        graphs: &Path,
        prefill_dir: Option<&Path>,
        context: usize,
        submission: Submission,
        spin_us: u32,
        batch: bool,
    ) -> Result<Self> {
        let prefill = prefill_dir.or_else(|| has_prefill(graphs).then_some(graphs));
        Self::with_prefill(pack, graphs, prefill, context, submission, spin_us, batch)
    }

    /// [`Decoder::new`] plus the batched prefill graphs of `prefill_dir` (see the module notes).
    pub fn with_prefill(
        pack: &Path,
        graphs: &Path,
        prefill_dir: Option<&Path>,
        context: usize,
        submission: Submission,
        spin_us: u32,
        batch: bool,
    ) -> Result<Self> {
        Self::with_prefill_options(
            pack,
            graphs,
            prefill_dir,
            context,
            batch,
            DeviceOptions { submission, spin_us, verify_shared_weights: false },
        )
    }

    /// Load a decoder with optional verification at load and around bank swaps.
    pub fn with_prefill_options(
        pack: &Path,
        graphs: &Path,
        prefill_dir: Option<&Path>,
        context: usize,
        batch: bool,
        device: DeviceOptions,
    ) -> Result<Self> {
        let d = Dimensions::load(pack, context)?;
        let decode = DecodePlan::detect(graphs, &d);
        let pf = match prefill_dir {
            Some(dir) => {
                let detected = PrefillPlan::detect(dir, &d);
                if detected.paths.is_empty() {
                    return Err(Error::invalid(format!("incomplete prefill graphs in {}", dir.display())));
                }
                detected
            }
            None => PrefillPlan::default(),
        };
        let (scales, compact) = balanced_scales(pack, &d, &decode, &pf)?;
        let o_file = pack.join("mega_o_scales.f32");
        let mega_o_scales = if (decode.mega || decode.hybrid_mega) && o_file.exists() {
            let attn_layers = d.layers - d.conv_layers();
            floats(&o_file, attn_layers * d.query_width())?
        } else {
            Vec::new()
        };
        let embedding = Table16::open(&pack.join("embed_head.f16"), d.vocab, d.width)?;
        let norms = floats(&pack.join("norms.f32"), d.norm_count())?;
        let qkv_scales = if d.zoo {
            Vec::new()
        } else {
            let file = pack.join("qkv_scales.f32");
            let first_only = decode.mega && pf.paths.is_empty() && file.metadata().is_ok_and(|m| m.len() == 12);
            positive(&file, if first_only { 3 } else { d.layers * 3 })?
        };
        let rotary = rotary_table(pack, &d)?;
        let bias_file = pack.join("qkv_bias.f32");
        let qkv_bias = if bias_file.exists() {
            if d.conv_layers() != 0 {
                return Err(invalid(&bias_file));
            }
            floats(&bias_file, d.layers * d.qkv_width())?
        } else {
            Vec::new()
        };
        let conv_filters = load_conv_filters(pack, &d)?;
        // Zoo packs always carry head scales; a Llama-style pack may add them (per-token head input).
        let head_file = pack.join("head_scale.f32");
        let head_scale = if d.zoo || head_file.exists() { positive(&head_file, d.width)? } else { Vec::new() };
        let outliers = load_outliers(pack, &d)?;
        let mut prefill_bank = Vec::new();
        let mut head_offset = decode.head_offset;
        let mut pf_first = 0;
        let mut pf_rows = 0;
        let mut pf_paths = Vec::new();
        let load = |plan: SessionPlan| {
            plan.with_weight_verification(device.verify_shared_weights).load(device.submission, device.spin_us)
        };
        let session = if pf.paths.is_empty() {
            let plan = SessionPlan::open(&decode.paths)?;
            plan.memory_for(device.submission, &[], None)?;
            load(plan)?
        } else {
            let mut combined = decode.paths.clone();
            combined.extend_from_slice(&pf.paths);
            if decode.fused_head {
                combined.extend_from_slice(&decode.head_paths);
            }
            let mut co_plan = None;
            if device.submission != Submission::Fast || combined.len() <= dx_uapi::FAST_MAX_PLANS as usize {
                let plan = SessionPlan::open(&combined)?;
                if co_resident(plan.memory_for(device.submission, &[], None)?) {
                    co_plan = Some(plan);
                }
            }
            if let Some(plan) = co_plan {
                pf_rows = plan.models()[decode.paths.len()].inputs.first().map_or(0, |t| t.rows);
                if pf_rows <= 1 {
                    return Err(Error::runtime("prefill graph has rows <= 1"));
                }
                pf_first = decode.paths.len();
                if decode.fused_head {
                    head_offset = decode.paths.len() + pf.paths.len();
                }
                pf_paths = pf.paths;
                load(plan)?
            } else {
                SessionPlan::open(&decode.paths)?.memory_for(device.submission, &[], None)?;
                head_offset = pf.paths.len();
                prefill_bank = decode.prefill_bank(pf.paths);
                let plan = SessionPlan::open(&prefill_bank)?;
                plan.memory_for(device.submission, &[], None)?;
                pf_rows = plan.models()[0].inputs.first().map_or(0, |t| t.rows);
                if pf_rows <= 1 {
                    return Err(Error::runtime("prefill graph has rows <= 1"));
                }
                load(plan)?
            }
        };

        let prefill = if pf_rows > 0 {
            let max_op = d.qkv_width().max(if d.filter > 0 { 3 * d.width } else { 0 });
            let max_out = d.query_width().max(d.width);
            let pf_scales = prefill_scales(pack, &d, compact)?;
            PrefillBufs {
                rows: pf_rows,
                first_graph: pf_first,
                ffn2: pf.ffn2,
                paths: pf_paths,
                scales: pf_scales,
                h: vec![0.0; pf_rows * d.width],
                n: vec![0.0; pf_rows * d.width],
                op: vec![0.0; pf_rows * max_op],
                attn: vec![0.0; pf_rows * max_out],
                proj: vec![0.0; pf_rows * d.width],
                gu: vec![0.0; pf_rows * 2 * d.ffn],
                pr: vec![0.0; pf_rows * d.ffn],
                gain: vec![0.0; pf_rows],
                masked: if outliers.is_some() { vec![0.0; pf_rows * d.ffn] } else { Vec::new() },
                extra: if outliers.is_some() { vec![0.0; pf_rows * d.width] } else { Vec::new() },
            }
        } else {
            PrefillBufs::default()
        };

        let mut decoder = Self {
            embedding,
            norms,
            qkv_scales,
            scales,
            rotary,
            qkv_bias,
            head_scale,
            extra: if outliers.is_some() { vec![0.0; d.width] } else { Vec::new() },
            outliers,
            layers: Vec::with_capacity(d.layers),
            hidden: vec![0.0; d.width],
            normalized: vec![0.0; d.width],
            qkv: vec![0.0; d.qkv_width().max(if d.filter > 0 { 3 * d.width } else { 0 })],
            attention: vec![0.0; d.query_width().max(d.width)],
            projected: vec![0.0; d.width],
            probabilities: vec![0.0; d.context * d.heads],
            scaled: vec![0.0; d.width.max(d.query_width()).max(d.ffn)],
            gate_up: vec![0.0; 2 * d.ffn],
            product: vec![0.0; d.ffn],
            logits: vec![0.0; d.vocab],
            session: Some(session),
            decode_resident: prefill_bank.is_empty(),
            prefill_bank,
            device,
            head_offset,
            prefill,
            batch,
            fast: false,
            kv_dtype: KvDtype::Fp32,
            async_reap: dx_rt::DEFAULT_ASYNC_REAP,
            pool: None,
            spin_kv: None,
            threads: 1,
            decode,
            mega_o_scales,
            mega_host_bias: flag("DX_MEGA_HOST_BIAS"),
            profiler: None,
            graph_names: Vec::new(),
            cur_pos: None,
            dims: d,
            vision_token: None,
            vision_embeds: Vec::new(),
            vision_cursor: 0,
            deepstack: Vec::new(),
            mrope: None,
            rotary_base: Vec::new(),
            conv_past: Vec::new(),
        };
        decoder.layers = build_layers(&decoder.dims, &conv_filters, compact);
        decoder.check_bank()?;
        Ok(decoder)
    }

    fn session(&self) -> Result<&Session> {
        self.session.as_ref().ok_or_else(|| Error::runtime("no device session after a failed graph bank swap"))
    }

    fn check_io(&self, graph: usize, input: usize, output: usize) -> Result<()> {
        let m = self.session()?.model(graph)?;
        let in_elems: usize = m.inputs.iter().map(|t| t.elements()).sum();
        if m.inputs.is_empty()
            || m.inputs.iter().any(|t| t.dtype != DType::F32)
            || in_elems != input
            || m.outputs.len() != 1
            || m.outputs[0].dtype != DType::F32
            || m.outputs[0].elements() < output
        {
            return Err(Error::runtime(format!("projection tensor size or type mismatch for graph {graph}")));
        }
        Ok(())
    }

    fn check_fused(&self, graph: usize, input: usize, output: usize) -> Result<()> {
        self.check_io(graph, input, output)?;
        let m = self.session()?.model(graph)?;
        if m.inputs.len() != 1 || m.outputs[0].elements() != output {
            return Err(Error::runtime(format!("unexpected fused graph layout at {graph}")));
        }
        Ok(())
    }

    fn gather_mega_o_scales(&self) -> Vec<f32> {
        if self.mega_o_scales.is_empty() {
            return Vec::new();
        }
        let q = self.dims.query_width();
        let mut out = Vec::new();
        for (i, &is_conv) in self.dims.convolution.iter().enumerate() {
            if !is_conv && (i + 1) * q <= self.mega_o_scales.len() {
                out.extend_from_slice(&self.mega_o_scales[i * q..(i + 1) * q]);
            }
        }
        out
    }

    /// Register active session graphs and resident footprint with the attached profiler.
    fn sync_profiler_graphs(&mut self) {
        let enabled = self.profiler.is_some();
        if let Some(session) = self.session.as_mut() {
            session.set_exec_timing(enabled);
        }
        let Some(prof) = self.profiler.as_deref() else {
            self.graph_names.clear();
            return;
        };
        let Some(session) = self.session.as_ref() else {
            return;
        };
        let stem =
            |p: &Path| p.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "graph".to_owned());
        let mut names = Vec::new();
        if self.decode_resident {
            names.extend(self.decode.paths.iter().map(|p| stem(p)));
            if self.prefill_bank.is_empty() && !self.prefill.paths.is_empty() {
                names.extend(self.prefill.paths.iter().map(|p| stem(p)));
                if self.decode.fused_head {
                    names.extend(self.decode.head_paths.iter().map(|p| stem(p)));
                }
            }
        } else {
            names.extend(self.prefill_bank.iter().map(|p| stem(p)));
        }
        for (i, name) in names.iter().enumerate() {
            if let Ok(m) = session.model(i) {
                prof.register_graph(GraphMeta::from_model(name.as_str(), m));
            }
        }
        // Aggregate LM-head shard bytes so batched `EXEC_BATCH` head calls report exact DRAM traffic.
        let shards = self.dims.head_shards();
        if shards > 0 && self.head_offset + shards <= session.residency().graphs {
            let mut meta = GraphMeta {
                name: "head_batch".into(),
                is_batch: true,
                batch_graphs: shards as u32,
                ..GraphMeta::default()
            };
            for s in 0..shards {
                if let Ok(m) = session.model(self.head_offset + s) {
                    meta.weight_bytes = meta.weight_bytes.saturating_add(u64::from(m.weight.size));
                    meta.rmap_bytes = meta.rmap_bytes.saturating_add(u64::from(m.rmap.size));
                    if s == 0 {
                        meta.input_bytes = u64::from(m.input_bytes);
                    }
                    meta.output_bytes = meta.output_bytes.saturating_add(u64::from(m.output_bytes));
                    meta.commands = meta.commands.saturating_add(m.commands);
                }
            }
            prof.register_graph(meta);
        }
        prof.set_resident_bytes(session.residency().device_bytes);
        self.graph_names = names;
    }

    /// Check shared weights before retiring a graph bank and after loading its replacement.
    pub fn verify_weight_bank_swaps(&mut self) {
        self.device.verify_shared_weights = true;
    }

    fn gather_qk_norms(&self) -> Vec<f32> {
        let d = &self.dims;
        if !d.qk_norm {
            return Vec::new();
        }
        let mut out = Vec::with_capacity((d.layers - d.conv_layers()) * 2 * d.head_dim);
        for (i, layer) in self.layers.iter().enumerate() {
            if !d.convolution[i] {
                let base = layer.norm + 2 * d.width;
                out.extend_from_slice(&self.norms[base..base + 2 * d.head_dim]);
            }
        }
        out
    }

    fn check_bank(&mut self) -> Result<()> {
        let d = &self.dims;
        if self.decode_resident {
            if !self.decode.chains.is_empty() {
                let vocab_pad = d.vocab.div_ceil(64) * 64;
                for (graph, ch) in self.decode.chains.iter().enumerate() {
                    let q_in = if ch.attn_layer.is_some() { d.query_width() } else { 0 };
                    let next_pad = if ch.next_rows > 0 { ch.next_rows.div_ceil(64) * 64 } else { 0 };
                    let expected_in = q_in + d.width + ch.conv_layers.len() * d.width;
                    let fused_last = self.decode.fused_head && graph + 1 == self.decode.chains.len();
                    let expected_out = if fused_last {
                        vocab_pad + ch.conv_layers.len() * d.width
                    } else {
                        next_pad + d.width + ch.conv_layers.len() * d.width
                    };
                    self.check_fused(graph, expected_in, expected_out)?;
                }
            } else {
                if self.decode.mega {
                    self.check_io(0, d.width, d.qkv_width())?;
                }
                for (i, layer) in self.decode.layers.iter().enumerate() {
                    let graph = layer.first;
                    if self.decode.hybrid_mega {
                        let next_is_attn = i + 1 < d.layers && !d.convolution[i + 1];
                        let next = if next_is_attn { d.qkv_width().div_ceil(64) * 64 } else { 0 };
                        if d.convolution[i] {
                            let in_elems: usize =
                                self.session()?.model(graph)?.inputs.iter().map(|t| t.elements()).sum();
                            let expected = if in_elems == 2 * d.width { 2 * d.width } else { 4 * d.width };
                            self.check_fused(graph, expected, next + 2 * d.width)?;
                        } else {
                            self.check_fused(graph, d.query_width() + d.width, next + d.width)?;
                        }
                        continue;
                    }
                    if self.decode.mega {
                        let next = if i + 1 == d.layers || layer.next_qkv.is_some() { 0 } else { d.qkv_width() };
                        if self.decode.split_mega {
                            self.check_fused(graph, d.query_width() + d.width, d.ffn + d.width)?;
                            self.check_fused(graph + 1, d.ffn + d.width, next + d.width)?;
                        } else {
                            let expected_out = if self.decode.fused_head && i + 1 == d.layers {
                                d.vocab.div_ceil(64) * 64
                            } else {
                                next + d.width
                            };
                            self.check_fused(graph, d.query_width() + d.width, expected_out)?;
                            if let Some(q_idx) = layer.next_qkv {
                                self.check_io(q_idx, d.width, d.qkv_width())?;
                            }
                        }
                        continue;
                    }
                    let ffn = if layer.shortconv {
                        self.check_fused(graph, 2 * d.width, 2 * d.width)?;
                        graph + 1
                    } else {
                        self.check_io(graph, d.width, d.operator_in(i))?;
                        self.check_io(graph + 1, d.operator_out(i), d.width)?;
                        graph + 2
                    };
                    if layer.fused_ffn {
                        self.check_fused(ffn, d.width, d.width)?;
                    } else {
                        self.check_io(ffn, d.width, 2 * d.ffn)?;
                        self.check_io(ffn + 1, d.ffn, d.width)?;
                    }
                }
            }
        }
        if self.decode_resident && self.decode.fused_head && self.head_offset >= self.session()?.residency().graphs {
            self.logits.resize(d.vocab, 0.0);
            return Ok(());
        }
        // EXEC_BATCH concatenates physical outputs. The last shard may include padding.
        let mut total = 0;
        for s in 0..d.head_shards() {
            let graph = self.head_offset + s;
            self.check_io(graph, d.width, d.shard.min(d.vocab - total))?;
            let m = self.session()?.model(graph)?;
            let n = m.outputs[0].elements();
            if m.inputs.len() != 1 || n > d.shard {
                return Err(Error::runtime(format!("unexpected LM head shard {s}")));
            }
            total += n;
        }
        self.logits.resize(total, 0.0);
        Ok(())
    }

    fn ensure_decode_bank(&mut self) -> Result<()> {
        if !self.decode_resident {
            self.swap_bank(true)?;
        }
        Ok(())
    }

    fn swap_bank(&mut self, decode: bool) -> Result<()> {
        let swap_start = self.profiler.as_deref().map(Profiler::now_us);
        let start = Instant::now();
        // Release the old bank's file before opening the device to upload the next bank.
        if let Some(session) = self.session.take()
            && self.device.verify_shared_weights
        {
            session.close_and_verify_shared_weights()?.check("exit")?;
        }
        let paths = if decode { &self.decode.paths } else { &self.prefill_bank };
        let plan = SessionPlan::open(paths)?;
        plan.memory_for(self.device.submission, &[], None)?;
        let mut session = plan
            .with_weight_verification(self.device.verify_shared_weights)
            .load(self.device.submission, self.device.spin_us)?;
        if self.device.verify_shared_weights {
            session.post_load_weight_report()?.check("post_load")?;
        }
        session.set_async_reap(self.async_reap);
        let r = session.residency();
        if decode {
            eprintln!(
                "prefill_swap_ms={:.3} decode_device_bytes={} decode_graphs={} decode_batch_capacity={}",
                ms(start),
                r.device_bytes,
                r.graphs,
                if self.batch { r.batch_capacity } else { 0 }
            );
        }
        self.session = Some(session);
        self.decode_resident = decode;
        self.head_offset =
            if decode { self.decode.head_offset } else { self.prefill_bank.len() - self.dims.head_shards() };
        self.check_bank()?;
        if let (Some(prof), Some(s_us)) = (self.profiler.as_deref(), swap_start) {
            prof.record_host_op(
                HostOpKind::BankSwap,
                if decode { "bank_swap_decode" } else { "bank_swap_prefill" },
                s_us,
                start.elapsed().as_secs_f64() * 1_000_000.0,
                None,
                self.cur_pos,
            );
        }
        if self.profiler.is_some() {
            self.sync_profiler_graphs();
        }
        Ok(())
    }

    pub fn dimensions(&self) -> &Dimensions {
        &self.dims
    }

    /// Normalise `input` into the graph's transfer area, run the projection, and undo both
    /// scales while reading the output. `timing.runtime` covers this whole call.
    fn linear(&mut self, graph: usize, input: In, output: Out, scale: &mut usize, timing: &mut Timing) -> Result<()> {
        let src: &[f32] = match input {
            In::Normalized => &self.normalized,
            In::Attention(n) => &self.attention[..n],
            In::Product => &self.product,
            In::Scaled(n) => &self.scaled[..n],
        };
        let out: &mut [f32] = match output {
            Out::Qkv(m) => &mut self.qkv[..m],
            Out::Projected => &mut self.projected,
            Out::GateUp => &mut self.gate_up,
        };
        let (n, m) = (src.len(), out.len());
        let (in_scale, out_scale) = self.scales[*scale..*scale + n + m].split_at(n);
        let gain = Cell::new(0.0f32);
        let start = Instant::now();
        let (r, ()) = active(&mut self.session)?.run_f32_with(
            graph,
            |dst| gain.set(normalize(src, in_scale, dst)),
            |y| {
                let g = gain.get();
                for ((o, &p), &s) in out.iter_mut().zip(&y[..m]).zip(out_scale) {
                    *o = p * (s * g);
                }
            },
        )?;
        let wall_ms = ms(start);
        let fw_us = f64::from(r.inf_time);
        timing.runtime += wall_ms;
        timing.device += fw_us / 1000.0;
        if let Some(p) = self.profiler.as_deref() {
            let name = self.graph_names.get(graph).map_or("linear", String::as_str);
            crate::record_single_exec(
                p,
                self.session.as_ref().and_then(Session::last_exec),
                name,
                None,
                wall_ms * 1000.0,
                fw_us,
                self.cur_pos,
            );
        }
        *scale += n + m;
        Ok(())
    }

    fn attention_layer(&mut self, index: usize, position: usize, from_mega: bool) {
        let d = &self.dims;
        let (hd, qw, kw) = (d.head_dim, d.query_width(), d.kv_width());
        let layer = &mut self.layers[index];
        let qkv = &mut self.qkv[..d.qkv_width()];
        // Only standalone QKV projections use the pack's Q/K/V undo factors.
        if !from_mega && !self.qkv_scales.is_empty() {
            let undo = &self.qkv_scales[3 * index..3 * index + 3];
            let (q, rest) = qkv.split_at_mut(qw);
            let (k, v) = rest.split_at_mut(kw);
            for x in q {
                *x /= undo[0];
            }
            for (k, v) in k.iter_mut().zip(v.iter_mut()) {
                *k /= undo[1];
                *v /= undo[2];
            }
        }
        if (!from_mega || self.mega_host_bias) && !self.qkv_bias.is_empty() {
            let bias = &self.qkv_bias[index * d.qkv_width()..(index + 1) * d.qkv_width()];
            for (x, &b) in qkv.iter_mut().zip(bias) {
                *x += b;
            }
        }
        let norms = &self.norms[layer.norm + 2 * d.width..];
        let row = &self.rotary[position * hd..(position + 1) * hd];
        let (cos, sin) = row.split_at(hd / 2);
        let (queries, rest) = qkv.split_at_mut(qw);
        let (keys, values) = rest.split_at_mut(kw);
        if self.kv_dtype == KvDtype::Int8
            && let Some(skv) = self.spin_kv.as_mut()
        {
            let _attn = Profiler::scope_host(
                self.profiler.as_deref(),
                HostOpKind::Attention,
                "attention_int8",
                Some(index as u32),
                Some(position as u32),
            );
            skv.step_attend_rope(index, position, queries, keys, &values[..kw], cos, sin, &mut self.attention[..qw]);
            return;
        }
        {
            let _rope = Profiler::scope_host(
                self.profiler.as_deref(),
                HostOpKind::Rope,
                "qk_norm_rope",
                Some(index as u32),
                Some(position as u32),
            );
            for q in queries.chunks_exact_mut(hd) {
                if d.qk_norm {
                    if self.fast {
                        rms_in_place_fast(q, &norms[..hd], d.epsilon)
                    } else {
                        rms_in_place(q, &norms[..hd], d.epsilon)
                    }
                }
                rotate(q, cos, sin);
            }
            for k in keys.chunks_exact_mut(hd) {
                if d.qk_norm {
                    if self.fast {
                        rms_in_place_fast(k, &norms[hd..2 * hd], d.epsilon)
                    } else {
                        rms_in_place(k, &norms[hd..2 * hd], d.epsilon)
                    }
                }
                rotate(k, cos, sin);
            }
        }
        let _attn = Profiler::scope_host(
            self.profiler.as_deref(),
            HostOpKind::Attention,
            "attention",
            Some(index as u32),
            Some(position as u32),
        );
        // Head-major cache: one run of `context` rows per KV head.
        let block = d.context * hd;
        if self.kv_dtype == KvDtype::Bf16 && !layer.keys_bf16.is_empty() {
            for (h, (k, v)) in keys.chunks_exact(hd).zip(values[..kw].chunks_exact(hd)).enumerate() {
                let at = h * block + position * hd;
                for (dst, &src) in layer.keys_bf16[at..at + hd].iter_mut().zip(k) {
                    *dst = f32_to_bf16(src);
                }
                for (dst, &src) in layer.values_bf16[at..at + hd].iter_mut().zip(v) {
                    *dst = f32_to_bf16(src);
                }
            }
            match &self.pool {
                Some(pool)
                    if position + 1 >= crate::PARALLEL_POSITIONS
                        || (d.kv_heads >= 4 && hd >= 128 && position + 1 >= 96) =>
                {
                    attend_bf16_on(
                        pool,
                        queries,
                        &layer.keys_bf16,
                        &layer.values_bf16,
                        position + 1,
                        &mut self.probabilities,
                        &mut self.attention,
                        d.kv_heads,
                        hd,
                    )
                }
                _ => attend_bf16(
                    queries,
                    &layer.keys_bf16,
                    &layer.values_bf16,
                    &mut self.probabilities[..=position],
                    &mut self.attention,
                    d.kv_heads,
                    hd,
                ),
            }
        } else {
            for (h, (k, v)) in keys.chunks_exact(hd).zip(values[..kw].chunks_exact(hd)).enumerate() {
                let at = h * block + position * hd;
                layer.keys[at..at + hd].copy_from_slice(k);
                layer.values[at..at + hd].copy_from_slice(v);
            }
            match &self.pool {
                Some(pool) if position + 1 >= crate::PARALLEL_POSITIONS => attend_on(
                    pool,
                    queries,
                    &layer.keys,
                    &layer.values,
                    position + 1,
                    &mut self.probabilities,
                    &mut self.attention,
                    d.kv_heads,
                    hd,
                    self.fast,
                ),
                _ => attend(
                    queries,
                    &layer.keys,
                    &layer.values,
                    &mut self.probabilities[..=position],
                    &mut self.attention,
                    d.kv_heads,
                    hd,
                    self.fast,
                ),
            }
        }
    }

    fn short_conv(&mut self, index: usize, position: usize) {
        let _g = Profiler::scope_host(
            self.profiler.as_deref(),
            HostOpKind::ShortConv,
            "short_conv",
            Some(index as u32),
            Some(position as u32),
        );
        let conv = self.layers[index].conv.as_mut().expect("convolution layer");
        conv.short_conv(position, &self.qkv, &mut self.attention[..self.dims.width]);
    }

    fn forward_mega(
        &mut self,
        position: usize,
        plan: Option<&PromptPlan>,
        vision_idx: Option<usize>,
        time: &mut Timing,
        head_mode: HeadMode,
    ) -> Result<Option<usize>> {
        let (w, q, n) = (self.dims.width, self.dims.query_width(), self.dims.qkv_width());
        let (hd, qw, kw) = (self.dims.head_dim, self.dims.query_width(), self.dims.kv_width());
        rms_mode(self.fast, &self.hidden, &self.norms[..w], &mut self.normalized, self.dims.epsilon);
        let mut scale = 0;
        self.linear(0, In::Normalized, Out::Qkv(n), &mut scale, time)?;
        let zero_copy = self.kv_dtype == KvDtype::Int8
            && !self.decode.split_mega
            && (!self.mega_host_bias || self.qkv_bias.is_empty())
            && self.spin_kv.is_some();
        let mut prev_direct_graph: Option<usize> = None;
        for i in 0..self.dims.layers {
            let last = i + 1 == self.dims.layers;
            let g_idx = self.decode.layers[i].first;
            let next_qkv = self.decode.layers[i].next_qkv;
            let from_mega = i != 0 && self.decode.layers[i - 1].next_qkv.is_none();
            // Fast path: zero-copy handoff directly from previous layer's DMA output to current layer's DMA input!
            if zero_copy && next_qkv.is_none() && (from_mega || (self.qkv_scales.is_empty() && self.qkv_bias.is_empty())) {
                let o_scale =
                    if self.mega_o_scales.is_empty() { &[][..] } else { &self.mega_o_scales[i * q..(i + 1) * q] };
                let row = &self.rotary[position * hd..(position + 1) * hd];
                let (cos, sin) = row.split_at(hd / 2);
                let prepared = if let Some(pg) = prev_direct_graph.take() {
                    if let (Some((prev_y, next_in)), Some(skv)) =
                        (active(&mut self.session)?.direct_handoff_f32_mut(pg, g_idx), self.spin_kv.as_mut())
                    {
                        let (in_q, in_rest) = next_in.split_at_mut(q);
                        skv.step_attend_rope_scaled_with_copy(
                            i,
                            position,
                            &prev_y[..qw],
                            &prev_y[qw..qw + kw],
                            &prev_y[qw + kw..n],
                            cos,
                            sin,
                            o_scale,
                            &mut in_q[..qw],
                            &prev_y[n..n + w],
                            &mut in_rest[..w],
                        );
                        true
                    } else {
                        false
                    }
                } else if let (Some(next_in), Some(skv)) =
                    (active(&mut self.session)?.direct_input_f32_mut(g_idx), self.spin_kv.as_mut())
                {
                    let qkv = &self.qkv[..n];
                    let (in_q, in_rest) = next_in.split_at_mut(q);
                    skv.step_attend_rope_scaled_with_copy(
                        i,
                        position,
                        &qkv[..qw],
                        &qkv[qw..qw + kw],
                        &qkv[qw + kw..n],
                        cos,
                        sin,
                        o_scale,
                        &mut in_q[..qw],
                        &self.hidden,
                        &mut in_rest[..w],
                    );
                    true
                } else {
                    false
                };
                if prepared {
                    let start = Instant::now();
                    let r = active(&mut self.session)?.submit_direct(g_idx)?;
                    let wall_ms = ms(start);
                    let fw_us = f64::from(r.inf_time);
                    time.runtime += wall_ms;
                    time.device += fw_us / 1000.0;
                    if let Some(p) = self.profiler.as_deref() {
                        let name = self.graph_names.get(g_idx).map_or("mega", String::as_str);
                        crate::record_single_exec(
                            p,
                            self.session.as_ref().and_then(Session::last_exec),
                            name,
                            None,
                            wall_ms * 1000.0,
                            fw_us,
                            self.cur_pos,
                        );
                    }
                    if last {
                        let y = active_ref(&self.session)?.direct_output_f32(g_idx).expect("direct out");
                        if self.decode.fused_head {
                            let vocab = self.dims.vocab;
                            return Ok(match head_mode {
                                HeadMode::None => None,
                                HeadMode::Logits => {
                                    self.logits[..vocab].copy_from_slice(&y[..vocab]);
                                    None
                                }
                                HeadMode::Argmax => Some(crate::kernels::argmax(&y[..vocab])),
                            });
                        }
                        self.normalized.copy_from_slice(&y[..w]);
                        return Ok(None);
                    }
                    prev_direct_graph = Some(g_idx);
                    continue;
                }
            }
            if let Some(pg) = prev_direct_graph.take()
                && let Some(y) = active_ref(&self.session)?.direct_output_f32(pg)
            {
                self.qkv[..n].copy_from_slice(&y[..n]);
                self.hidden.copy_from_slice(&y[n..n + w]);
            }
            self.attention_layer(i, position, from_mega);
            let o_scale = if self.mega_o_scales.is_empty() { &[][..] } else { &self.mega_o_scales[i * q..(i + 1) * q] };
            let start = Instant::now();
            let dev_us = if self.decode.split_mega {
                let (r0, r1, ()) = active(&mut self.session)?.run_f32_pair_chained(
                    g_idx,
                    g_idx + 1,
                    |dst| mega_input(dst, &self.attention[..q], o_scale, &self.hidden),
                    |y| {
                        if last {
                            self.normalized.copy_from_slice(&y[..w]);
                        } else {
                            self.qkv[..n].copy_from_slice(&y[..n]);
                            self.normalized.copy_from_slice(&y[n..n + w]);
                        }
                    },
                )?;
                let fw_us = f64::from(r0.inf_time) + f64::from(r1.inf_time);
                let wall_ms = ms(start);
                if let Some(p) = self.profiler.as_deref() {
                    let name = self.graph_names.get(g_idx).map_or("split_mega", String::as_str);
                    match self.session.as_ref().and_then(Session::last_exec) {
                        Some(dx_rt::ExecTiming::SerialBatch(_)) => {
                            crate::record_exec_timing(
                                p,
                                self.session.as_ref().and_then(Session::last_exec),
                                name,
                                None,
                                &self.graph_names,
                                name,
                                wall_ms * 1000.0,
                                fw_us,
                                self.cur_pos,
                            );
                        }
                        other => {
                            let (mut wb, mut rb, mut ib) = (0u64, 0u64, 0u64);
                            if let Ok(sess) = active_ref(&self.session) {
                                for idx in [g_idx, g_idx + 1] {
                                    if let Ok(m) = sess.model(idx) {
                                        wb = wb.saturating_add(u64::from(m.weight.size));
                                        rb = rb.saturating_add(u64::from(m.rmap.size));
                                        ib = ib
                                            .saturating_add(u64::from(m.input_bytes))
                                            .saturating_add(u64::from(m.output_bytes));
                                    }
                                }
                            }
                            let (start_us, exec_us, dev_fw) = match other {
                                Some(dx_rt::ExecTiming::Single(span)) => {
                                    (p.us_since_origin(span.start), span.dur_us, span.fw_us as f64)
                                }
                                _ => ((p.now_us() - wall_ms * 1000.0).max(0.0), wall_ms * 1000.0, fw_us),
                            };
                            p.record_npu_call_with_bytes(
                                name,
                                start_us,
                                exec_us,
                                dev_fw,
                                wb,
                                rb,
                                ib,
                                false,
                                2,
                                self.cur_pos,
                            );
                        }
                    }
                }
                time.runtime += wall_ms;
                time.device += fw_us / 1000.0;
                if !last {
                    std::mem::swap(&mut self.hidden, &mut self.normalized);
                }
                continue;
            } else {
                let vocab = self.dims.vocab;
                let fused = self.decode.fused_head;
                let mut fused_best = None;
                let (r, ()) = active(&mut self.session)?.run_f32_with(
                    g_idx,
                    |dst| mega_input(dst, &self.attention[..q], o_scale, &self.hidden),
                    |y| {
                        if last {
                            if fused {
                                match head_mode {
                                    HeadMode::None => {}
                                    HeadMode::Logits => self.logits[..vocab].copy_from_slice(&y[..vocab]),
                                    HeadMode::Argmax => fused_best = Some(crate::kernels::argmax(&y[..vocab])),
                                }
                            } else {
                                self.normalized.copy_from_slice(&y[..w]);
                            }
                        } else if next_qkv.is_some() {
                            self.normalized.copy_from_slice(&y[..w]);
                        } else {
                            self.qkv[..n].copy_from_slice(&y[..n]);
                            self.normalized.copy_from_slice(&y[n..n + w]);
                        }
                    },
                )?;
                let wall_ms = ms(start);
                let fw_us = f64::from(r.inf_time);
                if let Some(p) = self.profiler.as_deref() {
                    let name = self.graph_names.get(g_idx).map_or("mega", String::as_str);
                    crate::record_single_exec(
                        p,
                        self.session.as_ref().and_then(Session::last_exec),
                        name,
                        None,
                        wall_ms * 1000.0,
                        fw_us,
                        self.cur_pos,
                    );
                }
                if last && fused {
                    time.runtime += wall_ms;
                    time.device += fw_us / 1000.0;
                    return Ok(fused_best);
                }
                time.runtime += wall_ms;
                time.device += fw_us / 1000.0;
                fw_us
            };
            let _ = dev_us;
            if !last {
                std::mem::swap(&mut self.hidden, &mut self.normalized);
                if let Some(q_idx) = next_qkv {
                    self.apply_layer_deepstack(i, plan, position, vision_idx);
                    let next_norm = self.layers[i + 1].norm;
                    rms_mode(
                        self.fast,
                        &self.hidden,
                        &self.norms[next_norm..next_norm + w],
                        &mut self.normalized,
                        self.dims.epsilon,
                    );
                    self.linear(q_idx, In::Normalized, Out::Qkv(n), &mut scale, time)?;
                }
            }
        }
        Ok(None)
    }

    fn forward_hybrid_mega(
        &mut self,
        position: usize,
        time: &mut Timing,
        head_mode: HeadMode,
    ) -> Result<Option<usize>> {
        let (w, q, n) = (self.dims.width, self.dims.query_width(), self.dims.qkv_width());
        let n_pad = n.div_ceil(64) * 64;
        if !self.decode.chains.is_empty() {
            let vocab = self.dims.vocab;
            let vocab_pad = vocab.div_ceil(64) * 64;
            let n_chains = self.decode.chains.len();
            let mut attn_idx = 0usize;
            let mut fused_best = None;
            for chain_idx in 0..n_chains {
                let attn_layer = self.decode.chains[chain_idx].attn_layer;
                let next_rows = self.decode.chains[chain_idx].next_rows;
                if let Some(ai) = attn_layer {
                    self.attention_layer(ai, position, true);
                }
                let o_scale = if attn_layer.is_some() && !self.mega_o_scales.is_empty() {
                    &self.mega_o_scales[attn_idx * q..(attn_idx + 1) * q]
                } else {
                    &[][..]
                };
                let q_in = if attn_layer.is_some() { q } else { 0 };
                let next_pad = if next_rows > 0 { next_rows.div_ceil(64) * 64 } else { 0 };
                let convs = &self.decode.chains[chain_idx].conv_layers;
                let past_len = convs.len() * w;
                if self.conv_past.len() < past_len {
                    self.conv_past.resize(past_len, 0.0);
                }
                for (j, &cl) in convs.iter().enumerate() {
                    self.layers[cl]
                        .conv
                        .as_ref()
                        .expect("convolution layer")
                        .sum_past(position, &mut self.conv_past[j * w..(j + 1) * w]);
                }
                let fused_last = self.decode.fused_head && chain_idx + 1 == n_chains;
                let layers = &mut self.layers;
                let attention = &self.attention;
                let hidden = &self.hidden;
                let conv_past = &self.conv_past[..past_len];
                let normalized = &mut self.normalized;
                let qkv_buf = &mut self.qkv;
                let logits = &mut self.logits;
                let start = Instant::now();
                let (r, ()) = active(&mut self.session)?.run_f32_with(
                    chain_idx,
                    |dst| {
                        if attn_layer.is_some() {
                            mega_input(&mut dst[..q + w], &attention[..q], o_scale, hidden);
                        } else {
                            dst[..w].copy_from_slice(hidden);
                        }
                        if !conv_past.is_empty() {
                            dst[q_in + w..q_in + w + conv_past.len()].copy_from_slice(conv_past);
                        }
                    },
                    |y| {
                        if fused_last {
                            match head_mode {
                                HeadMode::None => {}
                                HeadMode::Logits => logits[..vocab].copy_from_slice(&y[..vocab]),
                                HeadMode::Argmax => fused_best = Some(crate::kernels::argmax(&y[..vocab])),
                            }
                            for (j, &cl) in convs.iter().enumerate() {
                                let base = vocab_pad + j * w;
                                layers[cl]
                                    .conv
                                    .as_mut()
                                    .expect("convolution layer")
                                    .push_slot(position, &y[base..base + w]);
                            }
                        } else {
                            if next_rows > 0 {
                                qkv_buf[..next_rows].copy_from_slice(&y[..next_rows]);
                            }
                            normalized.copy_from_slice(&y[next_pad..next_pad + w]);
                            for (j, &cl) in convs.iter().enumerate() {
                                let base = next_pad + (1 + j) * w;
                                layers[cl]
                                    .conv
                                    .as_mut()
                                    .expect("convolution layer")
                                    .push_slot(position, &y[base..base + w]);
                            }
                        }
                    },
                )?;
                let wall_ms = ms(start);
                let fw_us = f64::from(r.inf_time);
                time.runtime += wall_ms;
                time.device += fw_us / 1000.0;
                if let Some(p) = self.profiler.as_deref() {
                    let name = self.graph_names.get(chain_idx).map_or("chain", String::as_str);
                    crate::record_single_exec(
                        p,
                        self.session.as_ref().and_then(Session::last_exec),
                        name,
                        None,
                        wall_ms * 1000.0,
                        fw_us,
                        self.cur_pos,
                    );
                }
                if !fused_last {
                    std::mem::swap(&mut self.hidden, &mut self.normalized);
                }
                if attn_layer.is_some() {
                    attn_idx += 1;
                }
            }
            if !self.decode.fused_head {
                self.normalized.copy_from_slice(&self.hidden);
            }
            return Ok(fused_best);
        }
        let mut attn_idx = 0usize;
        for i in 0..self.dims.layers {
            let next_is_attn = i + 1 < self.dims.layers && !self.dims.convolution[i + 1];
            let graph = self.decode.layers[i].first;
            if self.dims.convolution[i] {
                let next_out = if next_is_attn { Some((&mut self.qkv[..n], n_pad)) } else { None };
                let conv = self.layers[i].conv.as_mut().expect("convolution layer");
                let prof = self.profiler.as_deref().map(|p| {
                    let name = self.graph_names.get(graph).map_or("conv_mega", String::as_str);
                    (p, name, self.cur_pos)
                });
                conv.run_mega(
                    active(&mut self.session)?,
                    graph,
                    position,
                    &self.hidden,
                    &mut self.normalized,
                    next_out,
                    time,
                    prof,
                )?;
                std::mem::swap(&mut self.hidden, &mut self.normalized);
            } else {
                self.attention_layer(i, position, true);
                let o_scale = if self.mega_o_scales.is_empty() {
                    &[][..]
                } else {
                    &self.mega_o_scales[attn_idx * q..(attn_idx + 1) * q]
                };
                let start = Instant::now();
                let (r, ()) = active(&mut self.session)?.run_f32_with(
                    graph,
                    |dst| mega_input(dst, &self.attention[..q], o_scale, &self.hidden),
                    |y| {
                        if next_is_attn {
                            self.qkv[..n].copy_from_slice(&y[..n]);
                            self.normalized.copy_from_slice(&y[n_pad..n_pad + w]);
                        } else {
                            self.normalized.copy_from_slice(&y[..w]);
                        }
                    },
                )?;
                let wall_ms = ms(start);
                let fw_us = f64::from(r.inf_time);
                time.runtime += wall_ms;
                time.device += fw_us / 1000.0;
                if let Some(p) = self.profiler.as_deref() {
                    let name = self.graph_names.get(graph).map_or("mega", String::as_str);
                    crate::record_single_exec(
                        p,
                        self.session.as_ref().and_then(Session::last_exec),
                        name,
                        None,
                        wall_ms * 1000.0,
                        fw_us,
                        self.cur_pos,
                    );
                }
                std::mem::swap(&mut self.hidden, &mut self.normalized);
                attn_idx += 1;
            }
        }
        self.normalized.copy_from_slice(&self.hidden);
        Ok(None)
    }

    fn forward_layer(&mut self, index: usize, position: usize, timing: &mut Timing) -> Result<()> {
        let (w, eps) = (self.dims.width, self.dims.epsilon);
        let LayerGraphs { first, shortconv, fused_ffn, next_qkv: _ } = self.decode.layers[index];
        let (norm, mut scale) = (self.layers[index].norm, self.layers[index].scale);
        {
            let _g = Profiler::scope_host(
                self.profiler.as_deref(),
                HostOpKind::RmsNorm,
                "rms_norm",
                Some(index as u32),
                Some(position as u32),
            );
            rms_mode(self.fast, &self.hidden, &self.norms[norm..norm + w], &mut self.normalized, eps);
        }
        let op_in = self.dims.operator_in(index);
        let op_out = self.dims.operator_out(index);
        let ffn = if shortconv {
            let conv = self.layers[index].conv.as_mut().expect("convolution layer");
            let prof = self.profiler.as_deref().map(|p| {
                let name = self.graph_names.get(first).map_or("shortconv", String::as_str);
                (p, name, self.cur_pos)
            });
            conv.run(
                active(&mut self.session)?,
                first,
                position,
                &self.normalized,
                &self.scales[scale..scale + w],
                |y| add_residual(&mut self.hidden, y),
                timing,
                prof,
            )?;
            scale += w + op_in + op_out + w;
            first + 1
        } else {
            self.linear(first, In::Normalized, Out::Qkv(op_in), &mut scale, timing)?;
            if self.dims.convolution[index] {
                self.short_conv(index, position);
            } else {
                self.attention_layer(index, position, false);
            }
            self.linear(first + 1, In::Attention(op_out), Out::Projected, &mut scale, timing)?;
            add_residual(&mut self.hidden, &self.projected);
            first + 2
        };
        {
            let _g = Profiler::scope_host(
                self.profiler.as_deref(),
                HostOpKind::RmsNorm,
                "rms_norm",
                Some(index as u32),
                Some(position as u32),
            );
            rms_mode(self.fast, &self.hidden, &self.norms[norm + w..norm + 2 * w], &mut self.normalized, eps);
        }
        if fused_ffn {
            let before_rt = timing.runtime;
            let before_dev = timing.device;
            run_fused_ffn(
                active(&mut self.session)?,
                ffn,
                &self.normalized,
                &self.scales[scale..scale + w],
                &mut self.projected,
                timing,
            )?;
            if let Some(p) = self.profiler.as_deref() {
                let name = self.graph_names.get(ffn).map_or("fused_ffn", String::as_str);
                crate::record_single_exec(
                    p,
                    self.session.as_ref().and_then(Session::last_exec),
                    name,
                    None,
                    (timing.runtime - before_rt) * 1000.0,
                    (timing.device - before_dev) * 1000.0,
                    self.cur_pos,
                );
            }
        } else {
            self.linear(ffn, In::Normalized, Out::GateUp, &mut scale, timing)?;
            {
                let _g = Profiler::scope_host(
                    self.profiler.as_deref(),
                    HostOpKind::SwiGlu,
                    "swiglu",
                    Some(index as u32),
                    Some(position as u32),
                );
                let (gate, up) = self.gate_up.split_at(self.dims.ffn);
                if self.fast { swiglu_lfm3(gate, up, &mut self.product) } else { swiglu(gate, up, &mut self.product) }
            }
            if let Some(o) = &self.outliers {
                let ffn_w = self.dims.ffn;
                {
                    let _g = Profiler::scope_host(
                        self.profiler.as_deref(),
                        HostOpKind::OutlierMatvec,
                        "outlier_k",
                        Some(index as u32),
                        Some(position as u32),
                    );
                    let (product, masked) = (&self.product, &mut self.scaled[..ffn_w]);
                    split_outliers(
                        product,
                        &self.scales[scale..scale + ffn_w],
                        o.k,
                        &o.weights,
                        index * ffn_w,
                        masked,
                        &mut self.extra,
                    );
                }
                self.linear(ffn + 1, In::Scaled(ffn_w), Out::Projected, &mut scale, timing)?;
                for (p, &e) in self.projected.iter_mut().zip(&self.extra) {
                    *p += e;
                }
            } else {
                self.linear(ffn + 1, In::Product, Out::Projected, &mut scale, timing)?;
            }
        }
        add_residual(&mut self.hidden, &self.projected);
        Ok(())
    }

    fn prefill_layer(&mut self, index: usize, first: usize, count: usize, timing: &mut Timing) -> Result<()> {
        let d = &self.dims;
        let (w, ffn, eps, fast) = (d.width, d.ffn, d.epsilon, self.fast);
        let op_in = d.operator_in(index);
        let op_out = d.operator_out(index);
        let max_op = d.qkv_width().max(if d.filter > 0 { 3 * w } else { 0 });
        let max_out = d.query_width().max(w);
        let (norm, mut scale) = (self.layers[index].norm, self.layers[index].scale);
        let pf_graph = self.prefill.first_graph + index * body_kinds(self.prefill.ffn2).len();

        // 1. Operator input projection: fuse RMSNorm(h) + scaled_absmax + DMA pack in one pass.
        {
            let session = active(&mut self.session)?;
            let pool = self.pool.as_ref();
            let gname = self.graph_names.get(pf_graph).map(String::as_str);
            let prof = self.profiler.as_deref();
            let p = &mut self.prefill;
            let scales = p.scales.as_deref().unwrap_or(&self.scales);
            let nw = &self.norms[norm..norm + w];
            let io = Rows { x: &p.h, xs: w, k: w, y: &mut p.op, ys: max_op, n: op_in };
            prefill_project_fused(
                session,
                pool,
                pf_graph,
                gname,
                prof,
                Some(first as u32),
                &scales[scale..scale + w + op_in],
                &mut p.gain,
                io,
                count,
                Some((nw, eps, fast)),
                false,
                timing,
            )?;
            scale += w + op_in;
        }
        // 2. Host sequence mixer: ShortConv (zero-copy) or Attention (parallel QK-norm/RoPE + SpinKv).
        if self.dims.convolution[index] {
            let _g = Profiler::scope_host(
                self.profiler.as_deref(),
                HostOpKind::ShortConv,
                "short_conv_prefill",
                Some(index as u32),
                Some(first as u32),
            );
            let conv = self.layers[index].conv.as_mut().expect("convolution layer");
            conv.prefill(first, count, &self.prefill.op, max_op, &mut self.prefill.attn, max_out);
        } else if self.kv_dtype == KvDtype::Int8 && self.spin_kv.is_some() {
            let _g = Profiler::scope_host(
                self.profiler.as_deref(),
                HostOpKind::Attention,
                "attention_prefill_int8",
                Some(index as u32),
                Some(first as u32),
            );
            let (hd, qw, kw) = (d.head_dim, d.query_width(), d.kv_width());
            let qkv_w = d.qkv_width();
            let qkv_undo =
                if self.qkv_scales.is_empty() { None } else { Some(&self.qkv_scales[3 * index..3 * index + 3]) };
            let qkv_bias =
                if self.qkv_bias.is_empty() { None } else { Some(&self.qkv_bias[index * qkv_w..(index + 1) * qkv_w]) };
            let qk_norm = d.qk_norm;
            let qk_norms = &self.norms[norm + 2 * w..];
            let rotary = &self.rotary;
            let prep_row = |(r, row): (usize, &mut [f32])| {
                let qkv = &mut row[..qkv_w];
                if let Some(undo) = qkv_undo {
                    let (q, rest) = qkv.split_at_mut(qw);
                    let (k, v) = rest.split_at_mut(kw);
                    for x in q {
                        *x /= undo[0];
                    }
                    for (k, v) in k.iter_mut().zip(v.iter_mut()) {
                        *k /= undo[1];
                        *v /= undo[2];
                    }
                }
                if let Some(bias) = qkv_bias {
                    for (x, &b) in qkv.iter_mut().zip(bias) {
                        *x += b;
                    }
                }
                let pos = first + r;
                let rot_row = &rotary[pos * hd..(pos + 1) * hd];
                let (cos, sin) = rot_row.split_at(hd / 2);
                let (queries, rest) = qkv.split_at_mut(qw);
                let (keys, _) = rest.split_at_mut(kw);
                for q in queries.chunks_exact_mut(hd) {
                    if qk_norm {
                        rms_in_place_fast(q, &qk_norms[..hd], eps);
                    }
                    rotate(q, cos, sin);
                }
                for k in keys.chunks_exact_mut(hd) {
                    if qk_norm {
                        rms_in_place_fast(k, &qk_norms[hd..2 * hd], eps);
                    }
                    rotate(k, cos, sin);
                }
            };
            let op_slice = &mut self.prefill.op[..count * max_op];
            match self.pool.as_ref() {
                Some(pool) if count > 1 => pool.install(|| {
                    op_slice.par_chunks_exact_mut(max_op).enumerate().for_each(prep_row);
                }),
                _ => op_slice.chunks_exact_mut(max_op).enumerate().for_each(prep_row),
            }
            let skv = self.spin_kv.as_mut().expect("spin_kv");
            for r in 0..count {
                let qkv = &self.prefill.op[r * max_op..r * max_op + qkv_w];
                let queries = &qkv[..qw];
                let keys = &qkv[qw..qw + kw];
                let values = &qkv[qw + kw..qkv_w];
                let out = &mut self.prefill.attn[r * max_out..r * max_out + qw];
                skv.step_attend(index, first + r, queries, keys, values, out);
            }
        } else {
            for r in 0..count {
                let pos = first + r;
                self.qkv[..op_in].copy_from_slice(&self.prefill.op[r * max_op..r * max_op + op_in]);
                self.attention_layer(index, pos, false);
                self.prefill.attn[r * max_out..r * max_out + op_out].copy_from_slice(&self.attention[..op_out]);
            }
        }
        // 3. Operator output projection: accumulate directly into `p.h` (`add_to_y = true`).
        {
            let session = active(&mut self.session)?;
            let pool = self.pool.as_ref();
            let gname = self.graph_names.get(pf_graph + 1).map(String::as_str);
            let prof = self.profiler.as_deref();
            let p = &mut self.prefill;
            let scales = p.scales.as_deref().unwrap_or(&self.scales);
            let io = Rows { x: &p.attn, xs: max_out, k: op_out, y: &mut p.h, ys: w, n: w };
            prefill_project_fused(
                session,
                pool,
                pf_graph + 1,
                gname,
                prof,
                Some(first as u32),
                &scales[scale..scale + op_out + w],
                &mut p.gain,
                io,
                count,
                None,
                true,
                timing,
            )?;
            scale += op_out + w;
        }
        // 4. FFN: if fused prefill_ffn2, fuse post-norm RMS + in_scale into DMA input and residual into p.h!
        if self.prefill.ffn2 {
            let session = active(&mut self.session)?;
            let pool = self.pool.as_ref();
            let gname = self.graph_names.get(pf_graph + 2).map(String::as_str);
            let prof = self.profiler.as_deref();
            let p = &mut self.prefill;
            let scales = p.scales.as_deref().unwrap_or(&self.scales);
            prefill_fused_ffn_rms(
                session,
                pool,
                pf_graph + 2,
                gname,
                prof,
                Some(first as u32),
                &self.norms[norm + w..norm + 2 * w],
                eps,
                fast,
                &scales[scale..scale + w],
                p.rows,
                &mut p.h,
                w,
                count,
                timing,
            )?;
            return Ok(());
        }
        // Non-fused prefill FFN fallback
        {
            let _g = Profiler::scope_host(
                self.profiler.as_deref(),
                HostOpKind::RmsNorm,
                "rms_norm_prefill",
                Some(index as u32),
                Some(first as u32),
            );
            let h = &self.prefill.h;
            let nw = &self.norms[norm + w..norm + 2 * w];
            each_row(self.pool.as_ref(), &mut self.prefill.n, w, count, |r, dst| {
                rms_mode(fast, &h[r * w..(r + 1) * w], nw, dst, eps);
                Ok(())
            })?;
        }
        {
            let session = active(&mut self.session)?;
            let pool = self.pool.as_ref();
            let gname = self.graph_names.get(pf_graph + 2).map(String::as_str);
            let prof = self.profiler.as_deref();
            let p = &mut self.prefill;
            let scales = p.scales.as_deref().unwrap_or(&self.scales);
            let io = Rows { x: &p.n, xs: w, k: w, y: &mut p.gu, ys: 2 * ffn, n: 2 * ffn };
            prefill_project(
                session,
                pool,
                pf_graph + 2,
                gname,
                prof,
                Some(first as u32),
                &scales[scale..scale + w + 2 * ffn],
                &mut p.gain,
                io,
                count,
                timing,
            )?;
            scale += w + 2 * ffn;
        }
        {
            let _g = Profiler::scope_host(
                self.profiler.as_deref(),
                HostOpKind::SwiGlu,
                "swiglu_prefill",
                Some(index as u32),
                Some(first as u32),
            );
            let gu = &self.prefill.gu;
            each_row(self.pool.as_ref(), &mut self.prefill.pr, ffn, count, |r, dst| {
                let (gate, up) = gu[r * 2 * ffn..(r + 1) * 2 * ffn].split_at(ffn);
                if fast {
                    swiglu_lfm3(gate, up, dst);
                } else {
                    swiglu(gate, up, dst);
                }
                Ok(())
            })?;
        }
        if let Some(o) = &self.outliers {
            let session = active(&mut self.session)?;
            let pool = self.pool.as_ref();
            let gname = self.graph_names.get(pf_graph + 3).map(String::as_str);
            let prof = self.profiler.as_deref();
            let p = &mut self.prefill;
            let scales = p.scales.as_deref().unwrap_or(&self.scales);
            let in_s = &scales[scale..scale + ffn];
            {
                let _g = Profiler::scope_host(
                    prof,
                    HostOpKind::OutlierMatvec,
                    "outlier_k_prefill",
                    Some(index as u32),
                    Some(first as u32),
                );
                for r in 0..count {
                    let (rf, rw) = (r * ffn..(r + 1) * ffn, r * w..(r + 1) * w);
                    split_outliers(
                        &p.pr[rf.clone()],
                        in_s,
                        o.k,
                        &o.weights,
                        index * ffn,
                        &mut p.masked[rf],
                        &mut p.extra[rw],
                    );
                }
            }
            let io = Rows { x: &p.masked, xs: ffn, k: ffn, y: &mut p.proj, ys: w, n: w };
            prefill_project(
                session,
                pool,
                pf_graph + 3,
                gname,
                prof,
                Some(first as u32),
                &scales[scale..scale + ffn + w],
                &mut p.gain,
                io,
                count,
                timing,
            )?;
            for (proj, &a) in p.proj[..count * w].iter_mut().zip(&p.extra[..count * w]) {
                *proj += a;
            }
        } else {
            let session = active(&mut self.session)?;
            let pool = self.pool.as_ref();
            let gname = self.graph_names.get(pf_graph + 3).map(String::as_str);
            let prof = self.profiler.as_deref();
            let p = &mut self.prefill;
            let scales = p.scales.as_deref().unwrap_or(&self.scales);
            let io = Rows { x: &p.pr, xs: ffn, k: ffn, y: &mut p.proj, ys: w, n: w };
            prefill_project(
                session,
                pool,
                pf_graph + 3,
                gname,
                prof,
                Some(first as u32),
                &scales[scale..scale + ffn + w],
                &mut p.gain,
                io,
                count,
                timing,
            )?;
        }
        {
            let h_all = &mut self.prefill.h[..count * w];
            let proj = &self.prefill.proj[..count * w];
            match self.pool.as_ref() {
                Some(pool) if count > 1 => pool.install(|| {
                    h_all.par_chunks_exact_mut(w).zip(proj.par_chunks_exact(w)).for_each(|(hr, pr)| {
                        for (h, &p) in hr.iter_mut().zip(pr) {
                            *h += p;
                        }
                    });
                }),
                _ => {
                    for (h, &p) in h_all.iter_mut().zip(proj) {
                        *h += p;
                    }
                }
            }
        }
        Ok(())
    }

    fn predict_hidden(&mut self, timing: &mut Timing) -> Result<()> {
        let w = self.dims.width;
        let final_norm = self.norms.len() - w;
        {
            let _g = Profiler::scope_host(
                self.profiler.as_deref(),
                HostOpKind::RmsNorm,
                "final_rms_norm",
                None,
                self.cur_pos,
            );
            rms_mode(self.fast, &self.hidden, &self.norms[final_norm..], &mut self.normalized, self.dims.epsilon);
        }
        self.predict_next(timing)
    }

    /// Consume final RMSNorm output, supplied by the host or the last Mega graph.
    fn predict_next(&mut self, timing: &mut Timing) -> Result<()> {
        let w = self.dims.width;
        let start = Instant::now();
        let body_device = timing.device;
        let head = self.head_offset;
        let shards = self.dims.head_shards();
        let shard_size = self.dims.shard;
        let has_scale = !self.head_scale.is_empty();
        if self.head_batched() {
            let gain = Cell::new(1.0f32);
            let normalized = &self.normalized[..w];
            let head_scale = &self.head_scale;
            let logits = &mut self.logits;
            let us = active(&mut self.session)?.run_shared_f32_with(
                head,
                shards,
                |dst| {
                    if has_scale {
                        gain.set(normalize(normalized, head_scale, dst));
                    } else {
                        dst.copy_from_slice(normalized);
                    }
                },
                |s, src| {
                    let off = s * shard_size;
                    let n = shard_size.min(logits.len() - off);
                    let g = gain.get();
                    if has_scale {
                        for (d, &v) in logits[off..off + n].iter_mut().zip(&src[..n]) {
                            *d = v * g;
                        }
                    } else {
                        logits[off..off + n].copy_from_slice(&src[..n]);
                    }
                },
            )?;
            timing.head_wall = ms(start);
            timing.head_device = us as f64 / 1000.0;
            timing.runtime += timing.head_wall;
            timing.device += timing.head_device;
            if let Some(p) = self.profiler.as_deref() {
                let fallback = self.graph_names.get(head).map_or("head", String::as_str);
                crate::record_exec_timing(
                    p,
                    self.session.as_ref().and_then(Session::last_exec),
                    "head_batch",
                    None,
                    &self.graph_names,
                    fallback,
                    timing.head_wall * 1000.0,
                    us as f64,
                    self.cur_pos,
                );
            }
            return Ok(());
        }
        let gain = if has_scale {
            normalize(&self.normalized, &self.head_scale, &mut self.scaled[..w])
        } else {
            self.scaled[..w].copy_from_slice(&self.normalized);
            1.0
        };
        let input = &self.scaled[..w];
        for (s, shard) in self.logits.chunks_mut(shard_size).enumerate() {
            let t = Instant::now();
            let (r, ()) = active(&mut self.session)?.run_f32_with(
                head + s,
                |dst| dst.copy_from_slice(input),
                |src| {
                    if has_scale {
                        for (d, &v) in shard.iter_mut().zip(src) {
                            *d = v * gain;
                        }
                    } else {
                        shard.copy_from_slice(&src[..shard.len()]);
                    }
                },
            )?;
            let wall_ms = ms(t);
            let fw_us = f64::from(r.inf_time);
            timing.runtime += wall_ms;
            timing.device += fw_us / 1000.0;
            if let Some(p) = self.profiler.as_deref() {
                let name = self.graph_names.get(head + s).map_or("head", String::as_str);
                crate::record_single_exec(
                    p,
                    self.session.as_ref().and_then(Session::last_exec),
                    name,
                    None,
                    wall_ms * 1000.0,
                    fw_us,
                    self.cur_pos,
                );
            }
        }
        timing.head_wall = ms(start);
        timing.head_device = timing.device - body_device;
        Ok(())
    }

    /// Greedy argmax over final RMSNorm output without copying or rescaling `self.logits`.
    fn predict_argmax(&mut self, timing: &mut Timing) -> Result<usize> {
        let w = self.dims.width;
        let start = Instant::now();
        let body_device = timing.device;
        let head = self.head_offset;
        let shards = self.dims.head_shards();
        let shard_size = self.dims.shard;
        let vocab = self.dims.vocab;
        let has_scale = !self.head_scale.is_empty();
        let (mut best_idx, mut best_val, mut first_nan) = (0usize, f32::NEG_INFINITY, false);
        if self.head_batched() {
            let gain = Cell::new(1.0f32);
            let normalized = &self.normalized[..w];
            let head_scale = &self.head_scale;
            let us = active(&mut self.session)?.run_shared_f32_with(
                head,
                shards,
                |dst| {
                    if has_scale {
                        gain.set(normalize(normalized, head_scale, dst));
                    } else {
                        dst.copy_from_slice(normalized);
                    }
                },
                |s, src| {
                    let off = s * shard_size;
                    let n = shard_size.min(vocab - off);
                    let (local_idx, local_val) =
                        crate::host_simd::shard_argmax_uniform_in_shard(&src[..n], gain.get(), s == 0);
                    if s == 0 && local_val.is_nan() {
                        first_nan = true;
                    } else if !first_nan && (s == 0 || best_val < local_val) {
                        best_val = local_val;
                        best_idx = off + local_idx;
                    }
                },
            )?;
            timing.head_wall = ms(start);
            timing.head_device = us as f64 / 1000.0;
            timing.runtime += timing.head_wall;
            timing.device += timing.head_device;
            if let Some(p) = self.profiler.as_deref() {
                let fallback = self.graph_names.get(head).map_or("head", String::as_str);
                crate::record_exec_timing(
                    p,
                    self.session.as_ref().and_then(Session::last_exec),
                    "head_batch",
                    None,
                    &self.graph_names,
                    fallback,
                    timing.head_wall * 1000.0,
                    us as f64,
                    self.cur_pos,
                );
            }
            return Ok(if first_nan { 0 } else { best_idx });
        }
        let gain = if has_scale {
            normalize(&self.normalized, &self.head_scale, &mut self.scaled[..w])
        } else {
            self.scaled[..w].copy_from_slice(&self.normalized);
            1.0
        };
        let input = &self.scaled[..w];
        for s in 0..shards {
            let off = s * shard_size;
            let n = shard_size.min(vocab - off);
            let t = Instant::now();
            let (r, (local_idx, local_val)) = active(&mut self.session)?.run_f32_with(
                head + s,
                |dst| dst.copy_from_slice(input),
                |src| crate::host_simd::shard_argmax_uniform_in_shard(&src[..n], gain, s == 0),
            )?;
            let wall_ms = ms(t);
            let fw_us = f64::from(r.inf_time);
            timing.runtime += wall_ms;
            timing.device += fw_us / 1000.0;
            if let Some(p) = self.profiler.as_deref() {
                let name = self.graph_names.get(head + s).map_or("head", String::as_str);
                crate::record_single_exec(
                    p,
                    self.session.as_ref().and_then(Session::last_exec),
                    name,
                    None,
                    wall_ms * 1000.0,
                    fw_us,
                    self.cur_pos,
                );
            }
            if s == 0 && local_val.is_nan() {
                first_nan = true;
            } else if !first_nan && (s == 0 || best_val < local_val) {
                best_val = local_val;
                best_idx = off + local_idx;
            }
        }
        timing.head_wall = ms(start);
        timing.head_device = timing.device - body_device;
        Ok(if first_nan { 0 } else { best_idx })
    }

    fn forward_loaded(&mut self, position: usize, predict: bool, timing: &mut Timing) -> Result<()> {
        self.forward_loaded_with_plan(position, None, None, predict, timing)
    }

    fn has_vision_deepstack(&self, vision_idx: Option<usize>) -> bool {
        let Some(vi) = vision_idx else { return false };
        let w = self.dims.width;
        self.deepstack.iter().any(|ds| (vi + 1) * w <= ds.len())
    }

    fn mega_supports_deepstack(&self, plan: Option<&PromptPlan>, position: usize, vision_idx: Option<usize>) -> bool {
        if self.decode.split_mega {
            return false;
        }
        if let Some(plan) = plan {
            for layer in 0..self.dims.layers {
                if plan.deepstack(position, layer).is_some()
                    && self.decode.layers.get(layer).and_then(|l| l.next_qkv).is_none()
                {
                    return false;
                }
            }
        }
        if let Some(vi) = vision_idx {
            let w = self.dims.width;
            for (layer, ds) in self.deepstack.iter().enumerate() {
                if (vi + 1) * w <= ds.len() && self.decode.layers.get(layer).and_then(|l| l.next_qkv).is_none() {
                    return false;
                }
            }
        }
        true
    }

    fn apply_layer_deepstack(
        &mut self,
        layer: usize,
        plan: Option<&PromptPlan>,
        position: usize,
        vision_idx: Option<usize>,
    ) {
        if let Some(ds) = plan.and_then(|p| p.deepstack(position, layer)) {
            for (h, &v) in self.hidden.iter_mut().zip(ds) {
                *h += v;
            }
        }
        if let Some(vi) = vision_idx
            && layer < self.deepstack.len()
        {
            let w = self.dims.width;
            let ds = &self.deepstack[layer];
            let off = vi * w;
            if off + w <= ds.len() {
                for (h, &v) in self.hidden.iter_mut().zip(&ds[off..off + w]) {
                    *h += v;
                }
            }
        }
    }

    fn load_token_hidden(&mut self, token: i64) -> Option<usize> {
        let w = self.dims.width;
        if self.vision_token == Some(token) && (self.vision_cursor + 1) * w <= self.vision_embeds.len() {
            let vi = self.vision_cursor;
            let off = vi * w;
            self.hidden.copy_from_slice(&self.vision_embeds[off..off + w]);
            self.vision_cursor += 1;
            Some(vi)
        } else {
            for (h, &bits) in self.hidden.iter_mut().zip(self.embedding.row(token as usize)) {
                *h = f16(bits);
            }
            None
        }
    }

    fn forward_loaded_with_plan(
        &mut self,
        position: usize,
        plan: Option<&PromptPlan>,
        vision_idx: Option<usize>,
        predict: bool,
        timing: &mut Timing,
    ) -> Result<()> {
        let has_plan_ds = plan.is_some_and(|p| p.has_deepstack_at(position));
        let has_vis_ds = self.has_vision_deepstack(vision_idx);
        let has_ds = has_plan_ds || has_vis_ds;
        if self.decode.hybrid_mega {
            if has_ds {
                return Err(Error::invalid(
                    "deepstack residuals require an active --prefill path when mega decode graphs are used",
                ));
            }
            let mode = if predict { HeadMode::Logits } else { HeadMode::None };
            self.forward_hybrid_mega(position, timing, mode)?;
            if predict && !self.decode.fused_head {
                self.predict_next(timing)?;
            }
        } else if self.decode.mega {
            if has_ds && !self.mega_supports_deepstack(plan, position, vision_idx) {
                return Err(Error::invalid(
                    "deepstack residuals require an active --prefill path when mega decode graphs are used",
                ));
            }
            let mode = if predict { HeadMode::Logits } else { HeadMode::None };
            self.forward_mega(position, plan, vision_idx, timing, mode)?;
            if predict && !self.decode.fused_head {
                self.predict_next(timing)?;
            }
        } else {
            for index in 0..self.dims.layers {
                self.forward_layer(index, position, timing)?;
                self.apply_layer_deepstack(index, plan, position, vision_idx);
            }
            if predict {
                self.predict_hidden(timing)?;
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum In {
    Normalized,
    Attention(usize),
    Product,
    Scaled(usize),
}

#[derive(Clone, Copy)]
enum Out {
    Qkv(usize),
    Projected,
    GateUp,
}

impl Engine for Decoder {
    fn context(&self) -> usize {
        self.dims.context
    }

    fn vocab(&self) -> usize {
        self.dims.vocab
    }

    fn width(&self) -> usize {
        self.dims.width
    }

    fn stop(&self, token: u32) -> bool {
        self.dims.eos.contains(&token)
    }

    fn output(&self) -> &[f32] {
        &self.logits[..self.dims.vocab]
    }

    fn residency(&self) -> Residency {
        self.session.as_ref().map_or_else(Residency::default, Session::residency)
    }

    fn post_load_weight_report(&self) -> Result<crate::SharedWeightReport> {
        self.session.as_ref().ok_or_else(|| Error::runtime("no device session"))?.post_load_weight_report()
    }

    fn verify_shared_weights(&mut self) -> Result<crate::SharedWeightReport> {
        active(&mut self.session)?.verify_shared_weights()
    }

    fn close_and_verify_shared_weights(&mut self) -> Result<crate::SharedWeightReport> {
        self.session.take().ok_or_else(|| Error::runtime("no device session"))?.close_and_verify_shared_weights()
    }

    fn kv_bytes(&self) -> u64 {
        let d = &self.dims;
        let elems = (d.layers - d.conv_layers()) * d.context * d.kv_width() * 2;
        let elem_bytes = match self.kv_dtype {
            KvDtype::Fp32 => 4,
            KvDtype::Bf16 => 2,
            KvDtype::Int8 => 1,
        };
        (elems * elem_bytes) as u64
    }

    fn head_shards(&self) -> usize {
        self.dims.head_shards()
    }

    fn head_batched(&self) -> bool {
        self.batch && self.residency().batch_capacity > 0
    }

    fn set_numerics(&mut self, numerics: Numerics) {
        self.set_fast_math(numerics == Numerics::Fast);
    }

    fn set_fast_math(&mut self, on: bool) {
        self.fast = on;
    }

    fn set_kv_dtype(&mut self, dtype: KvDtype) -> Result<()> {
        self.kv_dtype = dtype;
        let kv = self.dims.context * self.dims.kv_width();
        match dtype {
            KvDtype::Fp32 => {
                self.spin_kv = None;
                for layer in &mut self.layers {
                    if layer.conv.is_none() && kv > 0 && layer.keys.is_empty() {
                        layer.keys.resize(kv, 0.0);
                        layer.values.resize(kv, 0.0);
                    }
                    layer.keys_bf16 = Vec::new();
                    layer.values_bf16 = Vec::new();
                }
            }
            KvDtype::Bf16 => {
                self.spin_kv = None;
                for layer in &mut self.layers {
                    if layer.conv.is_none() && kv > 0 {
                        layer.keys = Vec::new();
                        layer.values = Vec::new();
                        if layer.keys_bf16.is_empty() {
                            layer.keys_bf16.resize(kv, 0);
                            layer.values_bf16.resize(kv, 0);
                        }
                    }
                }
            }
            KvDtype::Int8 => {
                let qk_norms = self.gather_qk_norms();
                let o_scales = self.gather_mega_o_scales();
                let d = &self.dims;
                let pool = SpinKvPool::new_with_scales(
                    &d.convolution,
                    d.context,
                    d.kv_heads,
                    d.heads,
                    d.head_dim,
                    self.threads,
                    qk_norms,
                    d.epsilon,
                    o_scales,
                );
                if pool.is_none() && d.layers > d.conv_layers() {
                    return Err(Error::invalid(
                        "--kv-dtype int8 requires attention head_dim to be a positive multiple of 4",
                    ));
                }
                self.spin_kv = pool;
                for layer in &mut self.layers {
                    if layer.conv.is_none() && kv > 0 {
                        layer.keys = Vec::new();
                        layer.values = Vec::new();
                        layer.keys_bf16 = Vec::new();
                        layer.values_bf16 = Vec::new();
                    }
                }
            }
        }
        Ok(())
    }

    fn kv_dtype(&self) -> KvDtype {
        self.kv_dtype
    }

    fn set_async_reap(&mut self, on: bool) {
        self.async_reap = on;
        if let Some(session) = self.session.as_mut() {
            session.set_async_reap(on);
        }
    }

    fn set_threads(&mut self, threads: usize) -> Result<()> {
        self.threads = threads.max(1);
        self.pool = crate::pool(threads)?;
        if self.kv_dtype == KvDtype::Int8 {
            let qk_norms = self.gather_qk_norms();
            let o_scales = self.gather_mega_o_scales();
            let d = &self.dims;
            self.spin_kv = SpinKvPool::new_with_scales(
                &d.convolution,
                d.context,
                d.kv_heads,
                d.heads,
                d.head_dim,
                self.threads,
                qk_norms,
                d.epsilon,
                o_scales,
            );
        }
        Ok(())
    }

    fn prefill_rows(&self) -> usize {
        self.prefill.rows
    }

    fn prefill(
        &mut self,
        tokens: &[i64],
        start: usize,
        predict_last: bool,
        timing: &mut Timing,
        on_row: Option<RowSink<'_>>,
    ) -> Result<()> {
        self.prefill_with_plan(tokens, &PromptPlan::empty(), start, predict_last, timing, on_row)
    }

    fn prefill_with_plan(
        &mut self,
        tokens: &[i64],
        plan: &PromptPlan,
        start: usize,
        predict_last: bool,
        timing: &mut Timing,
        mut on_row: Option<RowSink<'_>>,
    ) -> Result<()> {
        let rows = self.prefill.rows;
        let n = tokens.len();
        let w = self.dims.width;
        if rows == 0 {
            return Err(Error::runtime("batched prefill unavailable"));
        }
        if n == 0 || start + n > self.dims.context {
            return Err(Error::range("invalid prefill range"));
        }
        if self.decode_resident && !self.prefill_bank.is_empty() {
            self.swap_bank(false)?;
        }
        let plan_ref = (!plan.is_empty()).then_some(plan);
        for c0 in (0..n).step_by(rows) {
            let count = rows.min(n - c0);
            self.cur_pos = Some((start + c0) as u32);
            let mut chunk_vis: Vec<(usize, usize)> = Vec::new();
            {
                let _g = Profiler::scope_host(
                    self.profiler.as_deref(),
                    HostOpKind::Embed,
                    "embed_prefill",
                    None,
                    self.cur_pos,
                );
                for (r, &token) in tokens[c0..c0 + count].iter().enumerate() {
                    let dst = &mut self.prefill.h[r * w..(r + 1) * w];
                    if let Some(embed) = plan_ref.and_then(|pl| pl.embed(start + c0 + r)) {
                        dst.copy_from_slice(embed);
                    } else {
                        if token < 0 || token >= self.dims.vocab as i64 {
                            return Err(Error::range("invalid token"));
                        }
                        if self.vision_token == Some(token) && (self.vision_cursor + 1) * w <= self.vision_embeds.len()
                        {
                            let vis_idx = self.vision_cursor;
                            let off = vis_idx * w;
                            dst.copy_from_slice(&self.vision_embeds[off..off + w]);
                            if !self.deepstack.is_empty() {
                                chunk_vis.push((r, vis_idx));
                            }
                            self.vision_cursor += 1;
                        } else {
                            for (h, &bits) in dst.iter_mut().zip(self.embedding.row(token as usize)) {
                                *h = f16(bits);
                            }
                        }
                    }
                }
            }
            for i in 0..self.dims.layers {
                self.prefill_layer(i, start + c0, count, timing)?;
                if let Some(pl) = plan_ref.filter(|pl| pl.has_deepstack()) {
                    for r in 0..count {
                        if let Some(ds) = pl.deepstack(start + c0 + r, i) {
                            for (h, &v) in self.prefill.h[r * w..(r + 1) * w].iter_mut().zip(ds) {
                                *h += v;
                            }
                        }
                    }
                }
                if i < self.deepstack.len() && !chunk_vis.is_empty() {
                    let ds = &self.deepstack[i];
                    for &(r, vis_idx) in &chunk_vis {
                        let off = vis_idx * w;
                        if off + w <= ds.len() {
                            let h = &mut self.prefill.h[r * w..(r + 1) * w];
                            for (a, &b) in h.iter_mut().zip(&ds[off..off + w]) {
                                *a += b;
                            }
                        }
                    }
                }
            }
            if let Some(cb) = on_row.as_mut() {
                for r in 0..count {
                    self.hidden.copy_from_slice(&self.prefill.h[r * w..(r + 1) * w]);
                    self.predict_hidden(&mut Timing::default())?;
                    cb(c0 + r, self.output())?;
                }
            } else if predict_last && c0 + count == n {
                let last = count - 1;
                self.hidden.copy_from_slice(&self.prefill.h[last * w..(last + 1) * w]);
                self.predict_hidden(timing)?;
            }
        }
        Ok(())
    }

    fn after_prefill(&mut self) -> Result<()> {
        self.ensure_decode_bank()
    }

    fn set_profiler(&mut self, profiler: Option<Arc<Profiler>>) {
        self.profiler = profiler;
        self.sync_profiler_graphs();
    }

    fn set_vision_embeds(&mut self, token_id: i64, embeds: Vec<f32>) -> Result<()> {
        let w = self.dims.width;
        if embeds.is_empty() || !embeds.len().is_multiple_of(w) {
            return Err(Error::invalid(format!(
                "vision embeddings must be a non-empty multiple of {w}, got {}",
                embeds.len()
            )));
        }
        self.vision_token = Some(token_id);
        self.vision_embeds = embeds;
        self.vision_cursor = 0;
        Ok(())
    }

    fn reset_vision_cursor(&mut self) {
        self.vision_cursor = 0;
    }

    fn set_deepstack(&mut self, layers: Vec<Vec<f32>>) -> Result<()> {
        let w = self.dims.width;
        for (idx, v) in layers.iter().enumerate() {
            if v.is_empty() || !v.len().is_multiple_of(w) {
                return Err(Error::invalid(format!(
                    "deepstack[{idx}] length {} is not a positive multiple of width {w}",
                    v.len()
                )));
            }
        }
        self.deepstack = layers;
        Ok(())
    }

    fn set_mrope(&mut self, grid_thw: [usize; 3], section: [usize; 3]) -> Result<()> {
        if grid_thw.contains(&0) {
            return Err(Error::invalid("mrope grid dimensions must be positive"));
        }
        let half = self.dims.head_dim / 2;
        if section[0] + section[1] + section[2] > half {
            return Err(Error::invalid(format!("mrope section {:?} sum exceeds head_dim/2={half}", section)));
        }
        self.mrope = Some((grid_thw, section));
        Ok(())
    }

    fn prepare_prompt(&mut self, prompt: &[i64]) -> Result<()> {
        self.vision_cursor = 0;
        let Some((grid, section)) = self.mrope else {
            return Ok(());
        };
        let Some(vis_tok) = self.vision_token else {
            return Err(Error::invalid("--mrope-grid requires --image-token-id / --vis4"));
        };
        if self.rotary_base.is_empty() {
            self.rotary_base = self.rotary.clone();
        }
        build_interleaved_mrope_table(
            &self.rotary_base,
            &mut self.rotary,
            self.dims.head_dim,
            self.dims.context,
            prompt,
            vis_tok,
            grid,
            section,
        )
    }

    fn forward(&mut self, token: i64, position: i64, predict: bool, timing: &mut Timing) -> Result<()> {
        self.cur_pos = u32::try_from(position).ok();
        if !self.decode_resident {
            self.ensure_decode_bank()?;
        }
        if token < 0 || token >= self.dims.vocab as i64 || position < 0 || position >= self.dims.context as i64 {
            return Err(Error::range("input token or position exceeds model limits"));
        }
        let vision_idx = {
            let prof = self.profiler.clone();
            let _g = Profiler::scope_host(prof.as_deref(), HostOpKind::Embed, "embed", None, Some(position as u32));
            self.load_token_hidden(token)
        };
        self.forward_loaded_with_plan(position as usize, None, vision_idx, predict, timing)
    }

    fn forward_embed(&mut self, embed: &[f32], position: i64, predict: bool, timing: &mut Timing) -> Result<()> {
        self.cur_pos = u32::try_from(position).ok();
        if !self.decode_resident {
            self.ensure_decode_bank()?;
        }
        if embed.len() != self.dims.width || position < 0 || position >= self.dims.context as i64 {
            return Err(Error::range("input embedding width or position exceeds model limits"));
        }
        self.hidden.copy_from_slice(embed);
        self.forward_loaded(position as usize, predict, timing)
    }

    fn forward_embed_with_plan(
        &mut self,
        embed: &[f32],
        plan: &PromptPlan,
        position: i64,
        predict: bool,
        timing: &mut Timing,
    ) -> Result<()> {
        self.cur_pos = u32::try_from(position).ok();
        if !self.decode_resident {
            self.ensure_decode_bank()?;
        }
        if embed.len() != self.dims.width || position < 0 || position >= self.dims.context as i64 {
            return Err(Error::range("input embedding width or position exceeds model limits"));
        }
        self.hidden.copy_from_slice(embed);
        self.forward_loaded_with_plan(position as usize, Some(plan), None, predict, timing)
    }

    fn forward_greedy(&mut self, token: i64, position: i64, timing: &mut Timing) -> Result<usize> {
        self.forward_argmax(token, position, timing)
    }

    fn forward_argmax(&mut self, token: i64, position: i64, timing: &mut Timing) -> Result<usize> {
        self.cur_pos = u32::try_from(position).ok();
        if !self.decode_resident {
            self.ensure_decode_bank()?;
        }
        if token < 0 || token >= self.dims.vocab as i64 || position < 0 || position >= self.dims.context as i64 {
            return Err(Error::range("input token or position exceeds model limits"));
        }
        let vision_idx = {
            let prof = self.profiler.clone();
            let _g = Profiler::scope_host(prof.as_deref(), HostOpKind::Embed, "embed", None, Some(position as u32));
            self.load_token_hidden(token)
        };
        let position = position as usize;
        let has_ds = self.has_vision_deepstack(vision_idx);
        if self.decode.hybrid_mega {
            if has_ds {
                return Err(Error::invalid(
                    "deepstack residuals require an active --prefill path when mega decode graphs are used",
                ));
            }
            if let Some(best) = self.forward_hybrid_mega(position, timing, HeadMode::Argmax)? {
                Ok(best)
            } else {
                self.predict_argmax(timing)
            }
        } else if self.decode.mega {
            if has_ds && !self.mega_supports_deepstack(None, position, vision_idx) {
                return Err(Error::invalid(
                    "deepstack residuals require an active --prefill path when mega decode graphs are used",
                ));
            }
            if let Some(best) = self.forward_mega(position, None, vision_idx, timing, HeadMode::Argmax)? {
                Ok(best)
            } else {
                self.predict_argmax(timing)
            }
        } else {
            for index in 0..self.dims.layers {
                self.forward_layer(index, position, timing)?;
                self.apply_layer_deepstack(index, None, position, vision_idx);
            }
            let w = self.dims.width;
            let final_norm = self.norms.len() - w;
            {
                let _g = Profiler::scope_host(
                    self.profiler.as_deref(),
                    HostOpKind::RmsNorm,
                    "final_rms_norm",
                    None,
                    self.cur_pos,
                );
                rms_mode(self.fast, &self.hidden, &self.norms[final_norm..], &mut self.normalized, self.dims.epsilon);
            }
            self.predict_argmax(timing)
        }
    }
}

/// Recompose a 1D `[rotary_rows, head_dim]` `[cos, sin]` table into an interleaved 3D MRoPE
/// table for `prompt` (plus trailing 1D decode positions up to `ctx`), matching Qwen3-VL / Qwen3.5.
#[allow(clippy::too_many_arguments)]
fn build_interleaved_mrope_table(
    base: &[f32],
    out: &mut [f32],
    hd: usize,
    ctx: usize,
    prompt: &[i64],
    vis_tok: i64,
    grid: [usize; 3],
    section: [usize; 3],
) -> Result<()> {
    let half = hd / 2;
    let base_rows = base.len() / hd;
    let [gt, gh, gw] = grid;
    let vis_count = gt * gh * gw;
    let mut pos3 = Vec::with_capacity(ctx);
    let mut cur = 0usize;
    let mut idx = 0usize;
    while idx < prompt.len() {
        if prompt[idx] == vis_tok {
            let mut end = idx;
            while end < prompt.len() && prompt[end] == vis_tok {
                end += 1;
            }
            let run = end - idx;
            if run != vis_count {
                return Err(Error::invalid(format!(
                    "mrope image token run {run} != grid product {gt}*{gh}*{gw}={vis_count}"
                )));
            }
            for k in 0..vis_count {
                let ti = k / (gh * gw);
                let hi = (k / gw) % gh;
                let wi = k % gw;
                pos3.push([cur + ti, cur + hi, cur + wi]);
            }
            cur += gt.max(gh).max(gw);
            idx = end;
        } else {
            pos3.push([cur, cur, cur]);
            cur += 1;
            idx += 1;
        }
    }
    while pos3.len() < ctx {
        pos3.push([cur, cur, cur]);
        cur += 1;
    }
    let h_lim = section[1] * 3;
    let w_lim = section[2] * 3;
    for (row, &[pt, ph, pw]) in pos3.iter().take(ctx).enumerate() {
        let max_p = pt.max(ph).max(pw);
        if max_p >= base_rows {
            return Err(Error::range(format!("mrope position {max_p} exceeds rotary table rows {base_rows}")));
        }
        let dst = &mut out[row * hd..(row + 1) * hd];
        for j in 0..half {
            let p = if j % 3 == 1 && j < h_lim {
                ph
            } else if j % 3 == 2 && j < w_lim {
                pw
            } else {
                pt
            };
            dst[j] = base[p * hd + j];
            dst[half + j] = base[p * hd + half + j];
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn mrope_interleaved_recomposition_matches_qwen3vl() {
        let hd = 128;
        let half = hd / 2;
        let ctx = 240;
        let theta = 5_000_000.0f64;
        let mut base = vec![0.0f32; ctx * hd];
        for p in 0..ctx {
            for j in 0..half {
                let inv = 1.0 / theta.powf((2 * j) as f64 / hd as f64);
                let ang = (p as f64) * inv;
                base[p * hd + j] = ang.cos() as f32;
                base[p * hd + half + j] = ang.sin() as f32;
            }
        }
        // Prompt: 4 text tokens + 196 image tokens (1x14x14) + 5 text tokens
        let mut prompt = vec![1, 2, 3, 4];
        prompt.extend(std::iter::repeat_n(151_655, 196));
        prompt.extend([10, 11, 12, 13, 14]);
        let mut out = vec![0.0f32; ctx * hd];
        build_interleaved_mrope_table(&base, &mut out, hd, ctx, &prompt, 151_655, [1, 14, 14], [24, 20, 20]).unwrap();
        // Text token 2 -> (2, 2, 2)
        assert_eq!(&out[2 * hd..3 * hd], &base[2 * hd..3 * hd]);
        // Image token k = 3*14 + 7 = 49 (pos = 4 + 49 = 53): t=4, h=4+3=7, w=4+7=11
        let r = 53;
        assert_eq!(out[r * hd], base[4 * hd]); // j=0 -> T=4
        assert_eq!(out[r * hd + 1], base[7 * hd + 1]); // j=1 -> H=7
        assert_eq!(out[r * hd + 2], base[11 * hd + 2]); // j=2 -> W=11
        assert_eq!(out[r * hd + 58], base[7 * hd + 58]); // j=58 -> H=7 (< 60)
        assert_eq!(out[r * hd + 59], base[11 * hd + 59]); // j=59 -> W=11 (< 60)
        assert_eq!(out[r * hd + 60], base[4 * hd + 60]); // j=60 -> T=4 (>= 60)
        assert_eq!(out[r * hd + 63], base[4 * hd + 63]); // j=63 -> T=4
        // Post-image text token 0 (pos = 200): cur = 4 + 14 = 18 -> (18, 18, 18)
        assert_eq!(&out[200 * hd..201 * hd], &base[18 * hd..19 * hd]);
        // First decode token (pos = 205): cur = 18 + 5 = 23 -> (23, 23, 23)
        assert_eq!(&out[205 * hd..206 * hd], &base[23 * hd..24 * hd]);
    }

    use super::*;
    use crate::TestPack;
    use crate::test_dxnn::write_dxnn;
    use std::fs;

    #[test]
    fn wide_shards_are_independent_of_model_shape() {
        let p = TestPack::new("wide");
        for (width, count) in [(50688, 3), (25344, 6), (8192, 19)] {
            p.write("dims.txt", format!("28 1024 3072 16 8 128 151936 {width} 16 1 1e-6 1 42"));
            let d = Dimensions::load(&p.0, 16).unwrap();
            assert_eq!((d.shard, d.head_shards()), (width, count));
        }
        p.write("zoo.txt", "0 0");
        for (shard, ffn, valid) in [(65472, 32768, true), (65473, 32768, false), (1, 32769, false)] {
            p.write("dims.txt", format!("1 2048 {ffn} 16 4 128 128000 {shard} 16 1 1e-6 1 42"));
            assert_eq!(Dimensions::load(&p.0, 16).is_ok(), valid);
        }
    }

    fn tiny_pack(name: &str) -> (TestPack, Dimensions) {
        let p = TestPack::new(name);
        p.write("dims.txt", "3 64 384 2 1 64 151936 50688 16 1 1e-6 1 42");
        p.write("zoo.txt", "0 0 0 0");
        p.write("l00_mega.dxnn", []);
        let d = Dimensions::load(&p.0, 16).unwrap();
        (p, d)
    }

    #[test]
    fn mega_graph_order_and_head_offsets_in_both_banks() {
        let (p, d) = tiny_pack("mega-order");
        let decode = DecodePlan::build(&p.0, &d, true, true);
        assert_eq!(decode.head_offset, 1 + d.layers);
        let files = ["l00_qkv", "l00_mega", "l01_mega", "l02_mega", "head00", "head01", "head02"];
        assert_eq!(decode.paths, files.map(|s| p.0.join(format!("{s}.dxnn"))));
        for (i, layer) in decode.layers.iter().enumerate() {
            assert_eq!(layer.first, i + 1);
        }
        for ffn2 in [false, true] {
            let dir = TestPack::new(if ffn2 { "pf3" } else { "pf4" });
            for i in 0..d.layers {
                for op in body_kinds(ffn2) {
                    dir.write(&format!("l{i:02}_{op}.dxnn"), []);
                }
            }
            let pf = PrefillPlan::detect(&dir.0, &d);
            assert_eq!(pf.ffn2, ffn2);
            let pf_len = if ffn2 { 9 } else { 12 };
            assert_eq!(pf.paths.len(), pf_len);
            let mut combined = decode.paths.clone();
            combined.extend_from_slice(&pf.paths);
            assert_eq!(combined[decode.head_offset], p.0.join("head00.dxnn"));
            assert_eq!(combined[decode.paths.len()], dir.0.join("l00_qkv.dxnn"));
            let bank = decode.prefill_bank(pf.paths);
            assert_eq!(&bank[pf_len..], &decode.paths[1 + d.layers..]);
        }
        let plain = DecodePlan::build(&p.0, &d, false, true);
        assert_eq!(plain.head_offset, GRAPHS_PER_LAYER * d.layers);
    }

    #[test]
    fn mega_scale_tables_and_dma_input() {
        let (p, d) = tiny_pack("mega-scales");
        let decode = DecodePlan::build(&p.0, &d, true, true);
        let none = PrefillPlan::default();
        let mut pf = PrefillPlan { paths: vec![p.0.join("p00_qkv.dxnn")], ffn2: false };
        let write = |n: usize| p.write("balanced.f32", 2.0f32.to_le_bytes().repeat(n));
        let qkv = d.width + d.qkv_width();
        write(qkv);
        assert_eq!(balanced_scales(&p.0, &d, &decode, &none).unwrap().0, vec![2.0; qkv]);
        assert!(balanced_scales(&p.0, &d, &decode, &pf).is_err());
        write(d.scale_count(false));
        for plan in [&none, &pf] {
            let (scales, compact) = balanced_scales(&p.0, &d, &decode, plan).unwrap();
            assert!(!compact);
            assert_eq!(scales.len(), d.scale_count(false));
        }
        write(d.scale_count(true));
        assert!(balanced_scales(&p.0, &d, &decode, &pf).is_err());
        pf.ffn2 = true;
        assert!(balanced_scales(&p.0, &d, &decode, &pf).unwrap().1);
        write(qkv - 1);
        assert!(balanced_scales(&p.0, &d, &decode, &none).is_err());
        let mut dma = [0.0; 5];
        mega_input(&mut dma, &[4.0, -2.0, 6.0], &[], &[8.0, 9.0]);
        assert_eq!(dma, [4.0, -2.0, 6.0, 8.0, 9.0]);
        mega_input(&mut dma, &[4.0, -2.0, 6.0], &[2.0, 3.0, 0.5], &[8.0, 9.0]);
        assert_eq!(dma, [8.0, -6.0, 3.0, 8.0, 9.0]);
    }

    #[test]
    fn shortconv_is_per_layer_and_never_enables_mega() {
        let (p, mut d) = tiny_pack("hybrid");
        d.convolution = vec![true, false, true];
        d.filter = 3;
        p.write("l00_shortconv.dxnn", []);
        p.write("l01_shortconv.dxnn", []);
        p.write("l00_ffn2.dxnn", []);
        let plan = DecodePlan::build(&p.0, &d, true, true);
        assert!(!plan.mega);
        assert_eq!(plan.head_offset, 8);
        assert_eq!(plan.paths[0], p.0.join("l00_shortconv.dxnn"));
        assert_eq!(plan.paths[1], p.0.join("l00_ffn2.dxnn"));
        assert_eq!(plan.paths[plan.layers[1].first], p.0.join("l01_qkv.dxnn"));
        assert_eq!(plan.paths[plan.layers[2].first], p.0.join("l02_qkv.dxnn"));
        assert_eq!(DecodePlan::build(&p.0, &d, true, false).head_offset, 9);
    }

    #[test]
    fn fused_head_replaces_head_shards_in_decode_only() {
        let (p, d) = tiny_pack("fused-mega-head");
        p.write("l00_mega.dxnn", []);
        p.write("l02_mega_head.dxnn", []);
        let decode = DecodePlan::build(&p.0, &d, true, true);
        assert!(decode.mega);
        assert!(decode.fused_head);
        assert_eq!(decode.paths.len(), 1 + d.layers);
        assert_eq!(decode.head_offset, 1 + d.layers);
        assert_eq!(decode.paths.last().unwrap(), &p.0.join("l02_mega_head.dxnn"));
        let pf = decode.prefill_bank(vec![p.0.join("p00_qkv.dxnn")]);
        assert_eq!(pf.len(), 1 + d.head_shards());
        assert_eq!(pf[1], p.0.join("head00.dxnn"));

        let (pc, mut dc) = tiny_pack("fused-chain-head");
        dc.convolution = vec![true, false, true];
        dc.filter = 3;
        pc.write("chains.txt", b"chain00.dxnn - 0 0\nchain01.dxnn 1 0 2\n");
        pc.write("chain00.dxnn", []);
        pc.write("chain01.dxnn", []);
        pc.write("chain01_head.dxnn", []);
        let cdec = DecodePlan::build(&pc.0, &dc, true, true);
        assert!(cdec.fused_head);
        assert_eq!(cdec.paths, vec![pc.0.join("chain00.dxnn"), pc.0.join("chain01_head.dxnn")]);
        assert_eq!(cdec.head_offset, 2);
        let cpf = cdec.prefill_bank(vec![pc.0.join("p00_qkv.dxnn")]);
        assert_eq!(cpf.len(), 1 + dc.head_shards());
        assert_eq!(cpf[1], pc.0.join("head00.dxnn"));
    }

    /// Qwen3-1.7B's zoo dims: a 256-row RoPE table.
    fn zoo_pack(name: &str) -> TestPack {
        let p = TestPack::new(name);
        p.write("dims.txt", "28 2048 6144 16 8 128 151936 8192 256 1 1e-06 2 151645 151643");
        p.write("zoo.txt", format!("0{}", " 0".repeat(28)));
        p
    }

    /// Two attention layers, width 64, two 512-entry head shards.
    fn tiny_zoo_pack(name: &str) -> TestPack {
        let p = TestPack::new(name);
        p.write("dims.txt", "2 64 128 2 1 64 1000 512 16 0 1e-06 1 1");
        p.write("zoo.txt", "0 0 0");
        p
    }

    fn bank_pack(name: &str, layers: usize, head_shards: usize) -> (TestPack, Dimensions) {
        let p = TestPack::new(name);
        let vocab = head_shards * 16;
        p.write("dims.txt", format!("{layers} 16 16 1 1 16 {vocab} 16 16 0 1e-06 1 1"));
        p.write("zoo.txt", format!("0{}", " 0".repeat(layers)));
        let d = Dimensions::load(&p.0, 16).unwrap();
        p.write("embed_head.f16", vec![0; 2 * d.vocab * d.width]);
        let write_floats = |name, count| p.write(name, bytemuck::cast_slice::<f32, u8>(&vec![1.0; count]));
        write_floats("norms.f32", d.norm_count());
        write_floats("balanced.f32", d.scale_count(false));
        write_floats("rotary.f32", d.rotary_rows * d.head_dim);
        write_floats("head_scale.f32", d.width);

        let decode = graph_paths(&p.0, &d);
        let prefill = prefill_paths(&p.0, &d);
        let (decode, heads) = decode.split_at(layers * GRAPHS_PER_LAYER);
        let widths = [(d.width, d.qkv_width()), (d.query_width(), d.width), (d.width, 2 * d.ffn), (d.ffn, d.width)];
        for (rows, paths) in [(1, decode), (2, &prefill)] {
            for (index, (input, output)) in widths.into_iter().enumerate() {
                let mut layers = paths[index..].iter().step_by(GRAPHS_PER_LAYER);
                let first = layers.next().unwrap();
                write_dxnn(first, rows, input, output, &[index as u8], 960);
                for path in layers {
                    fs::hard_link(first, path).unwrap();
                }
            }
        }
        let (first, others) = heads.split_first().unwrap();
        write_dxnn(first, 1, d.width, d.shard, b"h", 960);
        for path in others {
            fs::hard_link(first, path).unwrap();
        }
        (p, d)
    }

    #[test]
    fn zoo_context_may_pass_the_rope_table() {
        let p = zoo_pack("context");
        for (context, ok) in [(256, true), (512, true), (4096, true), (4097, false), (0, false)] {
            assert_eq!(Dimensions::load(&p.0, context).is_ok(), ok, "context {context}");
        }
        let d = Dimensions::load(&p.0, 512).unwrap();
        assert_eq!((d.rotary_rows, d.context, d.head_shards(), d.scale_count(false)), (256, 512, 19, 28 * 32768));
        // Llama-style packs keep their fixed limits.
        let q = TestPack::new("qwen");
        q.write("dims.txt", "28 1024 3072 16 8 128 151936 8192 40960 1 1e-06 2 151645 151643");
        assert!(Dimensions::load(&q.0, 40960).is_ok());
        assert!(Dimensions::load(&q.0, 40961).is_err());
    }

    #[test]
    fn prefill_graph_order() {
        let p = tiny_zoo_pack("prefill-order");
        let d = Dimensions::load(&p.0, 16).unwrap();
        assert!(!has_prefill(&p.0));
        let names: Vec<String> =
            prefill_paths(&p.0, &d).iter().map(|f| f.file_name().unwrap().to_string_lossy().into_owned()).collect();
        let expected =
            ["p00_qkv", "p00_o", "p00_mlp_in", "p00_mlp_out", "p01_qkv", "p01_o", "p01_mlp_in", "p01_mlp_out"];
        assert_eq!(names, expected.map(|n| format!("{n}.dxnn")));
        p.write("p00_qkv.dxnn", []);
        assert!(has_prefill(&p.0));
        // A missing graph is reported before anything is parsed.
        let err = prefill_plan(&prefill_paths(&p.0, &d), &[], &d, Submission::Fast).unwrap_err();
        assert!(err.to_string().contains("p00_o.dxnn"), "{err}");
        // Decode graphs (four per layer, then the head shards) are unchanged.
        let decode = graph_paths(&p.0, &d);
        assert_eq!(decode.len(), 2 * GRAPHS_PER_LAYER + 2);
        assert!(decode[2 * GRAPHS_PER_LAYER].ends_with("head00.dxnn"));
        // A fused layer has one feed-forward graph; the others keep both projections.
        assert!(!fused_ffn(&p.0, &d));
        p.write("l01_ffn.dxnn", []);
        assert_eq!(fused_layers(&p.0, &d), [false, true]);
        let mixed_plan = DecodePlan::detect(&p.0, &d);
        assert!(!mixed_plan.ffn2);
        assert!(!mixed_plan.layers[0].fused_ffn);
        assert!(mixed_plan.layers[1].fused_ffn);
        let names: Vec<String> =
            mixed_plan.paths.iter().map(|f| f.file_name().unwrap().to_string_lossy().into_owned()).collect();
        let expected =
            ["l00_qkv", "l00_o", "l00_mlp_in", "l00_mlp_out", "l01_qkv", "l01_o", "l01_ffn", "head00", "head01"];
        assert_eq!(names, expected.map(|n| format!("{n}.dxnn")));
        p.write("l00_ffn.dxnn", []);
        assert!(DecodePlan::detect(&p.0, &d).ffn2);
    }

    #[test]
    fn prefill_scale_table() {
        let p = tiny_zoo_pack("prefill-scales");
        let d = Dimensions::load(&p.0, 16).unwrap();
        assert!(prefill_scales(&p.0, &d, false).unwrap().is_none());
        let table: Vec<f32> = (0..d.scale_count(false)).map(|i| 1.0 + i as f32).collect();
        p.write("balanced_prefill.f32", bytemuck::cast_slice::<f32, u8>(&table));
        assert_eq!(prefill_scales(&p.0, &d, false).unwrap(), Some(table.clone()));
        p.write("balanced_prefill.f32", bytemuck::cast_slice::<f32, u8>(&table[1..]));
        assert!(prefill_scales(&p.0, &d, false).is_err());
        let mut zero = table;
        zero[7] = 0.0;
        p.write("balanced_prefill.f32", bytemuck::cast_slice::<f32, u8>(&zero));
        assert!(prefill_scales(&p.0, &d, false).is_err());
    }

    #[test]
    fn co_residency_estimate() {
        let page = dx_uapi::PAGE;
        let memory = SessionMemory {
            graph_bytes: CO_RESIDENT_LIMIT.next_multiple_of(page) - 3 * page,
            io_bytes: page,
            shared_weight_bytes: 2 * page,
        };
        assert!(co_resident(memory));
        assert!(!co_resident(SessionMemory { io_bytes: 2 * page, ..memory }));
    }

    #[test]
    fn abi4_batch_window_affects_co_residency_decision() {
        let p = TestPack::new("abi4-coresident");
        // Put the combined graph footprint just below CO_RESIDENT_LIMIT - 1 MiB so an old
        // 1 MiB window cap would keep it co-resident, while the ABI 4 batch window (1,310,720 B)
        // pushes it over CO_RESIDENT_LIMIT and forces separate banks.
        let page = dx_uapi::PAGE;
        let target = CO_RESIDENT_LIMIT - (CO_RESIDENT_LIMIT % page);
        let large_command = ((target - u64::from(dx_uapi::FAST_MAX_MAPPING) - 5 * page) / 960 * 960) as u32;
        let paths = [p.0.join("g0.dxnn"), p.0.join("g1.dxnn")];
        write_dxnn(&paths[0], 4096, 16, 32, b"a", large_command);
        write_dxnn(&paths[1], 4096, 16, 32, b"b", 960);
        let plan = SessionPlan::open(&paths).unwrap();
        let combined = plan.memory_for(Submission::Combined, &[], None).unwrap();
        let auto = plan.memory_for(Submission::Automatic, &[], None).unwrap();
        assert!(co_resident(combined));
        assert!(combined.graph_bytes + u64::from(dx_uapi::FAST_MAX_MAPPING) <= CO_RESIDENT_LIMIT);
        assert_eq!(auto.io_bytes, 1_310_720);
        assert!(!co_resident(auto));
    }

    #[test]
    fn fast_prefill_separates_banks_above_the_plan_limit() {
        let (p, d) = bank_pack("split-bank", 128, 1);
        let decode = graph_paths(&p.0, &d);
        let prefill = prefill_paths(&p.0, &d);
        let (plan, rows, bank) = prefill_plan(&prefill, &decode, &d, Submission::Fast).unwrap();
        assert_eq!((prefill.len() + decode.len(), decode.len(), bank.len()), (1025, 513, 513));
        assert_eq!(&bank[..prefill.len()], prefill.as_slice());
        assert_eq!(bank.last(), decode.last());
        assert_eq!(plan.models().len(), bank.len());
        assert_eq!(rows, 2);
        let share = std::env::var("DX_NO_WEIGHT_SHARE").as_deref() != Ok("1");
        assert_eq!(plan.memory().shared_weight_bytes > 0, share);
        drop(plan);

        #[cfg(target_os = "macos")]
        {
            let error = Decoder::with_prefill(&p.0, &p.0, Some(&p.0), 16, Submission::Fast, 0, false).unwrap_err();
            assert!(error.to_string().contains("the DX-M1 driver requires Linux"), "{error}");
        }
    }

    #[test]
    fn fast_prefill_keeps_a_combined_bank_at_the_plan_limit() {
        let (p, d) = bank_pack("combined-bank", 127, 8);
        let decode = graph_paths(&p.0, &d);
        let prefill = prefill_paths(&p.0, &d);
        let (plan, rows, bank) = prefill_plan(&prefill, &decode, &d, Submission::Fast).unwrap();
        assert_eq!(plan.models().len(), dx_uapi::FAST_MAX_PLANS as usize);
        assert_eq!(rows, 2);
        assert!(bank.is_empty());
    }

    #[test]
    fn fast_prefill_rejects_an_oversized_individual_bank() {
        let (p, d) = bank_pack("oversized-bank", 128, 513);
        let prefill = prefill_paths(&p.0, &d);
        let decode = graph_paths(&p.0, &d);
        let check_limit = |decode| {
            let error = prefill_plan(&prefill, decode, &d, Submission::Fast).unwrap_err();
            assert_eq!(error.to_string(), "graph set exceeds the execution ABI 3 plan limit");
        };
        assert_eq!(decode.len(), 1025);
        check_limit(&decode);

        let head = &decode[prefill.len()];
        for layer in 0..d.layers {
            fs::hard_link(head, p.0.join(format!("l{layer:02}_ffn.dxnn"))).unwrap();
        }
        let decode = graph_paths(&p.0, &d);
        assert_eq!((decode.len(), prefill.len() + d.head_shards()), (897, 1025));
        check_limit(&decode);
    }

    /// A `[cos | sin]` table of `rows` rows for inverse frequencies `inverse` (computed in f64).
    fn rope_rows(inverse: &[f64], rows: usize) -> Vec<f32> {
        let mut table = Vec::new();
        for position in 0..rows {
            let angles = inverse.iter().map(|&f| position as f64 * f);
            table.extend(angles.clone().map(|a| a.cos() as f32));
            table.extend(angles.map(|a| a.sin() as f32));
        }
        table
    }

    #[test]
    fn rope_extension_follows_the_table() {
        let p = TestPack::new("rope");
        p.write("dims.txt", "2 128 128 2 1 64 1000 512 256 0 1e-06 1 1");
        p.write("zoo.txt", "0 0 0");
        let d = Dimensions::load(&p.0, 512).unwrap();
        let base = |theta: f64| -> Vec<f64> { (0..32).map(|j| theta.powf(-(2 * j) as f64 / 64.0)).collect() };
        // Llama-3 scaling (factor 32, low 1, high 4, original context 8192) on base 5e5.
        let llama: Vec<f64> = base(500_000.0)
            .into_iter()
            .map(|f| {
                let wavelength = std::f64::consts::TAU / f;
                let (low, high) = (8192.0 / 1.0, 8192.0 / 4.0);
                if wavelength < high {
                    f
                } else if wavelength > low {
                    f / 32.0
                } else {
                    let smooth = (8192.0 / wavelength - 1.0) / (4.0 - 1.0);
                    (1.0 - smooth) * f / 32.0 + smooth * f
                }
            })
            .collect();
        for inverse in [llama, base(5_000_000.0)] {
            let found = extension_frequencies(&rope_rows(&inverse, 256), &d);
            for (&f, &want) in found.iter().zip(&inverse) {
                assert!((f64::from(f) - want).abs() <= 1e-6 * want, "{f} vs {want}");
            }
        }
        // A table built from theta 1e6 keeps the exact theta frequencies.
        let theta: Vec<f32> = (0..32).map(|j| 1.0 / 1_000_000f32.powf((2 * j) as f32 / 64.0)).collect();
        assert_eq!(extension_frequencies(&rope_rows(&base(1_000_000.0), 256), &d), theta);
    }

    #[test]
    fn shortconv_rows_match_the_channel_loop() {
        let (width, filter) = (37, 3);
        let value = |i: usize| ((i * 7919 % 1009) as f32 - 504.0) / 97.0;
        let filters: Vec<f32> = (0..2 * width * filter).map(|i| value(i + 5)).collect();
        let taps = tap_major(&filters, width, filter);
        assert_eq!(taps[(filter - 1) * width + 2], filters[2 * filter + filter - 1]);
        let kernel = &filters[width * filter..];
        let (mut ring, mut ring_ref) = (vec![0.0f32; width * filter], vec![0.0f32; width * filter]);
        let mut out = vec![0.0f32; width];
        for position in 0..7 {
            let input: Vec<f32> = (0..3 * width).map(|i| value(i * 3 + position * 11)).collect();
            short_conv_row(&mut ring, &taps[width * filter..], &input, &mut out, position);
            // The per-channel loop of the original implementation.
            let slot = position % filter * width;
            for i in 0..width {
                ring_ref[slot + i] = input[i] * input[2 * width + i];
            }
            for (i, &o) in out.iter().enumerate() {
                let mut sum = 0.0f32;
                for t in (position + 1).saturating_sub(filter)..=position {
                    sum += ring_ref[t % filter * width + i] * kernel[i * filter + t + filter - 1 - position];
                }
                assert_eq!(o.to_bits(), (input[width + i] * sum).to_bits(), "position {position} channel {i}");
            }
        }
    }

    #[test]
    fn shortconv_pack_load_does_not_double_transpose() {
        for filter in [3usize, 4usize] {
            let (p, mut d) = tiny_pack(&format!("shortconv-load-f{filter}"));
            d.width = 37;
            d.layers = 3;
            d.convolution = vec![true, false, true];
            d.filter = filter;
            let value = |i: usize| ((i * 7919 % 1009) as f32 - 504.0) / 97.0;
            let filters: Vec<f32> = (0..d.conv_layers() * d.width * d.filter).map(|i| value(i + 5)).collect();
            let raw_bytes: Vec<u8> = filters.iter().flat_map(|x| x.to_le_bytes()).collect();
            p.write("short_conv.f32", &raw_bytes);

            let loaded = load_conv_filters(&p.0, &d).unwrap();
            assert_eq!(loaded, filters);
            let mut layers = build_layers(&d, &loaded, false);
            assert!(layers[0].conv.is_some());
            assert!(layers[1].conv.is_none());
            assert!(layers[2].conv.is_some());

            let mut layers_chain = build_layers(&d, &loaded, false);
            // Verify both conv layers (including the second conv layer past an attention layer)
            // match the legacy tap_major + short_conv_row and per-channel loop bit-for-bit,
            // covering both unfused ShortConv::short_conv and chain/mega sum_past + push_slot.
            let ref_taps = tap_major(&filters, d.width, d.filter);
            for (conv_ord, layer_idx) in [(0usize, 0usize), (1usize, 2usize)] {
                let kernel_ref = &filters[conv_ord * d.width * d.filter..(conv_ord + 1) * d.width * d.filter];
                let taps_ref = &ref_taps[conv_ord * d.width * d.filter..(conv_ord + 1) * d.width * d.filter];
                let mut ring_ref = vec![0.0f32; d.width * d.filter];
                let mut out_ref = vec![0.0f32; d.width];
                let mut out_actual = vec![0.0f32; d.width];
                let chain_conv = layers_chain[layer_idx].conv.as_mut().unwrap();
                let mut s_past = vec![0.0f32; d.width];
                let mut bx = vec![0.0f32; d.width];
                let conv = layers[layer_idx].conv.as_mut().unwrap();
                assert_eq!(conv.kernel_t(), taps_ref, "double-transpose or layout mismatch at layer {layer_idx}");

                for position in 0..(2 * d.filter + 3) {
                    let input: Vec<f32> = (0..3 * d.width).map(|i| value(i * 3 + position * 11 + conv_ord)).collect();
                    short_conv_row(&mut ring_ref, taps_ref, &input, &mut out_ref, position);
                    conv.short_conv(position, &input, &mut out_actual);
                    for i in 0..d.width {
                        assert_eq!(
                            out_actual[i].to_bits(),
                            out_ref[i].to_bits(),
                            "unfused mismatch filter={filter} layer={layer_idx} pos={position} ch={i}"
                        );
                    }

                    // Also verify chain/mega sum_past + push_slot produces bit-exact output.
                    chain_conv.sum_past(position, &mut s_past);
                    for i in 0..d.width {
                        bx[i] = input[i] * input[2 * d.width + i];
                        let last_tap = kernel_ref[i * d.filter + d.filter - 1];
                        let y = input[d.width + i] * (s_past[i] + bx[i] * last_tap);
                        assert_eq!(
                            y.to_bits(),
                            out_ref[i].to_bits(),
                            "chain sum_past mismatch filter={filter} layer={layer_idx} pos={position} ch={i}"
                        );
                    }
                    chain_conv.push_slot(position, &bx);
                }
            }
        }
    }

    #[test]
    fn outlier_files() {
        let p = TestPack::new("outliers");
        p.write("k.txt", "8\n");
        assert_eq!(outlier_count(&p.0.join("k.txt")).unwrap(), 8);
        for bad in ["", "17", "-1", "8 8", "eight", "1.5"] {
            p.write("k.txt", bad);
            assert!(outlier_count(&p.0.join("k.txt")).is_err(), "{bad:?}");
        }
        assert!(outlier_count(&p.0.join("missing.txt")).is_err());
        // No outlier_k.txt, or k = 0: no outliers and no down_wt.bf16 needed.
        let z = tiny_zoo_pack("outliers-zoo");
        let d = Dimensions::load(&z.0, 16).unwrap();
        assert!(load_outliers(&z.0, &d).unwrap().is_none());
        z.write("outlier_k.txt", "0");
        assert!(load_outliers(&z.0, &d).unwrap().is_none());
        z.write("outlier_k.txt", "8");
        assert!(load_outliers(&z.0, &d).is_err());
        z.write("down_wt.bf16", vec![0u8; d.layers * d.ffn * d.width * 2 - 2]);
        assert!(load_outliers(&z.0, &d).is_err());
        z.write("down_wt.bf16", vec![0u8; d.layers * d.ffn * d.width * 2]);
        assert_eq!(load_outliers(&z.0, &d).unwrap().map(|o| o.k), Some(8));
    }

    #[test]
    fn outliers_leave_the_int8_input() {
        let p = TestPack::new("split");
        // 2 layers x 4 inputs, width 2: row r = [r + 1, -(r + 1)] in BF16 (exact small integers).
        let rows: Vec<u8> = (0..8u16)
            .flat_map(|r| {
                let v = (r + 1) as f32;
                [v, -v].map(|x| (x.to_bits() >> 16) as u16)
            })
            .flat_map(u16::to_le_bytes)
            .collect();
        p.write("w.bf16", rows);
        let weights = Table16::open(&p.0.join("w.bf16"), 8, 2).unwrap();
        let (x, scale) = ([1.0f32, -3.0, 2.0, 0.0], [1.0f32, 1.0, 2.0, 5.0]);
        let (mut masked, mut extra) = ([9.0f32; 4], [9.0f32; 2]);
        // |x * s| = 1, 3, 4, 0: the two largest are inputs 2 then 1 (layer 1: rows 6 and 5).
        split_outliers(&x, &scale, 2, &weights, 4, &mut masked, &mut extra);
        assert_eq!(masked, [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(extra, [2.0 * 7.0 + -3.0 * 6.0, -(2.0 * 7.0) + 3.0 * 6.0]);
        // A zero product is never taken, and k = 0 copies the input.
        split_outliers(&x, &scale, 4, &weights, 0, &mut masked, &mut extra);
        assert_eq!(masked, [0.0, 0.0, 0.0, 0.0]);
        split_outliers(&x, &scale, 0, &weights, 0, &mut masked, &mut extra);
        assert_eq!((masked, extra), (x, [0.0, 0.0]));
        // Ties keep the lower index.
        split_outliers(&[2.0, 2.0, 1.0, 1.0], &[1.0; 4], 1, &weights, 0, &mut masked, &mut extra);
        assert_eq!(masked, [0.0, 2.0, 1.0, 1.0]);
    }

    #[test]
    fn legacy_greedy_and_forward_enforce_deepstack_residuals() {
        let (p, mut d) = tiny_pack("legacy-ds-greedy");
        d.layers = 3;
        d.width = 4;
        d.vocab = 8;
        d.context = 8;
        d.convolution = vec![false; 3];
        p.write("emb.f16", vec![0u8; d.vocab * d.width * 2]);
        let make_decoder = |mega: bool, hybrid_mega: bool| -> Decoder {
            Decoder {
                dims: d.clone(),
                decode: DecodePlan {
                    paths: Vec::new(),
                    layers: vec![LayerGraphs { first: 0, shortconv: false, fused_ffn: false, next_qkv: None }; d.layers],
                    head_offset: 0,
                    ffn2: false,
                    mega,
                    split_mega: false,
                    hybrid_mega,
                    fused_head: false,
                    head_paths: Vec::new(),
                    chains: Vec::new(),
                },
                mega_o_scales: Vec::new(),
                mega_host_bias: false,
                embedding: Table16::open(&p.0.join("emb.f16"), d.vocab, d.width).unwrap(),
                norms: vec![1.0; d.norm_count()],
                qkv_scales: vec![1.0; d.layers * 3],
                scales: vec![1.0; d.scale_count(false)],
                rotary: vec![0.0; d.context * d.head_dim],
                qkv_bias: Vec::new(),
                head_scale: Vec::new(),
                outliers: None,
                extra: Vec::new(),
                layers: build_layers(&d, &[], false),
                hidden: vec![0.0; d.width],
                normalized: vec![0.0; d.width],
                qkv: vec![0.0; d.qkv_width()],
                attention: vec![0.0; d.query_width()],
                projected: vec![0.0; d.width],
                probabilities: vec![0.0; d.context],
                scaled: vec![0.0; d.width],
                gate_up: Vec::new(),
                product: Vec::new(),
                logits: vec![0.0; d.vocab],
                session: None,
                prefill_bank: Vec::new(),
                device: DeviceOptions { submission: Submission::Automatic, spin_us: 0, verify_shared_weights: false },
                decode_resident: true,
                head_offset: 0,
                prefill: PrefillBufs::default(),
                batch: false,
                fast: false,
                kv_dtype: KvDtype::Fp32,
                async_reap: false,
                pool: None,
                spin_kv: None,
                threads: 1,
                vision_token: None,
                vision_embeds: Vec::new(),
                vision_cursor: 0,
                deepstack: Vec::new(),
                mrope: None,
                rotary_base: Vec::new(),
                conv_past: Vec::new(),
                profiler: None,
                graph_names: Vec::new(),
                cur_pos: None,
            }
        };

        // 1. Both mega and hybrid_mega must reject legacy --deepstack in BOTH greedy (T=0) and forward (T>0).
        for (mega, hybrid_mega) in [(true, false), (false, true)] {
            let mut dec = make_decoder(mega, hybrid_mega);
            dec.set_vision_embeds(5, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
            dec.set_deepstack(vec![vec![0.75; 4], vec![1.25; 4], vec![2.0; 4]]).unwrap();

            let err_greedy = dec.forward_greedy(5, 1, &mut Timing::default()).unwrap_err();
            assert!(
                err_greedy.to_string().contains("deepstack residuals require an active --prefill path"),
                "greedy mega={mega} hybrid={hybrid_mega}: {err_greedy}"
            );

            dec.reset_vision_cursor();
            let err_fwd = dec.forward(5, 1, true, &mut Timing::default()).unwrap_err();
            assert!(
                err_fwd.to_string().contains("deepstack residuals require an active --prefill path"),
                "forward mega={mega} hybrid={hybrid_mega}: {err_fwd}"
            );

            // Non-vision text token does not trigger the DeepStack error.
            let err_text = dec.forward_greedy(1, 0, &mut Timing::default()).unwrap_err();
            assert!(
                !err_text.to_string().contains("deepstack"),
                "text token should not hit deepstack error: {err_text}"
            );
        }

        // 2. Layer-wise path loads vision row and applies all 3 legacy DeepStack layers identically.
        let mut dec = make_decoder(false, false);
        dec.set_vision_embeds(5, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        dec.set_deepstack(vec![vec![0.75; 4], vec![1.25; 4], vec![2.0; 4]]).unwrap();
        let vi = dec.load_token_hidden(5);
        assert_eq!(vi, Some(0));
        assert!(dec.has_vision_deepstack(vi));
        for layer in 0..3 {
            dec.apply_layer_deepstack(layer, None, 1, vi);
        }
        assert_eq!(dec.hidden, vec![5.0, 6.0, 7.0, 8.0]);

        // 3. Split-mega DeepStack admission: layers with `next_qkv` allow DeepStack; missing boundary rejects.
        let mut split_dec = make_decoder(true, false);
        split_dec.decode.layers[0].next_qkv = Some(2);
        split_dec.decode.layers[1].next_qkv = Some(4);
        split_dec.set_vision_embeds(5, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        split_dec.set_deepstack(vec![vec![0.5; 4], vec![0.25; 4]]).unwrap();
        assert!(split_dec.mega_supports_deepstack(None, 1, Some(0)));
        // Adding a 3rd DeepStack tensor targeting layer 2 (which has next_qkv=None) must be rejected.
        split_dec.set_deepstack(vec![vec![0.5; 4], vec![0.25; 4], vec![0.1; 4]]).unwrap();
        assert!(!split_dec.mega_supports_deepstack(None, 1, Some(0)));
        let err_split = split_dec.forward_greedy(5, 1, &mut Timing::default()).unwrap_err();
        assert!(err_split.to_string().contains("deepstack residuals require an active --prefill path"));
    }

    #[test]
    fn decode_plan_and_balanced_scales_support_deepstack_boundary_mega() {
        let (p, mut d) = tiny_pack("deepstack-mega-plan");
        d.layers = 5;
        d.width = 4;
        d.heads = 2;
        d.kv_heads = 1;
        d.head_dim = 2;
        d.vocab = 8;
        d.shard = 4;
        d.convolution = vec![false; 5];
        let qkv_w = d.qkv_width();
        let mega_in = d.query_width() + d.width;
        let mega_full_out = qkv_w + d.width;
        for i in 0..4 {
            write_dxnn(&p.0.join(format!("l{i:02}_qkv.dxnn")), 1, d.width, qkv_w, b"q", 960);
        }
        // Layers 0..=2 are DeepStack-boundary (--no-final-norm, output = d.width);
        // layer 3 is a fused mega (output = qkv + width), even if l04_qkv.dxnn also exists on disk!
        for i in 0..3 {
            write_dxnn(&p.0.join(format!("l{i:02}_mega.dxnn")), 1, mega_in, d.width, b"m", 960);
        }
        write_dxnn(&p.0.join("l03_mega.dxnn"), 1, mega_in, mega_full_out, b"m", 960);
        write_dxnn(&p.0.join("l04_qkv.dxnn"), 1, d.width, qkv_w, b"q", 960);
        write_dxnn(&p.0.join("l04_mega.dxnn"), 1, mega_in, d.width, b"m", 960);
        write_dxnn(&p.0.join("head00.dxnn"), 1, d.width, d.shard, b"h", 960);
        write_dxnn(&p.0.join("head01.dxnn"), 1, d.width, d.shard, b"h", 960);

        let plan = DecodePlan::build(&p.0, &d, true, true);
        assert!(plan.mega && !plan.split_mega && !plan.hybrid_mega);
        assert_eq!(plan.layers[0].next_qkv, Some(2));
        assert_eq!(plan.layers[1].next_qkv, Some(4));
        assert_eq!(plan.layers[2].next_qkv, Some(6));
        // l03_mega outputs qkv + width, so l04_qkv.dxnn must NOT be added as next_qkv.
        assert_eq!(plan.layers[3].next_qkv, None);
        assert_eq!(plan.layers[4].next_qkv, None);
        assert_eq!(plan.head_offset, 9);
        assert_eq!(plan.paths.len(), 11);

        let qkv = d.width + qkv_w;
        let bytes: Vec<u8> = vec![1.0f32; 4 * qkv].into_iter().flat_map(f32::to_le_bytes).collect();
        p.write("balanced.f32", bytes);
        let (scales, compact) = balanced_scales(&p.0, &d, &plan, &PrefillPlan::default()).unwrap();
        assert!(!compact);
        assert_eq!(scales.len(), 4 * qkv);

        // Full-table / --prefill scales with standalone next_qkv must be rejected explicitly.
        let full_bytes: Vec<u8> = vec![1.0f32; d.scale_count(false)].into_iter().flat_map(f32::to_le_bytes).collect();
        p.write("balanced.f32", full_bytes);
        let pf = PrefillPlan { paths: vec![p.0.join("l00_qkv.dxnn")], ffn2: false };
        assert!(balanced_scales(&p.0, &d, &plan, &pf).is_err());
        assert!(balanced_scales(&p.0, &d, &plan, &PrefillPlan::default()).is_err());
    }
}
