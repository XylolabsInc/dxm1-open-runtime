<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Runtime reference

Reference manual for [runtime/README.md](../runtime/README.md): pack layouts, host math, shared-weight checks, profiler spans, C/Python/Rust examples, SmolVLA flags, and C++ 3.0 parity.

## Pack layouts

| Family | Files |
| --- | --- |
| LFM3 (`--lfm3`) | `layout.txt`, `embed.bf16`, `host.f32`, `scales.f32`, `tokenizer.json`, `chat_template.jinja`, `graphs/*.dxnn` (18 shared-input head shards). Optional: `lXX_down` (`x0`/`x1`), `lXX_downA`/`lXX_downB` host-summed pairs, `pXX_{operator_in,operator_out,gate_up,down}` prefill, fused `lXX_ffn` (replaces `gate_up`+`down`), fused `lXX_conv` (replaces `operator_in`+`operator_out`, host keeps 6 prior `B*x` rows; fused disables pairs). Prefill tiles `pXX_KIND_tT_J` (`J = 0..T-1`) batch across 3 cores and may take INT8 `FORMATTED` input behind a CPU `Cast`; `pXX_ffn_tT_J` + `pffn_manifest.json` (`inv_x`, `k`) run two-plane fused prefill FFN. Optional `prefill_scales.f32`. |
| SmolLM2 / Qwen3 | `dims.txt`, `embed_head.f16`, `norms.f32`, `qkv_scales.f32`, `balanced.f32`, `rotary.f32`, `tokenizer.json`, `lNN_{qkv,o,mlp_in,mlp_out}.dxnn`, `headNN.dxnn`. Optional fused graphs: per-layer `lNN_ffn.dxnn` (`DENSE_NO_FUSED=1` disables), `lNN_shortconv.dxnn` (`DX_NO_SHORTCONV=1` disables), `lNN_mega.dxnn`/`lNN_conv_mega.dxnn` (`DX_NO_MEGA=1` disables; `DX_MEGA_HOST_BIAS=1` applies host `qkv_bias.f32`), `chains.txt` (`DX_NO_CHAIN=1` disables), and fused LM head (`DX_NO_FUSED_HEAD=1` disables). |
| `zoo.txt` packs | As above without `qkv_scales.f32`, plus `zoo.txt` (ShortConv width and layer kinds) and `head_scale.f32`; `qkv_bias.f32` (Qwen2.5), `short_conv.f32` (LFM2.5). Llama-3.2 and MiniCPM5 extrapolate `rotary.f32` frequencies up to `--ctx 4096`. |
| Dense extras | `outlier_k.txt` (`k <= 16`) + `down_wt.bf16`: top-`k` scaled `mlp_out` channels zeroed on NPU and added on host in decode/prefill (skipped in fused `lNN_ffn`). `balanced_prefill.f32` overrides `pXX` scales. Last prefill row runs decode head + `head_scale.f32`. |

## Host math

Every reduction accumulates 16 lanes in index order (tail in lane 0, summed from lane 0); dense decoders fuse FMA in RoPE, value sums, and dot tails. This matches `cpp-runtime-3.0.0` built with `-DDX_OPEN_NATIVE=ON` on GCC 15.2 / Zen 5 (AVX-512) bit for bit on any CPU (glibc libm reference; musl libm can differ in last bits). KV caches are head-major.

- `--fast-math`: fused tree-reduced host sums and polynomial `exp` (LFM3: f32 norms); faster, differs from exact builds by rounding (about 1e-5 relative). Leaves the KV cache in FP32 by default.
- `--kv-dtype fp32|bf16|int8`: host KV-cache precision for dense (`dx_open_llm`) and VLM (`dx_open_vlm`: Gemma-4 and Qwen3-VL only; Qwen3.5 and Nemotron-H reject non-`fp32`) decoders (default `fp32`). `bf16` and `int8` are experimental opt-in modes pending full-vocabulary KL verification against FP32 on DX-M1. `--lfm3` supports `fp32` only (other values return an error).
- `--async-reap`: opt-in ABI 4 adaptive async submit+reap supported in `dx_open_llm`, `dx_open_vlm`, and `dx_open_tts`.
- `--trace` / `--continuation-only` / `--ref-topk DIR`: normal runs write `<stem>.tokens` and `<stem>.csv` (`host_cpu_ms` sums CPU time across all process threads via `CLOCK_PROCESS_CPUTIME_ID`, including spin workers). `--trace` writes teacher-forced `<stem>.logits.f32` when `--ref-topk` is not set; with `--ref-topk DIR`, it scores against `DIR/<stem>.lp16` (FP16 log-softmax) + `DIR/<stem>.arg` (i32 argmax) and writes `<stem>.stats` (rows, KL sum, top-1, NLL sum) instead of `<stem>.logits.f32`. With `--prefill`, CSV writes one `first` row for the prompt; with `--prefill --trace --continuation-only`, only the prompt runs through prefill and the continuation is teacher-forced through decode graphs (without `--continuation-only`, a batched `--trace` prefills every row).
- `--threads N`: parallelizes attention heads (`>= 64` live positions dense, `>= 4` LFM3) and `--prefill` scaling, SwiGLU, INT8 quant, FFN slice sums, and LFM3 mixers; bit-exact.

LFM3 default (S2 numerics): f64 non-fused norms, f32 4-head GQA with 8 fused score lanes, 8-wide Cephes `exp` in softmax/SwiGLU (`--compat-3.0` restores 3.0 f64 attention + libm SwiGLU; C `dx_llm_set_numerics`, Python `Llm(..., numerics="compat-3.0")`).

LFM3 env vars: `LFM3_NO_PREFILL=1`, `LFM3_NO_PAIR=1`, `LFM3_NO_FUSED=1`, `LFM3_NO_FUSED_CONV=1`, `LFM3_NO_SHORTCONV=1`, `LFM3_NO_MEGA=1`, `LFM3_NO_CHAIN=1`, `LFM3_SHORTCONV_POST_NORM=1` (apply host post-op RMSNorm to fused ShortConv outputs), `LFM3_PF_TILE_SPEC` (default `operator_in:2,gate_up:3,down:2,ffn:3`), `LFM3_TILE_SPEC` (off by default: INT8 decode is DRAM-bound), `LFM3_NO_TILES=1`, `LFM3_PF_FFN_SERIAL=1`, `LFM3_PREFILL_SCALES`.

## Weight sharing

Weight sharing assumes each graph writes only to its declared I/O and activation arena; the runtime forwards graph commands to firmware without inspecting write addresses. `--verify-shared-weights` (`DX_VERIFY_SHARED_WEIGHTS=1`) uses `READ_MEM` to report shared regions, payload bytes, matches, and mismatches in `dx_open_llm` and `dx_open_vlm`.

Because a mapped execution window takes exclusive use of the device and blocks `READ_MEM`, the fast path verifies after upload before mapping and again on a fresh device fd after closing the session (sessions without a mapped window also check after each prompt). Any mismatch exits with an error. Checks validate bytes at those checkpoints only; set `DX_NO_WEIGHT_SHARE=1` to allocate separate weight regions per graph.

## Profiler traces

`--profile TRACE.json` exports Chrome Trace / Perfetto JSON (`M`/`X`/`C` events). When profiling is omitted, the runtime performs no profiler clock calls and no timing-state writes (ordinary wall/device timing for CSV output still runs):

- Single-op `EXEC_SYNC` / `EXEC_BATCH`: timestamps and durations are captured strictly at driver ioctl boundaries (excluding host fill/read and completion parsing), separating NPU firmware duration (`fw_us`) and driver/IRQ ioctl gap.
- `--async-reap`: `EXEC_SUBMIT` and `EXEC_WAIT` export as two separate spans at their measured timestamps without a fabricated `npu_fw` start slice. Firmware duration and traffic metadata attach once to `EXEC_WAIT`; their sum gives aggregate ioctl duration, `wall_bw_gbs` divides by the elapsed `EXEC_SUBMIT` start to `EXEC_WAIT` end interval, and the async driver/IRQ gap reports `n/a`.
- Concurrent `EXEC_BATCH`: exports wall spans with summed member work (`fw_work_us`, gap `n/a`); serial fallbacks emit individual single-op spans.
- Counters and metadata: `temp_c`, `lpddr5_mib`, `tpot_ms`, and `tok_per_sec`. `metadata.model` defaults to `"dense"` or `"lfm3"` without copying `--pack` paths; pass `--profile-label` (`[A-Za-z0-9_-]`) to override, and `--peak-bw-gbs` to enable `% peak` reporting.

## C API

```c
#include <stdio.h>
#include "dx_open.h"

int run_heads(const float *input, size_t input_len, float *output, size_t output_len) {
  const char *graphs[] = {"head00.dxnn", "head01.dxnn"};
  DxSession *s = dx_session_open(graphs, 2, DX_SUBMISSION_AUTOMATIC, 250);
  if (!s) {
    fprintf(stderr, "%s\n", dx_last_error());
    return 1;
  }
  uint64_t firmware_us = 0;
  DxStatus st = dx_session_run_shared_f32(s, 0, 2, input, input_len, output, output_len, &firmware_us);
  if (st != DX_STATUS_OK) {
    fprintf(stderr, "%s\n", dx_last_error());
    dx_session_close(s);
    return 1;
  }
  dx_session_close(s);
  return 0;
}
```

Also exposes `DxRuntime` and `DxLlm` (`dx_llm_generate`, `dx_llm_forward`, `dx_llm_logits`, `dx_llm_set_numerics`). Panics return `DX_STATUS_INTERNAL` or null. Link `-ldx_open` (or `libdx_open.a -lm`). Smoke test: [`smoke.c`](../runtime/crates/dx-capi/tests/c/smoke.c).

## Python API

```python
import dx_open, numpy as np

rt = dx_open.Runtime("yolo11n.dxnn")
out = rt.run({"images": np.fromfile("inputs/images_0.bin", np.uint8)})
head8 = np.frombuffer(out["head8"], "<f4")

llm = dx_open.Llm("model/runtime", "model/build/baseline", ctx=1024)
ids = llm.generate(prompt_ids, max_new=32)
```

Also exposes `dx_open.Session` (`run_f32`, `run_shared_f32`), `device_info()`, `driver_capabilities()`, `inspect(path)`, and `dma_test()`.

## Rust API

```rust
let mut s = dx_rt::Session::new(&["l00_qkv.dxnn"], dx_rt::Submission::Automatic, dx_rt::DEFAULT_SPIN_US)?;
let r = s.run_f32(0, &input, &mut output)?;
```

Examples: [`bench_shared.rs`](../runtime/crates/dx-rt/examples/bench_shared.rs), [`dispatch_bench.rs`](../runtime/crates/dx-rt/examples/dispatch_bench.rs) (`cargo run --release --manifest-path runtime/Cargo.toml --example dispatch_bench -- --spin-us 2000 graph.dxnn...`).

## SmolVLA details

- Each `DXVLAOB1` `.obs` file holds native-size RGB camera frames, prompt token IDs, raw joint state, and optional initial noise ([`observation.rs`](../runtime/crates/dx-llm/src/vla/observation.rs)). Output: `NAME.actions.f32` (50 actions in dataset units), `NAME.run.txt`, and `NAME.timings.csv`.
- `twoplane.txt` (one op name per line) runs those projections twice, on the INT8 input and its residual, and sums the results.
- `token_embed.bf16` (vocabulary x prefix width, BF16), when present, replaces the FP32 `token_embed` table, which `host.f32` then leaves empty.
- Graphs re-emitted by `dxcc vla-row` take `FORMATTED` INT8 rows encoded on host with each graph's input constants (`rmap_info.vla_input`); a two-plane graph accepts coarse and residual planes in one call. FP32-input graphs in the same directory keep working and the runtime selects the input format per graph.
- `--score REF_DIR` reads `REF_DIR/score.json` (`cases`, `first_k` in `1..=50`, finite per-dimension `tolerances`) and, for every listed `<case>`, requires paired `<case>.actions.f32` and `<case>.run.txt` (`DXVLARUN1` fingerprint and run identity) in three directories: `REF_DIR` (FP32 reference), `REF_DIR/rtn4` (RTN4 baseline), and the `--out` candidate directory. All three must share identical observation, noise, and step identity; scoring passes when candidate mean normalized L2 is `<=` the RTN4 baseline and successful cases are `>=` baseline.
- `--host-fp32 FILE` runs every projection in host FP32; `--vision-profile` writes per-kernel vision timings; `--stop-file PATH` halts cleanly between observations.
- x86-64 builds without AVX2 and FMA refuse to run unless `--allow-generic-build` or `DX_ALLOW_GENERIC_BUILD=1` is passed.

## Parity with 3.0

Compared against `cpp-runtime-3.0.0` (`-DDX_OPEN_NATIVE=ON`, GCC 15.2) on AMD Ryzen 5 9600X (6C/12T), AMD B850, 64 GB (2x32 GB) DDR5-5200, 2 TB NVMe SSD (PCIe 5.0 x4, 32 GT/s), Ubuntu 26.04.1 LTS (Linux 7.0.0-48-generic), DEEPX DX-M1 (4 GB, PCIe 3.0 x4, 8 GT/s), FW 2.7.6, `dxm1-open 3.0.0`, `3.1.0`, and `3.2.2`:

- Vision/openpilot (ResNet-50, MobileNetV2, YOLO11n, both openpilot models): byte-identical over 5 to 40 frames; frame times within ~2% noise.
- Dense LLMs (SmolLM2-135M, Qwen3-0.6B, Qwen2.5-0.5B/1.5B, Llama-3.2-1B, MiniCPM5-1B, LFM2.5-1.2B) and LFM3-1.7B `--compat-3.0`: byte-identical teacher-forced logits, 128 greedy tokens, and seeded sampling.
- LFM3-1.7B default (S2 numerics): byte-identical to the S2 LFM3 runtime across decode, `--prefill` (including 128-row), fused `lXX_ffn`, 1/4 threads, and `target-cpu=native`.
- `dx_open_vlm` (`17cf5df`, `dxm1-open 3.2.2`): logits and greedy tokens matched C++ `dx_open_vlm` (`cpp-runtime-3.2.2`, GCC 15.2 `-O3 -march=native -fopenmp`, Zen 5) on Qwen3.5-0.8B (decode and `--prefill`), Qwen3-VL-2B text (with/without `--outliers`), and Gemma-4-E2B.

Paired timing on `dxm1-open 3.2.2` (alternated in one exclusive device session, 128 prompt / 128 decode tokens; C++ ref = 3.0 for SmolLM2/Qwen3, S2 runtime for LFM3):

| Measurement | C++ reference | Rust |
| --- | ---: | ---: |
| SmolLM2-135M TPOT | 12.03 ms | 11.74 ms |
| Qwen3-0.6B TPOT | 27.35 ms | 27.11 ms |
| Qwen3-0.6B TPOT, Rust with `--threads 4` | 28.03 ms | 26.30 ms |
| LFM3-1.7B S2 TPOT | 53.56 ms | 53.55 ms |
| LFM3-1.7B S2 TTFT (`--prefill`) | 423.5 ms | 422.1 ms |

On Ryzen 5 9600X (AVX-512), `RUSTFLAGS="-C target-cpu=native"` keeps identical logits and trims ~5 ms from LFM3 prefill and ~0.3 ms from SmolLM2 TPOT.

## Migrating from 3.0

Binary names, commands, and flags stay the same; builds live under `/tmp/dx-build/release/`; LLM CSV gains `host_cpu_ms` and `since_prompt_ms`. The C ABI and Rust crates replace the C++ API (archived at tags `cpp-runtime-3.0.0` and `cpp-runtime-3.2.2`).

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
