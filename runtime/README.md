<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Runtime

Rust workspace for DXNN v9 on DEEPX DX-M1 over `/dev/dxrt0` with [`dxm1-open 3.2.2`](https://github.com/XylolabsInc/dx-open-driver) (3.0.0/3.1.0 supported) and FW 2.7.6. Builds `dx_open_rt`, `dx_open_llm`, `dx_open_vlm`, `dx_open_vla`, `dx_open_tts`, `dx_open_pack`, `dx_open_prof`, `libdx_open`, and Python `dx_open`.

## Build

Requires Rust 1.100+:

```sh
cargo build --release --manifest-path runtime/Cargo.toml --target-dir /tmp/dx-build
cargo test --manifest-path runtime/Cargo.toml --target-dir /tmp/dx-build
```

Outputs in `/tmp/dx-build/release/`: CLI binaries above, `libdx_open.so`, and `libdx_open.a`. C ABI header: [`crates/dx-capi/include/dx_open.h`](crates/dx-capi/include/dx_open.h). Default x86-64 builds target `x86-64-v3` ([`.cargo/config.toml`](../.cargo/config.toml)); pass `RUSTFLAGS="-C target-cpu=native"` for the local ISA. Native Raspberry Pi 5 builds use the same command and output directory; cross-compiling with `--target aarch64-unknown-linux-gnu` writes binaries to `/tmp/dx-build/aarch64-unknown-linux-gnu/release/` instead (use that directory for `PATH` and `sudo --recover`).

Python wheel (3.11+):

```sh
pip install maturin
maturin build --profile release-unwind -m runtime/crates/dx-python/Cargo.toml -o /tmp/dx-build/wheels
pip install /tmp/dx-build/wheels/dx_open-*.whl
```

| Crate | Purpose |
| --- | --- |
| `dx-uapi` | Driver ABI mirror (legacy + ABI 3/4) and isolated OS/device `unsafe` layer. |
| `dxnn` | DXNN v9 parser, JSON header subset, tensor encodings (`align_unit` 16-64). |
| `dx-rt` | Multi-graph `Session` (DMA window / registered buffers) and `Runtime`. |
| `dx-pack` | Zero-copy `.dxpack` (`DXPK` v1), `xylo_ext`, `SharedWeightPlanner`, ABI 4 `ExecChainScheduler`, hybrid DAG. |
| `dx-profiler` | Perfetto / Chrome Trace exporter and LPDDR5 roofline/hotspot analyzer. |
| `dx-llm` | Dense, LFM3, VLM, Nemotron-H, SmolVLA, and Qwen3-TTS decoders, host math, sampling. |
| `dx-cli` | `dx_open_rt`, `dx_open_llm`, `dx_open_vlm`, `dx_open_vla`, `dx_open_tts`, `dx_open_pack`, `dx_open_prof`. |
| `dx-capi` / `dx-python` | C ABI (`libdx_open`) and PyO3 `dx_open` module. |

## Device

Commands below assume `export PATH="/tmp/dx-build/release:$PATH"` (for cross-compiled `--target <triple>` builds, use `/tmp/dx-build/<triple>/release` here and in `sudo --recover` below):

```sh
dx_open_rt --info
dx_open_rt --caps
dx_open_rt --dma-test
```

On device-wide `EIO` after a timeout, close all clients and run `sudo /tmp/dx-build/release/dx_open_rt --recover [DEVICE]` (default `/dev/dxrt0`; `--force` for stale holders; do not reload `dxrt_driver`). See [troubleshooting.md](../docs/troubleshooting.md#recover-a-fenced-device).

## Vision and openpilot

Inputs are raw `<tensor>_<frame>.bin` starting at frame `0`:

```sh
dx_open_rt --inspect model.dxnn
dx_open_rt --model model.dxnn --inputs inputs --outputs outputs --frames 5 --bench 100

# YOLO11n / ResNet-50 / MobileNetV2
python3 examples/vision.py prepare yolo sample.jpg inputs/images_0.bin
dx_open_rt --model yolo11n.dxnn --inputs inputs --outputs outputs
python3 examples/vision.py detect sample.jpg outputs/head8_0.bin outputs/head16_0.bin outputs/head32_0.bin

# openpilot (Xylolabs/openpilot-DEEPX)
python3 examples/openpilot.py prepare driving driving.npz inputs --frames 5
dx_open_rt --model driving_supercombo.dxnn --inputs inputs --outputs outputs --frames 5
python3 examples/openpilot.py decode driving outputs/outputs_0.bin
```

## LLM decoding

Projections and LM-head shards stay resident in DX-M1 LPDDR5; embeddings, norms, RoPE, FP32 KV attention, ShortConv, SwiGLU, and sampling run on host CPU.

```sh
# LFM3-1.7B (Xylolabs/LFM3-1.7B-DEEPX)
dx_open_llm --lfm3 --pack lfm3-dxm1/pack --graphs lfm3-dxm1/graphs \
  --ids prompt.ids --max-new 64 --ctx 1280 --prefill --spin-us 2000 --output results

# Dense / zoo.txt packs (Qwen3, Qwen2.5, Llama-3.2, MiniCPM5, LFM2.5, SmolLM2)
dx_open_llm --pack model/pack --graphs model/graphs --prefill --prefill-dir model/prefill_s16 \
  --ids prompt.ids --ctx 512 --max-new 128 --fast --fast-math --threads 6 --output results

python3 examples/generate.py model/runtime model/build/baseline --prompt 'The capital of France is'
```

`--ids` reads prompt IDs from line 1 (line 2 = reference continuation for `--trace`), writing `<stem>.tokens` and `<stem>.csv` (`wall_ms`, `npu_ms`, `runtime_ms`, `head_ms`, `host_cpu_ms`). With `--trace`, it writes `<stem>.logits.f32`, unless `--ref-topk DIR` is given (which scores against `DIR/<stem>.lp16` + `.arg` and writes `<stem>.stats` instead).

Flags:

- Execution: `--fast` (ABI 3), `--spin-us N` (`0..2000`, default `250`; `2000` on 3.1.0+), `--no-batch`, `--async-reap` (ABI 4 on 3.2+), `--threads N` (bit-exact).
- Sharing & plan: `--verify-shared-weights` (`DX_VERIFY_SHARED_WEIGHTS=1`, `READ_MEM` check in `dx_open_llm`/`dx_open_vlm`), `DX_NO_WEIGHT_SHARE=1`, `--plan` (offline LFM3 footprint).
- Prefill & eval: `--prefill`, `--prefill-dir DIR` (swaps banks > ~3.82 GiB), `--trace`, `--continuation-only` (with `--prefill --trace`, prefills prompt only and traces continuation via decode), `--ref-topk DIR` (`.lp16`/`.arg` -> `<stem>.stats`), `--fp32 layers.f32` (`--lfm3`).
- Math & KV: `--ignore-eos` (`--fixed-length`), `--temperature T --seed S` (`0` = greedy), `--compat-3.0`, `--fast-math` (~1e-5 rel rounding; keeps FP32 KV default), `--kv-dtype fp32|bf16|int8` (dense `dx_open_llm`, plus Gemma-4 and Qwen3-VL in `dx_open_vlm`; `bf16`/`int8` experimental pending KL verification; `--lfm3`, Qwen3.5, and Nemotron-H accept `fp32` only).
- Profiling: `--profile TRACE.json`, `--profile-summary`, `--profile-json SUMMARY.json`, `--profile-label LABEL`, `--peak-bw-gbs GB/s` (Perfetto JSON + LPDDR5 roofline; no profiler clock calls or timing-state writes when omitted). Offline: `dx_open_prof report TRACE.json [--peak-bw-gbs GB/s]` or `python3 tools/dx_profile_report.py TRACE.json`.

Pack layouts, host math, profiler span semantics, and C++ 3.0 parity/migration notes live in [docs/runtime-reference.md](../docs/runtime-reference.md).

## C API

Include [`dx_open.h`](crates/dx-capi/include/dx_open.h), link `-ldx_open` (`libdx_open.a -lm`): `DxSession`, `DxRuntime`, `DxLlm`. Example: [runtime-reference.md](../docs/runtime-reference.md#c-api).

## Python API

`import dx_open`: `Runtime`, `Session`, `Llm`, `device_info()`, `driver_capabilities()`, `inspect()`, `dma_test()`. Example: [runtime-reference.md](../docs/runtime-reference.md#python-api).

## Rust API

`dx_rt::Session::new(&["l00_qkv.dxnn"], Submission::Automatic, DEFAULT_SPIN_US)`. Example: [runtime-reference.md](../docs/runtime-reference.md#rust-api).

## `dx_open_vlm`

VLM and hybrid text decoders (`dims.txt`: `kind qwen3`, `qwen35`, `gemma4`, `nemotron_h`; [NEMOTRON_H.md](NEMOTRON_H.md), [vlm-and-prefill.md](../docs/vlm-and-prefill.md)).

```sh
dx_open_vlm --pack qwen35/pack --graphs qwen35/graphs --ids prompt.ids \
  --prefill --threads 4 --max-new 128 --output results
```

Flags: `--prefill`, `--prefill-split-rows T` (default `64`; `0` = 128-only, `129` = 16-only), `--prefill-reference`, `--prefill-chunked`, `--outliers`, `--no-fused-ffn`, `--verify-shared-weights`, `--trace [--continuation-only]` / `--ref DIR`, `--fp32 dense.bf16`, `ZOO_ZERO=1` / `ZOO_SHIFT=c` / `ZOO_SHIFT_ON=PATTERN`, `ffn.txt`, `graph_map.txt`.

## `dx_open_vla`

SmolVLA action chunks (`vla.txt`: `model smolvla`; outputs 50 actions in dataset units as `NAME.{actions.f32,run.txt,timings.csv}`):

```sh
dx_open_vla --pack smolvla/pack --graphs smolvla/graphs --obs obs/*.obs --out actions
dx_open_vla --score smolvla/eval --out actions
```

Supports `twoplane.txt`, `token_embed.bf16`, mixed FP32/`dxcc vla-row` INT8 graphs, `--score REF_DIR`, `--host-fp32 FILE`, `--vision-profile`, `--stop-file PATH`, and `--allow-generic-build` (`DX_ALLOW_GENERIC_BUILD=1` on x86-64 without AVX2/FMA). Details: [runtime-reference.md](../docs/runtime-reference.md#smolvla-details).

## `dx_open_pack`

`.dxpack` (`DXPK` v1) bundles run via `dx_open_pack` (`inspect`, `verify`, `plan`, `dry-run`, `run`). Driver probes (`chain_test`, `map_probe`, `dispatch_bench`): [tools/README.md](../tools/README.md#dx-m1-dispatch-benchmark).

## `dx_open_tts`

Qwen3-TTS 12 Hz speech codec decoder (Talker + 5-layer Code Predictor, 16 codebooks per frame) in one resident DX-M1 session. Supports both `1.7B` (with `small_to_mtp_projection`) and `0.6B` (identity projection) checkpoints across 3-graph-per-layer and fused `mega` layouts. Requires `dxm1-open` 3.2+ fast execution (`--fast`); legacy `--combined`/`--split` paths are rejected.

Inputs: `pack/` (`tts.json`, `graphs.txt`, `host.f32`, `embed.bf16`, `scales.f32`), `graphs/` (`.dxnn`), and precomputed little-endian FP32 embedding rows (`--prompt-embeds`, `--trailing`, `--pad-embed`). Outputs: 16-codebook `codes.u16` (`[frames, 16]`) and `metrics.json` in `--output`; decode `codes.u16` to 24 kHz audio separately with the upstream 12 Hz speech tokenizer. Opt-in `--async-reap` (default off) stays synchronous at the default 250 us spin budget and activates only when the driver exposes async execution, `--spin-us` is at least 600, and the prior firmware estimate exceeds the spin budget:

```sh
dx_open_tts --pack qwen3-tts/pack --graphs qwen3-tts/graphs --fast --plan
dx_open_tts --pack qwen3-tts/pack --graphs qwen3-tts/graphs \
  --prompt-embeds prompt_embeds.f32 --trailing trailing.f32 --pad-embed pad_embed.f32 \
  --max-frames 128 --fast --spin-us 2000 --output out
```

## License

Apache-2.0 ([LICENSE](../LICENSE), [NOTICE](../NOTICE)). Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc.

## Trademarks

Independent community project; not affiliated with, endorsed by, or sponsored by DEEPX Co., Ltd. DEEPX and DX-M1 are trademarks or registered trademarks of DEEPX Co., Ltd.
