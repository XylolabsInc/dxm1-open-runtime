<!-- SPDX-License-Identifier: Apache-2.0
     Copyright (c) 2026 Jiyong Youn (hletrd), Xylolabs Inc. -->

# Device interface

`dx-uapi` defines wire layouts with compile-time size/offset assertions; `dx-rt` inspects `IDENTIFY` for DX-M1 DRAM base, size, and DMA channels. Firmware and driver versions are distinct from execution ABI version ([`abi.rs`](../runtime/crates/dx-uapi/src/abi.rs), [`device.rs`](../runtime/crates/dx-rt/src/device.rs)).

## Submission paths

| Mode | Requests sent by the runtime |
| --- | --- |
| Legacy combined (`--v2`) | `DXRT_IOCTL_MESSAGE` `WRITE_INPUT_DMA_CH0` (H2D + submit), then `READ_OUTPUT_DMA_CH0` (wait + D2H) |
| Legacy split (`--split`) | `WRITE_MEM`, `NPU_RUN_REQ`, then `READ_OUTPUT_DMA_CH0` |
| `Automatic` | Probe ABI 3; fall back to legacy combined if unavailable |
| `Fast` (`--fast`) | Require ABI 3 (`FAST_PLAN` + integer-slot `EXEC_SYNC`/`EXEC_BATCH`) |

Legacy ioctl `0x40184400` takes a 24-byte envelope pointing to 120-byte request or 40-byte response records. ABI 3 (`FAST_CAPS`) caps at 1 MiB mapping, 1,024 plan slots, 32 ops/plan, and requires 4 KiB host pages ([`abi.rs`](../runtime/crates/dx-uapi/src/abi.rs), [`os.rs`](../runtime/crates/dx-uapi/src/os.rs), [ABI 3](https://github.com/XylolabsInc/dx-open-driver/blob/main/docs/interfaces.md#execution-abi)).

Driver 3.2.2 ABI 4 adds `FAST_CAPS_V2`, `EXEC_SUBMIT`/`EXEC_WAIT`, and `EXEC_CHAIN` (up to 4 MiB coherent window, optional polled SG, chaining), exposed via `dx_uapi::Device` and `Submitted`. An in-flight guard (`Device::in_flight`, `Session::is_in_flight`) rejects overlapping submissions and direct buffer access until completion.

`Session` defaults to synchronous execution (`EXEC_SYNC`/`EXEC_BATCH`, `DEFAULT_ASYNC_REAP = false`) on all driver versions. Callers can opt in to adaptive async submit+reap on 3.2+ via `Session::set_async_reap(true)` (`dx_open_llm --async-reap`, `dx_open_vlm --async-reap`, `dx_open_tts --async-reap`). `Session::run_chain` keeps matching intermediates on device using `SKIP_IN`/`SKIP_OUT` `EXEC_SYNC` plans and bounces incompatible encodings through host ([`session.rs`](../runtime/crates/dx-rt/src/session.rs), [`os.rs`](../runtime/crates/dx-uapi/src/os.rs), [ABI 4](https://github.com/XylolabsInc/dx-open-driver/blob/main/docs/interfaces.md#execution-abi)).

## Memory and ownership

`Session::load` places a reserved page and shared activation arena at DRAM base, allocates page-rounded command/weight blobs downward from top of DRAM, uploads them with `WRITE_MEM`, and addresses them relative to DRAM base ([`session.rs`](../runtime/crates/dx-rt/src/session.rs)).

Host storage uses a shared coherent mapping (page 0 results, then input, then output), pre-`mmap` registered buffers (pinned per direction/extent, charged to `RLIMIT_MEMLOCK`; results-only `mmap` when all plans are registered; dmaengine by default on 3.2.2, polled SG via `fast_opt` bit 9), or legacy per-transfer buffers ([`session.rs`](../runtime/crates/dx-rt/src/session.rs), [DMA storage](https://github.com/XylolabsInc/dx-open-driver/blob/main/docs/dma-and-memory.md#choosing-storage)).

In shared-input plans, `input_offset` is fixed and each graph's declared input extent grows by prior output arenas so outputs stay disjoint with one H2D transfer; D2H spans gaps. Replies may retire out of order; `Session` inspects `req_id`, owner, status, and channel before publishing in plan order ([`session.rs`](../runtime/crates/dx-rt/src/session.rs), [`device.rs`](../runtime/crates/dx-rt/src/device.rs)).

## Core scheduling and response channels

`Session` schedules with `NPU_ALL` (bound 0) and removes it on drop. Batches keep up to three graphs in flight across three response channels (channel = reply path; plan slot = graph identity). Optional bound scheduling uses `fast_opt` bit 7 and `fast_bound` ([`device.rs`](../runtime/crates/dx-rt/src/device.rs), [driver params](https://github.com/XylolabsInc/dx-open-driver/blob/main/docs/interfaces.md#module-parameters)).

Keep independent graphs on `NPU_ALL`: a killed process skips `SCHEDULE_REMOVE` (`SCHEDULE DELETE`), which left a bound core excluded from the common pool in lab runs. After an interrupted run, use [troubleshooting.md](troubleshooting.md).
