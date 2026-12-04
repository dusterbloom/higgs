# Qwen4 performance plan for the 32 GiB M4

Optimize single-user text inference on the pinned Qwen4-35B-A3B 3-bit checkpoint in Higgs. Use the existing checkpoint and the Mac's current power mode. The primary workloads are a fresh 2,048-token prompt, 128 generated tokens, and a coding follow-up with a reusable conversation prefix. Treat reference parity as a prerequisite for promoting any faster path.

## What success looks like

| Metric | Measured baseline | First target | Stretch target |
|---|---:|---:|---:|
| Warm incremental prefill ending at 2,048 tokens | 92.9 tok/s | 160 tok/s | 230 tok/s |
| Warm autoregressive decode at that frontier | 22.9 tok/s | 35 tok/s | 45 tok/s |
| Fresh 2,048-token HTTP time to first visible text | 20.12 s | 13 s | 9 s |

These are experiment targets. Also report retained-turn latency and speculative output rate separately. The baseline prefill interval added 1,536 tokens to an existing 512-token cache. The HTTP measurement processed a fresh prompt. The previous sweep kept system swap usage flat and peaked at 14.80 GiB of MLX allocations on the HTTP path. [Device measurements](2026-12-04-qwen4.md#december-4-device-measurements)

For the fresh 1,024-token oMLX Python corpus with 128 greedy output tokens, the current low-power HTTP medians are **79.0 tok/s prefill, 18.5 tok/s decode, and 12.96 s to first text**. Use **250/33** as the first public comparison on this workload and **367/44** as the stretch comparison from a sibling export. Record local power and timing boundaries for each rerun. [Measured comparisons and verifier results](../results/2026-12-04-qwen4-comparables.md)

## How much room is there?

Reading the five safetensors headers gives the following nominal selected weight bytes for one autoregressive token. Count each dense projection once, eight of 256 expert slices per layer, the addressed embedding rows, and affine scales and biases. Decimal MB and GB are used throughout this accounting.

| Group | MB/token |
|---|---:|
| Gated-delta layers | 444.1 |
| Selected routed experts | 440.4 |
| Vocabulary head | 222.5 |
| Residual mixers | 151.1 |
| Attention and indexers | 125.0 |
| Routers and shared MLPs | 97.0 |
| Remaining PLE parameters and selected embedding rows | 9.3 |
| **Total** | **1,489.5** |

At 2,048 positions, add about 126 MB for one read and write of FP32 recurrent state across 30 layers, and 42 MB for K/V reads across ten attention layers with ideal grouped-query reuse. At the previously measured 105.4 GB/s low-power streaming rate, 1.66 GB takes **15.7 ms**, or about **64 tok/s**. The baseline takes **43.7 ms**. Actual DRAM traffic depends on cache hits, repeated reads and temporary buffers. Measure it before calling any path bandwidth-limited. Achieving 35 tok/s requires recovering about 15 ms per step. [M4 bandwidth and compute measurements](../results/2026-12-02-clover-m4-roofline.md#hardware-measurements)

The active projections consume about **5.63 billion useful matrix FLOPs per prompt token**, excluding the vocabulary head, which the current forward evaluates on the last row. This counts two FLOPs per logical multiply-add and eight routed experts. The measured large BF16 matrix rate of 2.35 TFLOP/s corresponds to roughly **418 tok/s** for those projections alone. Small expert tiles, unpacking, recurrence, attention, the final head per chunk and host work all affect delivered throughput. On AC, the same Mac measured 107.5 GB/s and 3.56 TFLOP/s. Applying these rates to the same assumed traffic and useful projection work gives about **65 decode tok/s at 2K** and **632 prefill tok/s for projections alone**. The first is a streaming model and the second is a dense-matrix reference. Neither measures an attainable full-model ceiling. Build a weighted reference from the actual shapes, row occupancies and group-64 3-bit weights before interpreting the prefill gap.

## Experiments in order

- [x] **Improve 1K prefill with existing kernels.** Reorder the eight routed expert slots by expert ID at batch one and at least 1,024 prompt rows, then undo the permutation before weighting. The existing group-64 3-bit vector kernel preserves the original arithmetic. Six power-matched HTTP pairs on AC took median prefill from 154.2 to 177.5 tok/s and first text from 6.64 to 5.77 s. All 128-token completions matched. [Paired release results](../results/2026-12-04-qwen4-comparables.md#end-to-end-release-comparison-on-ac)

- [x] **Reconcile the full-checkpoint logits.** The reproduced build uses MLX 0.32.5, the pinned grouped expert dispatch and a bounded vocabulary projection. The original eight-step checkpoint, three 1K prompts and the short-prompt dispatch widths all match pinned MLX-LM across the full vocabulary. The checkpoint regression supports an exact-zero error requirement with `HIGGS_QWEN4_EXACT_LOGITS=1`. [Full-checkpoint test](../../../crates/higgs-models/tests/qwen4_checkpoint.rs) · [Measured results](../results/2026-12-04-qwen4-comparables.md#matching-the-pinned-mlx-prefill)

- [x] **Reuse the expert permutation across gate, up and down and benchmark through HTTP.** On the exact backend, one sort of the routed slots plus MLX's grouped gather nearly doubled native 1K prefill throughput. The matched server also cleared the same-export public 249.6 tok/s target. [Measured results](../results/2026-12-04-qwen4-comparables.md#matching-the-pinned-mlx-prefill)

- [x] **Carry prefill parity across the sparse-attention boundary.** The pinned backend now matches every logit at the checked 2,049–2,054 boundaries and on a four-chunk Python prompt through 4,097. The final sparse kernel raised warm 4K HTTP prefill from 287.7 to 348.0 tok/s on the same prompt. [Sparse parity](../results/2026-12-04-qwen4-comparables.md#sparse-attention-and-the-2k-transition) · [Final server timings](../results/2026-12-04-qwen4-comparables.md#serving-after-the-sparse-attention-fix)

- [ ] **Locate the next prefill bottleneck.** Profile first-touch latency independently of warmed inference. On the exact backend, measure GDN projections, routed expert tile occupancy, residual mixing and exposed GPU idle intervals with real 1K and 2K prompts. Recheck correctness at the actual chunk boundaries when changing chunk size. Compare on AC against the measured server baseline and the 367.4 tok/s sibling-export result.

- [ ] **Decode — recover the largest measured pieces of the 43.7 ms step.** Benchmark the exact one-row shapes for GDN projections, routed experts and the 248,320-row vocabulary head. Compare grouped projections sharing an input, fused pointwise operations around the 80 per-layer residual mixing sites, and eliminating host waits at PLE lookup. Measure each change separately. For long-context decode, compare the ten-layer sparse K/V gather followed by attention against directly consuming selected indices. Exercise the transition at 2,051/2,052/2,053 and then 4K or 8K as memory permits. Rank patches by milliseconds recovered on the full token. [Residual mixer](../../../crates/higgs-models/src/qwen4/residual.rs) · [QSA](../../../crates/higgs-models/src/qwen4/attention.rs)

- [x] **Benchmark four-row prompt lookup with rejection and replay.** Correcting the dense short-window router made the first 993,280 Rust logits match four serial calls exactly on AC. The prototype reproduced the greedy continuation on Rust, prose, a raw edit and a chat-templated edit. On the chat edit, all 90 proposed tokens were accepted and the native generation rate rose from 36.35 to 57.36 tok/s across five warmed pairs. Rust and prose did not show a reliable blanket benefit. [Verifier and acceptance data](../results/2026-12-04-qwen4-comparables.md#prompt-lookup-with-four-target-rows)

- [ ] **Measure an opt-in server path on held-out code edits.** Compare short and long edits, JSON, fresh prose and long-context rejections. Attribute proposal, verification and repair cost, and use recent acceptance to fall back early. Compare equal generated IDs, finish reason, session continuation, TTFT and wall-clock request time through the ordinary HTTP interface. Evaluate a learned drafter only after measuring the additional memory and milliseconds it needs at the same four-row depth. [Exact speculative decoding](https://proceedings.mlr.press/v202/leviathan23a.html)

- [x] **Benchmark warm file-backed PLE reads.** Mapping saved 73 ms on a 2K Rust prompt and 85 ms on prose. The initial positional-read passes took 4.63 s and 4.85 s respectively. The mapping always ran later, so a cold-mapping speedup is still unknown. Prioritize a cold-start comparison for startup latency and a Metal trace for GPU-to-host waits during warm inference. [Results and conditions](../results/2026-12-04-qwen4-comparables.md#ple-reads-and-expert-prefetch)

For each candidate, alternate control and candidate over at least five warmed pairs with the same prompts, token counts, quant and power setting. Record median end-to-end time, variability, peak MLX bytes, process RSS, swap delta, and cold versus retained TTFT. Measure the first rejection and cache replay on any candidate that changes state. Promote a change when its gain exceeds run-to-run variation, reference checks pass and ordinary requests stay within the measured memory envelope. Revisit expert prefetch if the trace shows exposed gather stalls and route prediction beats its extra reads. Consider ANE only for a measured compute-heavy subgraph whose end-to-end timing includes transfer and synchronization.
