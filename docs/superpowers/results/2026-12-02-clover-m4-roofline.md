# Clover on the base M4

Clover-35B-A3B-Preview, affine Q4 group size 64, 10 GPU cores and 32 GiB unified memory. The API benchmarks use the installed Q4 DFlash2 checkpoint when speculation is enabled. Each process starts with a warm-up, then generates 128 greedy tokens for each of two prose prompts (1,956 input tokens), two Rust prompts (791), and one JSON prompt (44). The runner checks the actual power source and Low Power Mode before and after each request. Text comparisons cover the complete returned string.

## Hardware measurements

| Quantity | Battery, Low Power Mode | A/C, Low Power Mode off |
|---|---:|---:|
| 512 MiB Metal streaming read, median GB/s | 105.4 | 107.5 |
| Representative sustained large BF16 matrix multiply, TFLOP/s | 2.35 | 3.56 |
| Modelled one-token decode at about 2K context, tokens/s | 57 | 59 |
| Optimistic prefill compute reference around 2K, tokens/s | 457 | 693 |

The A/C data were recorded on this machine December 1. The battery streaming test ramped up from 51–63 GB/s on 128 MiB reads. Clover cannot sustain the warmed 512 MiB rate on every small gather. The matrix benchmark used 1,024 by 2,048 inputs, with 12,288 output columns on battery and 6,144 on A/C.

The AR traffic model counts roughly 1.670 GB of active checkpoint weights, 126 MB for reading and writing the FP32 recurrent state, and 42 MB of logical KV reads with ideal grouped-query reuse at 2,048 positions. The estimate divides measured streaming bandwidth by their sum. Caches, intermediate traffic and repeated reads affect actual DRAM bytes. Speculation has a separate rate model based on verified tokens emitted per cycle, routed expert overlap and cycle latency.

The prefill estimate uses 4.87 billion useful matrix FLOPs per token, about 0.11 billion recurrent FLOPs, and 0.16 billion causal attention FLOPs averaged over a 1,956-token prompt. Dividing a measured matrix rate by that total gives an optimistic reference. Attention, GDN, and sparse expert tiles sustain different rates. A sorted expert tile crossing an expert boundary repeats matrix work for each expert. The useful-FLOP ratio alone cannot establish GPU utilization.

On December 1, the warmed A/C stock runs delivered about 374–382 tok/s for long-prompt prefill, 42.7 tok/s for prose AR decode and 44.8 tok/s for Rust AR decode. Fixed four-row DFlash2 averaged 57.5 tok/s across the two Rust prompts and 36.1 tok/s across the two prose prompts. The A/C hardware readings and stock baselines were measured separately from today's candidate runs.

## Candidate kernels

The recurrent kernel reuses each query, key and gate across eight independent value rows while preserving the original per-row accumulation order. With 1,024 rows, a synthetic replay on this M4 took 4.82 ms per layer versus 10.66 ms for the original mapping. A separate gate-precompute experiment reached 4.14 ms. The integrated version uses one dispatch. The candidate Metal source matched all BF16 output and FP32 state bits across 21 fixtures of 127–1,956 tokens.

The expert planner spends a fixed budget of 1,920 extra route slots to align neighboring rows of the same expert to MLX's 16-row MMA tiles. It restores the original token and top-eight slot order before scores are applied. The budget caps scratch and keeps the graph independent of the router's output. On loaded layer-zero weights with generated routing at 1,024 input tokens, the complete planner and three projections took 36.0–36.2 ms per layer versus 42.5–43.5 ms stock. These figures cover uniform and skewed synthetic routing. The planner passed 80 index-layout checks, including empty experts, extreme skew and budgets that exhaust mid-layer.

The flags for the two kernels are HIGGS_CLOVER_GDN_PREFILL_ROWS8=1 and HIGGS_CLOVER_ALIGN_EXPERT_TILES=1. They select compatible geometry. MLX_MAX_OPS_PER_BUFFER=128 and MLX_MAX_MB_PER_BUFFER=128 tune the whole process and must be set before launch. The MLX version is 0.31.1.

## Battery request measurements

The tuned process uses both new kernels and sets both MLX buffer limits to 128. Each AR entry pools two process starts per condition. Four-row DFlash2 has one process start per condition. Prose and Rust each have two prompt variants per process. JSON has one. Each relative change below compares the displayed medians.

| Decode mode and prompt | Stock prefill | Tuned prefill | Stock decode | Tuned decode | Stock request | Tuned request |
|---|---:|---:|---:|---:|---:|---:|
| AR prose | 260.9 | 281.0 | 34.0 | 35.5 | 11.26 s | 10.58 s |
| AR Rust | 238.0 | 257.3 | 34.5 | 36.0 | 7.04 s | 6.64 s |
| AR JSON | 73.5 | 73.4 | 34.5 | 36.6 | 4.31 s | 4.10 s |
| DFlash2 prose | 252.5 | 273.1 | 24.0 | 24.5 | 13.12 s | 12.43 s |
| DFlash2 Rust | 233.2 | 252.9 | 38.5 | 38.4 | 6.77 s | 6.51 s |
| DFlash2 JSON | 73.1 | 73.3 | 55.1 | 53.7 | 2.96 s | 3.02 s |

Rates are tokens per second. Every tuned completion matched its stock counterpart within the same decode mode. Prefixes and completions were held fixed. The 44-token JSON prompt is below both new prefill thresholds. The ordinary and speculative decoders can generate different text from each other.

The pure prefill tuning pass, with stock command-buffer limits, reached 284.8 tok/s on prose and 259.0 on Rust. With larger command buffers, AR used less wall time across all three workloads. Four-row DFlash2 was much faster on predictable JSON, while AR was faster on prose.

Summing measured low-power components for an aligned 1,024-token chunk gives an optimistic engineering reference around 343 tok/s. The sum includes 1.277 s of dense projections, 1.44 s of routed experts, 0.145 s of GDN recurrence and 0.122 s of attention. It combines independent measurements and omits tail padding, other operations, and API work.

## Running the release candidate

The following command launches a dedicated Clover test process with the measured settings.

```sh
HIGGS_CLOVER_GDN_PREFILL_ROWS8=1 HIGGS_CLOVER_ALIGN_EXPERT_TILES=1 \
MLX_MAX_OPS_PER_BUFFER=128 MLX_MAX_MB_PER_BUFFER=128 \
./target/release/higgs serve
```

Select Clover on the request. Use greedy sampling and speculation off for the AR comparison. For the DFlash2 comparison use self_spec and set HIGGS_CLOVER_SPEC_ROWS=4 when starting the process. The host was on battery throughout the candidate comparisons. A matched A/C candidate run is still pending.

## Short-tail prefill follow-up

The base-M4 GPU now runs a dedicated Metal projection by default for 18–127 top-eight tokens with Clover's 256-expert BF16 / affine-Q4 group-64 geometry. At 32 tokens, each layer previously expanded 256 routed rows to 1,024 to select MLX's sorted matrix kernel. Gate, up and down now allocate and write only the 256 live rows. The difference is 768 × 3 projections × 2 × 2,048 × 512 × 40 layers = **193,273,528,320 nominal padded FLOPs**. Actual hardware instructions depend on expert routing and the occupancy of each eight-row matrix tile. Set `HIGGS_CLOVER_SHORT_TAIL=0` to reproduce the padded control. Explicit MLX gather overrides take precedence.

These measurements used the same release binary, model, drafter, prompt order and tuned process settings above. Four fresh server starts ran in new / control / control / new order on battery with Low Power Mode enabled. The first request of each process warmed the model. The exact-length prompts used text completions with the DFlash drafter present. JSON and Rust used greedy AR chat. Times are medians, with eight samples per condition at 32 tokens and two per condition for other rows.

| Workload | Padded | Live rows | Speedup |
|---|---:|---:|---:|
| 18-token prefill | 269 ms | 124 ms | 2.17× |
| 32-token prefill | 296 ms | 156 ms | 1.89× |
| 127-token prefill | 517 ms | 490 ms | 1.05× |
| 44-token JSON chat prefill | 588 ms | 417 ms | 1.41× |
| 791-token Rust chat prefill | 3,055 ms | 2,989 ms | 1.02× |
| Retained chat, 31 new tokens, 24 generated, whole request | 1,167 ms | 1,003 ms | 1.16× |

The 32-token prefill rate went from 108 to 205 tok/s. JSON AR decode measured 37.6 tok/s padded and 37.6 tok/s with the new kernel. All 24 candidate responses, including warm-ups, matched their paired controls. Each retained turn reported 235 cached tokens out of 266. Retained and cold replay each matched their respective controls. The retained and cold answers themselves differed under both implementations. As a secondary control, cold replay prefill for that 266-token prompt measured 1,196 ms padded and 1,203 ms with the new default across two starts per condition.

The Metal regression compares the live rows bit for bit with native sorted MMA for gate, up, fused gate/up and down projection geometry. A separate underflow fixture exercises MLX's BF16 high-nibble scale rounding. The production shader also matched all 24 layer-zero checks on the actual checkpoint, covering four lengths, three routing distributions and both projection directions. On the full 40-layer checkpoint, separate processes ran a 32-token prefill, a 31-token append and a one-token decode. SHA-256 fingerprints of the full output logit vector, every live K/V tensor, recurrent convolution and SSM state, and cache offsets matched the padded control after each step.

## Decode follow-up

Four-row DFlash2 improves throughput on predictable Rust and JSON continuations. Prose on this checkpoint accepts too few draft tokens for the four-row verification cost. A useful next decode experiment would compare the measured time per emitted token with the ordinary AR rate early in a request and switch to AR when verification loses. Any such switch needs a parity check on the retained cache and penalties.


## Verification

The release build passed both new Metal tests for recurrent output/state and expert placement. Five existing sorted-gather tests, gate/up fusion parity and GDN tape parity also passed. All 15 measured AR candidate responses across the three final settings/runs and all five measured four-row DFlash2 candidate responses matched the corresponding control text.

The existing `append_stable_sorted_gather_matches_identical_short_tail` unit test failed on the candidate and on clean commit `b594e89fb`. It compares a four-token tail with a 20-token full call. Auto dispatch crosses the existing 18-token matvec-to-MMA threshold. Forcing either `HIGGS_MOE_GATHER_KERNEL=mma` or `qmv` made that test pass. Both candidate paths are inactive at these fixture sizes.
