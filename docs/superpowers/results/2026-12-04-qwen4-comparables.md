# Qwen4 on the 10-core M4, 4 December 2026

## Same chip and Python workload

| Runtime and export | Input / output | Prefill, tok/s | Decode, tok/s | First token |
|---|---:|---:|---:|---:|
| Higgs clean packaged build, 3bit-text, AC | 1,024 / 128 | **354.5** | **32.5** | **2.89 s** |
| Higgs clean packaged build, 3bit-text, AC | 4,096 / 128 | **339.8** | **29.8** | **12.06 s** |
| Higgs clean packaged build, 3bit-text, AC | 8,192 / 128 | **330.7** | **29.9** | **24.77 s** |
| Higgs before sparse-attention fix, 3bit-text, AC | 1,024 / 128 | 348.0 | 31.4 | 2.94 s |
| Higgs earlier feature build, 3bit-text, AC | 1,024 / 128 | 180.1 | 32.5 | 5.68 s |
| Higgs earlier feature build, 3bit-text, battery / Low Power Mode | 1,024 / 128 | 79.0 | 18.5 | 12.96 s |
| oMLX v0.8.5, 3bit-text | 1,024 / default 128 | 249.6 | 33.0 | 4.10 s |
| oMLX v0.8.5, 3bit | 1,024 / default 128 | 367.4 | 44.4 | 2.79 s |
| oMLX v0.8.5, 3bit | 4,096 / default 128 | 360.3 | 37.2 | — |
| oMLX v0.8.5, 3bit | 8,192 / default 128 | 380.4 | 38.2 | — |

The Higgs runs used the 32 GiB base M4 on macOS 27.0. The earlier baseline below ran on battery with Low Power Mode enabled. Both AC builds ran with Low Power Mode off. The incumbent export was mlx-community/Qwen4-35B-A3B-3bit-text at revision `4516e87f30a760cf71d80a71b3f36fbdd866242a`. One short warm-up preceded three distinct prompts in one server process. Each used the oMLX Python corpus with a new BENCH UUID prefix. We truncated to 1,024 IDs using the checkpoint tokenizer and checked that decoding to text and re-encoding preserved every prompt ID. Each greedy completion reached its 128-token length limit.

| Higgs trial | HTTP first visible text, s | Request total, s | 1,024 / first text, tok/s | Subsequent 127 tokens / remaining time, tok/s |
|---|---:|---:|---:|---:|
| 1 | 12.9585 | 18.9312 | 79.02 | 21.26 |
| 2 | 11.2046 | 18.8298 | 91.39 | 16.66 |
| 3 | 13.2971 | 20.1667 | 77.01 | 18.49 |

The table uses per-column medians. Higgs includes loopback HTTP, tokenization and first visible text. oMLX's local benchmark can use producer-reported phase times. Its default generation length is 128 and its benchmark overrides the model's sampling defaults with greedy generation. The submissions report neither power mode nor artifact revision. Their OS versions are 26.4.1 (3bit-text) and 27.2.1 (3bit). The dashboards report speculative prefill, MTP, DFlash, expert offload and PLE SSD offload disabled in both 1K runs. The public 3bit-text result is 1.39× the earlier 180.1 tok/s AC build’s prefill and 1.02× its decode. A controlled runtime speed ratio requires a same-Mac rerun with the same power setting and timing boundaries. [oMLX benchmark implementation](https://github.com/jundot/omlx/blob/318f6c65e1ba74772233e67b0c0e1b094f5ba96c/omlx/admin/benchmark.py) · [3bit-text submission](https://omlx.ai/benchmarks/performance/kkeb7esu) · [3bit submission](https://omlx.ai/benchmarks/performance/uftnh2mn) · [4K](https://omlx.ai/benchmarks/performance/fy9agqst) · [8K](https://omlx.ai/benchmarks/performance/zv2i4usn)

Higgs peaked at 14.71 GiB of MLX allocations, with zero observed system swap growth and at least 14.05 GiB of free disk throughout the run. The two oMLX submissions reported peak process footprints of 25.32 and 17.45 GB respectively. Those figures and Higgs's allocator peak measure different things. The public HF manifests also differ, with 24.32 GB of tensor payload in 3bit-text and 25.22 GB in 3bit. There is no basis to assign the faster submission's lead to one kernel or to a smaller checkpoint. [3bit-text manifest](https://huggingface.co/mlx-community/Qwen4-35B-A3B-3bit-text/blob/4516e87f30a760cf71d80a71b3f36fbdd866242a/model.safetensors.index.json) · [3bit manifest](https://huggingface.co/mlx-community/Qwen4-35B-A3B-3bit/blob/1eb06ea4deb54f888e9b32d5680a4516db8401f4/model.safetensors.index.json)

## Four-row verification

The target processed a known serial continuation from the same cache snapshot at widths 1, 2 and 4. Each timed pass included the full hidden forward, the actual group-64 3-bit vocabulary head for every row, and evaluated argmax IDs. Width order alternated. Each workload used 13 measured cache frontiers following two warm-ups. These are isolated pass costs. Drafting, rejection repair and restoring a live session would add time.

| 512-token starting prompt | Serial ms/token | 1-row ms | 2-row ms | 4-row ms | 2-row greedy matches | 4-row greedy matches |
|---|---:|---:|---:|---:|---:|---:|
| Rust | 36.57 | 36.17 | 57.60 | 106.47 | 26/26 | 51/52 |
| Prose | 37.62 | 36.08 | 58.66 | 100.27 | 22/26 | 45/52 |

The one-row verifier reproduced the serial logits exactly on all 26 frontiers. Four-row greedy output matched the complete serial sequence in 12/13 Rust and 6/13 prose windows. Maximum absolute logit differences reached 3.53 on Rust and 3.98 on prose. The four-row pass would need to emit more than 2.91 tokens per cycle on Rust or 2.67 on prose just to beat serial at those timings. Even with perfect proposals and free repair, four rows correspond to roughly 38–40 tokens/s in this probe. Investigate chunked versus sequential arithmetic and cache state before testing draft acceptance. Independently, the pinned MLX-LM reference already fails on ordinary Higgs decode at step zero (max 2.125, RMS 0.382).

A learned head is available in the oQ3e-MTP export. Its manifest contains 76 MTP tensors distributed across shards 3, 4 and 7, and its total tensor payload is 30.86 GB. The installed 3bit-text export lists no MTP tensors. An oMLX M4 submission for oQ3e-MTP reached 246.9 prefill and 27.9 decode. Different target weights and settings prevent estimating an MTP speedup from that row. Start with a prompt-lookup proposer after verifier parity, then compare learned proposals on the same target, measuring accepted tokens and repair time on fresh prose and on edits. [MTP tensor manifest](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ3e-mtp/blob/ef6dc3d4873ef511aa6303ee7975250b15664bff/model.safetensors.index.json) · [M4 MTP submission](https://omlx.ai/benchmarks/performance/wzfwlo6o)

Basalt's desktop RTX 5090 Qwen4 record gives a reason to adjust draft depth by workload. Structured output reached 96.2% acceptance with mean draft length 6.6 and 1,040 emitted tok/s. Prose reached 66.4%, mean length 1.4 and 404 tok/s. That run used NVFP4 and INT8 K/V on a 475 W GPU. The relevant experiment on M4 is whether the accepted tokens cover the measured cost of verification and repair on each workload. [Basalt community](https://basalt.jgulfo.com/community/) · [Raw Qwen4 records](https://github.com/jesdga95/basalt/tree/fb5945a3208863664524124014518fa8a9ec9524/docs/community/runs/qwen4-35b-a3b)

## PLE reads and expert prefetch

For each 2,048-token prompt the current PLE lookup made 98,304 positional reads for 1,835,008 payload bytes. The isolated test copied actual codes, scales and biases from all 16 tables in 128-token chunks. Every alternate implementation reproduced the same bytes. Each number is the median of five warm passes following priming.

| Prompt | Positional reads | Deduplicated reads | Read-only mapping |
|---|---:|---:|---:|
| Repeated text | 51.06 ms | 1.50 ms | 0.51 ms |
| Rust | 75.86 ms | 62.58 ms | 2.41 ms |
| Prose | 87.70 ms | 90.42 ms | 2.77 ms |

The first positional-read pass took 4.63 s on Rust and 4.85 s on prose, versus 70 ms on repeated text. Page residency was uncontrolled and mapping ran after the positional reads. These runs show a substantial first-touch cost on code and prose, but do not measure a cold-mapping speedup. The paired warm passes bound the warm CPU copying opportunity on these inputs. It leaves cold faults, synchronization while fetching hash IDs from the GPU, and subsequent PLE compute unmeasured. Measure those separately if a trace places them on the critical path. For fine-grained expert prefetch, start by recording exposed gather stalls and route overlap. On this Higgs configuration the experts are resident. Prefetching extra experts consumes the same unified-memory bandwidth as useful reads. Other implementations found modest gains for SSD-offloaded models, while broad route prediction increased flash reads and faults. For prefill, record the actual routed rows per expert and GDN projection time first. For long-context decode, compare pooled QSA index caching and gathering only selected K/V rows once the selected-block budget is exceeded. [SSD MoE measurements on M4 Pro](https://github.com/Jakevin/moe-offload#measured-results-mac-mini-m4-pro-64-gb-internal-ssd) · [Expert prediction measurements](https://github.com/Helldez/BigMoeOnEdge/blob/main/docs/expert-prediction.md) · [oMLX QSA implementation](https://github.com/jundot/omlx/blob/318f6c65e1ba74772233e67b0c0e1b094f5ba96c/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/qsa_fast.py)

## Swarm measurements on the Python workload

These runs used the pinned 3-bit snapshot on the base M4 with Low Power Mode enabled. The native control and both candidates used the same weights, prompt IDs and cache initialization. All three kept the top-eight router and the usual weighted reduction. The candidates sorted the eight selected expert slots per token by expert ID before dispatch, then inverted the permutation. One kept the existing vector kernel. The other passed the sorted-index hint to MLX, allowing a different kernel.

| Native experiment | Warm original | Reorder, existing kernel | Reorder, grouped kernel |
|---|---:|---:|---:|
| Eight 128-row forwards, 1,024 tokens total | 11.97 s median | — | 7.31 s median |
| One 1,024-row forward | 11.37 s (one warm control) | 8.90–9.67 s | 5.33–5.41 s |
| 1,024-row final logits vs original, max / RMS | 0 / 0 | 0 / 0 | 1.25 / 0.209 |

The first control after loading the model was excluded in each case. The one-pass series hit its disk guard while attempting the last control. All six preceding forwards completed. In eight chunks, the grouped kernel changed the greedy next ID from 748 to 506. At 1,024 rows, all three returned 748, also the top ID from pinned MLX-LM at the same width. Against the independent full-vocabulary reference at 1,024 rows, original and reordered-vector dispatch had identical max/RMS errors of 1.369/0.277. The grouped dispatch measured 1.484/0.276. All three are outside the 0.25/0.03125 gate. On the separate 28-token reference fixture, original and grouped runs produced identical reported errors over eight teacher-forced steps, including the existing mismatch on step two.

A seven-second HTTP prefill thread sample attributed 658/671 samples to a wait inside MLX evaluation. The system-wide Instruments capture stopped at the disk guard before saving its GPU timeline. A second native probe used evaluation barriers to separate stages in the eight-chunk prefill. The MoE block accounted for 11.96 s of 17.52 s (68%), recurrent attention 2.14 s (12%), pre-attention and pre-MLP mixing 2.12 s (12%), full attention 0.56 s, and embeddings including PLE 0.22 s. Barriers made the instrumented run slower than normal. Those percentages rank the measured stages and cannot be interpreted as Metal hardware counters. The decode barriers dominated an ordinary token's latency and do not support a reliable decode-stage ranking.

On the first real layer, in MLX 0.32.5, seven pairs of routed MLP evaluations took 6.64/5.90 ms at 32 rows, 27.52/18.75 ms at 128 and 112.51/30.46 ms at 512 (original/grouped). Maximum output error was zero, 0.01185 and 0.01534 respectively. The full-model Rust tests above used Higgs's own MLX build. A change that is small at one layer can change routing later.

### End-to-end release comparison on AC

The Mac was on AC with Low Power Mode off for every paired HTTP process. Each process loaded the same pinned checkpoint, ran a short warm-up, then served the same three distinct 1,024-token Python prompts with 128 greedy output tokens. Processes ran in candidate/control/control/candidate order on the GPU. Each corresponding pair had identical prompt IDs, output text, 128 completion tokens and a length finish. The earlier battery run used different power settings.

| Six observations per release | Original | Reordered experts |
|---|---:|---:|
| Median fresh HTTP prefill | 154.2 tok/s | 177.5 tok/s |
| Median time to first visible text | 6.640 s | 5.769 s |
| Median subsequent decode | 31.90 tok/s | 31.87 tok/s |
| Peak observed MLX allocations | 14.71 GiB | 14.71 GiB |

All six first-token times improved. The paired prefill speed ratios ranged from 1.099× to 1.153×, with a median of 1.150×. The patch changes long prompt processing only. Current decode is within about 4% of the same-name oMLX public submission, with the timing and power qualifications described above. At 1K, moving from 177.5 to 249.6 prefill requires another 41% in delivered throughput. The same-model public result is an empirical target; power mode and the exact submitted revision remain unknown.

The release comparison used Higgs binary SHA-256 prefixes `f08eca5286b7` (original) and `4d608221c47d` (expert row reorder). The optimized path applies to one sequence of at least 1,024 rows with three group-64 3-bit routed projections. The grouped-kernel experiment remains outside this path.

Two separate 2,048-token prompt pairs on AC also improved with the reorder alone. First text arrived in 17.11 s rather than 18.97 s for the first 2K request after startup and in 12.29 s versus 13.28 s for the second. Both eight-token completions matched.

### Recurrence and decode correctness

The pinned MLX implementation computes the projected decay and update controls at model precision before the state update. The old fused Higgs kernel promoted the inputs before these operations. The corrected Qwen4 kernel consumes the separately computed controls and retains FP32 recurrent state. A two-token BF16 regression reproduced the old error. On the real checkpoint, the sampled layer-zero recurrent state became exactly equal to the pinned reference (previous max error 0.00036478); the sampled convolution state continued to match. Teacher-forced greedy IDs improved from 7/8 to 8/8. Step-zero logit error fell from 2.125 to 1.852 maximum and from 0.382 to 0.310 RMS. Across all eight steps the worst errors remained 2.938 maximum and 0.435 RMS, above the 0.25/0.03125 limits.

With both the expert reorder and recurrent fix enabled, a fresh AC run of the same three Python prompts produced medians of **180.1 tok/s prefill, 32.1 tok/s decode, and 5.69 s to first text**. Correcting the recurrence changed the generated text on all three prompts. The exact-completion comparison in the preceding section isolates the expert reorder.

On the pinned 28-token prefill, a stage-by-stage comparison found exact incoming residual streams and mixed GDN input. The first-layer GDN output differed by 0.0078125 maximum and 0.0001335 RMS. This difference preceded the first MoE block. An internal comparison on that exact input traced the earliest difference to the layer-zero quantized QKV input projection (max 0.0078125, RMS 0.00002757). The raw emitted recurrent output then differed by 0.00003052 maximum. The native release backend source is tagged MLX v0.31.1, while the pinned Python reference uses MLX 0.32.5. An isolated affine matmul comparison on these identical inputs can test whether the backend version accounts for that first discrepancy.

The four-row discrepancy has a different origin. When replaying a seeded Rust prompt in Higgs, layer zero's width-four recurrent output and state matched serial exactly. The dense router (BF16 weight, FP32 activation) computed slightly different logits across the two input shapes. In the first traced layer, the selected experts matched but their mixing weights differed. A later residual addition retained those small differences. The isolated repair runs just the router projection on individual rows of a short window.

On AC, ten paired verifications of the first Rust window took 68.94 ms with batched routing and 74.24 ms with row-wise routing. Of the 993,280 logits in this window, 980,524 changed compared with four independent decode calls before the repair (max 5.25). All matched after the repair. Across three consecutive windows each on Rust and prose, all four full-vocabulary rows matched serial exactly in 6/6 windows. Advancing each pair of caches one more token gave another 6/6 exact full-vocabulary rows. A 74.24 ms pass emitting all four tokens would deliver 53.9 tok/s before proposal and repair costs.

The final branch binary `d9349b0942a9` measured **180.1 prefill and 32.5 decode tok/s**, with **5.68 s to first text** across three fresh 1,024/128 HTTP requests on AC. The three 128-token completions matched the preceding build with corrected recurrence. Peak MLX allocation was 14.71 GiB, and the process monitor observed zero swap growth.

### Prompt lookup with four target rows

The in-process prototype uses the existing checkpoint and its actual output head. It matches a suffix of the prompt plus generated text, proposes the three IDs that followed its previous occurrence, and verifies all four target rows in one call. On partial acceptance it restores the prior cache and replays the accepted inputs one row at a time. Timing includes matching, verification, rollback, replay, and fallback single-token passes. Each timing counts the 127 tokens generated after the common first token. Each workload used ordinary/lookup/lookup/ordinary order. All 128 output IDs matched ordinary greedy decode in every run.

| Input | Minimum match | Four-row calls | Accepted draft IDs / proposed | Restores | Median AR / lookup, tok/s |
|---|---:|---:|---:|---:|---:|
| Rust continuation, 512 prompt tokens | 2 | 33 | 65 / 99 | 17 | 29.2 / 30.4 |
| Prose continuation, 512 prompt tokens | 2 | 40 | 35 / 120 | 29 | 28.6 / 25.3 |
| Raw Python edit, 364 prompt tokens | 2 | 19 | 23 / 57 | 13 | 25.9 / 18.5 |
| Rust continuation | 5 | 21 | 39 / 63 | 11 | 32.9 / 32.1 |
| Prose continuation | 5 | 12 | 27 / 36 | 5 | 31.8 / 29.2 |
| Raw Python edit | 5 | 6 | 10 / 18 | 3 | 28.7 / 33.6 |

Both policies allowed matches up to 12 tokens. Compilation overlapped part of this exploratory series. Ordinary decode on the five-token edit control varied from 21.2 to 36.2 tok/s, and prose lookup varied from 23.7 to 34.7 tok/s. Two observations per mode cannot establish a speedup at that variability. Ordinary decode remains the server default.

A separate edit used the installed tokenizer’s chat template, disabled thinking, and prefixed the assistant reply with the beginning of the renamed definition. The 377-token prompt asked the model to rename the first function in a Python snippet and preserve the rest. With a minimum five-token suffix, the prototype verified 30 four-row windows, accepted all 90 proposed IDs, and made seven ordinary steps. After one warm-up pair, five observations per mode measured **36.35 tok/s AR** (36.23–36.51) and **57.36 tok/s lookup** (56.52–57.49), a **1.58×** gain. The 128 output IDs matched in all twelve passes. These are native subsequent-token rates on a high-copy edit, with no change to the HTTP server. The 53.9 tok/s projection above uses the measured pass time of a different window and workload.

The [native benchmark](../../../crates/higgs-models/examples/qwen4_lookup_bench.rs) uses the loaded checkpoint’s own vocabulary head. The [377-token edit fixture](../../../crates/higgs-models/tests/fixtures/qwen4/lookup-chat-edit.tokens) contains the original chat-template token IDs so the benchmark can be repeated without a tokenizer or a network connection. From the repository root, set `MODEL_DIR` to the cached checkpoint directory and run

```sh
cargo run --release -p higgs-models --example qwen4_lookup_bench -- "$MODEL_DIR" crates/higgs-models/tests/fixtures/qwen4/lookup-chat-edit.tokens
```

An independent rebuild and run of the branch example gave the following five-pair medians. On the supplied edit it produced **36.40 tok/s AR and 57.45 tok/s with lookup**. On the 512-token prose continuation it produced **36.49 and 36.32 tok/s**, respectively. The prose runs accepted 27 of 36 proposed IDs, restored the cache five times, and used 88 single-token steps. All outputs passed the example’s exact-ID assertions.

## Matching the pinned MLX prefill

On the base M4, Rust Higgs using MLX 0.32.5 matched the pinned MLX-LM reference at **every vocabulary position** on three distinct 1,024-token prompts. On the 28-token checkpoint fixture, the prompt and all seven subsequent single-token forwards also matched exactly. Each comparison covered 248,320 logits. Both maximum absolute error and RMS error were zero. The first generated IDs for the long prompts were 748, 6338 and 748.

Three operations mattered for this checkpoint.

- MLX 0.31.1 and 0.32.5 select different reduction kernels for the same quantized projection. On the layer-zero GDN input projection at 28 rows, forcing the older reduction on 0.32.5 reproduced the 0.31.1 result exactly.
- The pinned expert path sorts the routed slots by expert, reuses the permutation for the up, gate and down projections, then restores the original order before weighting. Higgs now supplies the sorted-index hint at 64 or more routed slots for single-sequence prefill with three group-64, 3-bit projections. On identical inputs, all seven measured intermediate tensors matched exactly in all 40 layers on 0.32.5.
- Scoring one row of the vocabulary head instead of the full 1K prompt changed individual logits by up to 0.0625. Scoring the final 32 actual hidden rows produced the same final logits as scoring every prompt row. Short prompts use their actual width, and autoregressive decode still scores one row.

In the matched-backend native probe, the grouped expert path alone changed median 1K prefill from **185.0 to 364.6 tok/s** across three warmed samples per mode. It used the one-row head in both arms. With the older backend, enabling the same grouped kernels explicitly increased fresh HTTP prefill from 170.2 to 332.4 tok/s in one three-prompt comparison, but the completions changed on all three prompts. The automatic path checks the linked MLX version and enables grouped prefill on 0.32.5. Set `HIGGS_QWEN4_GROUPED_PREFILL=0` before launch to run the control.

The earlier 57.45 tok/s prompt-lookup result used MLX 0.31.1. On 0.32.5, the four-row verifier needed successive single-row forwards to reproduce the serial cache and logits. All three checked four-row windows on the chat edit, plus their next-token continuations, matched after this change. Verification took 180–189 ms per window in this check. Ordinary server decode uses single-row generation.

### Standalone server on the base M4

Two independent launches of the source-linked MLX 0.32.5 Higgs server used the existing checkpoint on AC with Low Power Mode off. Each served a 128-token warm-up and the same three fresh 1,024-token prompts, requesting 128 greedy output tokens over loopback HTTP. Each of the six requests finished at the length limit. Corresponding completions matched across launches, and each first token matched the pinned reference. The server reported a peak of 14.71 GiB of MLX allocations. Neither process increased system swap.

| AC HTTP measurement | Prefill, tok/s | Decode, tok/s | Time to first visible text |
|---|---:|---:|---:|
| Previous serving build, 3 requests | 180.1 | 32.5 | 5.68 s |
| MLX 0.32.5, grouped prefill disabled, 3 requests | 172.1 | 29.3 | 5.95 s |
| MLX 0.32.5, automatic, first launch, 3 requests | 343.6 | 31.2 | 2.98 s |
| MLX 0.32.5, automatic, second launch, 3 requests | 354.2 | 32.5 | 2.89 s |
| MLX 0.32.5, automatic, all 6 requests | **348.0** | **31.4** | **2.94 s** |

The first 1K request of each process took 6.05 and 5.52 s to first text. The four subsequent requests ranged from 2.86 to 2.98 s, or 343.6–357.7 tok/s. The six-request median includes both first requests. Throughput is 1,024 input tokens divided by time to first visible text. Decode counts the following 127 output tokens. Public oMLX reports 249.6 tok/s on the same-named export and chip, and 367.4 on a sibling 3-bit export. Power settings, checkpoint revisions and timing boundaries differ or are unreported. [Same-name oMLX run](https://omlx.ai/benchmarks/performance/kkeb7esu) · [Sibling-export run](https://omlx.ai/benchmarks/performance/uftnh2mn)

The measured binary SHA-256 begins `4ed9f7b850a6` and its paired metallib begins `207d56bb06ca`. The same static model library and shaders passed the exact eight-step checkpoint, the three 1K references, and single-pass prompts of 2, 4, 7, 8, 16, 32, 33 and 65 tokens. All tested logits were equal on both sides of the short-router, expert grouping and vocabulary tile boundaries.

### Sparse attention and the 2K transition

MLX-LM starts selecting keys as soon as the cache exceeds 2,048 **tokens**, including an incomplete four-token block. The earlier Higgs path switched on the count of completed blocks, then gathered K/V and ran attention with a different reduction. On a prose prompt split into 1,024 + 1,024 + 5 tokens, the logits were exact through 2,048, then diverged by 0.515625 maximum and 0.089708 RMS at 2,053. On a separate serial continuation, the earlier implementation chose token 2604 at 2,054, while the reference chose 18008.

The corrected M4 path uses the original index-score normalization, an indexed SIMD-group matrix kernel for multirow prefill, and a single grouped-query attention call over all query heads for one-row decode. The kernel reads the immutable K/V prefix and its short tail directly. The two buffer lengths are runtime inputs, so changing the cache length reuses the compiled kernel.

The split-cache implementation matched every vocabulary logit at 20 measured frontiers. These included a Rust source prompt in 256-row chunks, prose on both sides of the 2K boundary, and Python in four 1,024-token chunks followed by a single-token append. At token positions 3,072, 4,096 and 4,097, the reference and Higgs both returned greedy IDs 328, 388 and 653, respectively. All reported maximum and RMS errors were zero. [Qwen4 inference code](../../../crates/higgs-models/src/qwen4/attention.rs) · [Pinned MLX-LM implementation](https://github.com/jundot/mlx-lm/blob/7b35ab57159442082a64f0a8282ea61b4940cd17/mlx_lm/kernels/sparse_attention.py)

A longer Python sample used eight 1,024-token chunks from the same corpus. The official checkpoint test required exact equality at the 8,192-token prompt and after appending the model's first greedy token. All 248,320 logits matched at each position, including greedy IDs 271 and 262. The pinned Python reference peaked at 10.53 GiB of MLX allocations using layer-by-layer evaluation. The reference and Higgs ran serially and the monitor recorded zero swap growth.

### Serving after the sparse-attention fix

The first packaged server with the sparse-attention fix starts with SHA-256 `91af55fd16c8`. Each prompt length had its own fresh server process and a short 128-token warm-up. These rates include loopback HTTP and tokenization. Prefill counts prompt tokens to first visible text. Decode counts the remaining 127 or 15 generated tokens.

| Input / output | Request in process | Prefill, tok/s | Decode, tok/s | First visible text |
|---|---|---:|---:|---:|
| 1,024 / 128 | First 1K | 182.7 | 28.6 | 5.60 s |
| 1,024 / 128 | Second 1K | 349.7 | 31.7 | 2.93 s |
| 1,024 / 128 | Third 1K | 340.5 | 31.8 | 3.01 s |
| 4,096 / 16 | First 4K | 193.7 | 22.1 | 21.15 s |
| 4,096 / 16 | Second 4K | 348.0 | 23.6 | 11.77 s |
| 8,192 / 16 | First 8K | 218.2 | 19.9 | 37.55 s |
| 8,192 / 16 | Second 8K | 346.4 | 21.0 | 23.65 s |

All three 1K completions matched the two earlier MLX 0.32.5 runs byte for byte. The final 1K median was 340.5 prefill and 31.7 decode tok/s. Using the same two 4K prompts in the same order, the preceding build reached 177.4 then 287.7 prefill tok/s. The sparse-attention fix improved the second request by 21.0%. The final server had zero observed swap growth in all three series. The 4K and 8K decode samples were only 15 timed tokens each. The 8K series coincided with compilation on the CPU.

The complete 4K pipeline reached 96.6% of the 360.3 tok/s public sibling-export result in its second request. Power modes, artifact revisions, output lengths and timer boundaries prevent a controlled cross-runtime comparison. [Public 4K result](https://omlx.ai/benchmarks/performance/fy9agqst)

### Clean rebuild and 128-token generations

A clean `--fresh --test` build produced executable SHA-256 `161bd6595e4c3ba1f8f71670d30219a4f438144bfe08cf3282fec491347b6803` and the same Metal library as the earlier runs. It passed the exact 4K and 8K checkpoint comparisons and the exact split-buffer kernel unit test. The benchmark ran the packaged executable after removing both the staged sources and the 3.3 GiB compiler cache.

One 128-token warm-up preceded six distinct, alternating 4K and 8K HTTP requests for 128 greedy tokens. A separate fresh launch served the three original 1K prompts after the same short warm-up. All nine returned 128 text fragments and finished at the requested length. Each median includes the first request of that length. All three 1K completions matched the previous build in both text and token IDs.

| Input / output | Prefill, tok/s | Decode, tok/s | Time to first text | Prefill, subsequent two requests |
|---|---:|---:|---:|---:|
| 1,024 / 128 | 354.5 | 32.5 | 2.89 s | 354.5–355.7 tok/s |
| 4,096 / 128 | 339.8 | 29.8 | 12.06 s | 339.8–352.9 tok/s |
| 8,192 / 128 | 330.7 | 29.9 | 24.77 s | 330.7–342.3 tok/s |

The first 4K request took 19.85 s to first text. The first 8K request followed it and took 28.19 s. Peak MLX allocation across the six requests was 15.40 GiB. System swap usage stayed flat. Before the compiler cache was removed, a disk-space guard stopped a preliminary run after two completed prompts. The figures in this table all come from the complete rerun.

### Rebuilding this configuration

Run the [pinned backend builder](../../../scripts/build_qwen4_mlx0325.sh) from the feature checkout on Apple Silicon. It builds the Rust and MLX-C fork against MLX 0.32.5 in a separate Cargo target and places the matching `higgs` executable and `mlx.metallib` together under `target/qwen4-mlx0325/`. The existing 3-bit checkpoint serves as the model input.

```sh
scripts/build_qwen4_mlx0325.sh
target/qwen4-mlx0325/higgs serve --model "$HIGGS_QWEN4_CHECKPOINT" --host 127.0.0.1 --port 19874
```

For the exact full-vocabulary regression, set `HIGGS_QWEN4_CHECKPOINT` to the snapshot and `HIGGS_QWEN4_REFERENCE` to the reference JSON, then run `scripts/build_qwen4_mlx0325.sh --test`. The local reference files under `target/qwen4-mlx0325/` cover the original 28-token prompt with seven decode appends (`reference.json`), a 4,096-token Python prompt (`reference-4k.json`) and an 8,192-token prompt plus its next greedy step (`reference-8k.json`). Both long prompts use 1,024-token chunks. Each JSON has a sibling safetensors file with its expected logits. The reference generator accepts `--low-memory` for layer-by-layer evaluation on a 32 GiB Mac. [Pinned oracle generator](../../../scripts/qwen4_checkpoint_reference.py) · [Benchmark corpus](https://github.com/jundot/omlx/blob/318f6c65e1ba74772233e67b0c0e1b094f5ba96c/omlx/admin/bench_corpora/code_python.txt)
