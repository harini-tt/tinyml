# Qwen3 scaling on one RTX PRO 6000 Blackwell Server Edition

**STEVE's advantage over direct DFlash grew at each tested size.** For exact verification, relative completion speed rose from 0.83× at 4B to 1.36× at 32B. With one nat of slack it rose from 0.86× to 1.81×. On this GPU and workload, the crossover was between 4B and 8B. STEVE was faster on every individual benchmark at 8B, 14B and 32B under both rules.

![Paired completion speed on 464 Standard prompts](scaling.png)

[Vector PDF](scaling.pdf) · [TikZ source](fig-scaling.tex) · [Protocol](protocol.md) · [Reproduction](../reproduce-studies.md)

## Main comparison

Each row compares the two methods at the same slack with the original BF16 model as final verifier. Completion speed is total DFlash time divided by total STEVE time for the same 464 requests. Token rate is total returned tokens divided by total time. Scores are passes out of the 384 math and code prompts. The brackets give paired 95% bootstrap intervals.

| Qwen3 | Rule | Completion speed [95% interval] | Relative token rate | Tokens per BF16 check, STEVE / DFlash | Passes, STEVE / DFlash | Peak GiB, STEVE / DFlash |
|---|---|---:|---:|---:|---:|---:|
| 4B | Exact | 0.83× [0.79, 0.86] | 0.82× | 15.06 / 4.09 | 297 / 296 | 14.54 / 11.49 |
| 4B | One nat | 0.86× [0.81, 0.93] | 0.84× | 34.04 / 4.43 | 293 / 294 | 15.10 / 11.49 |
| 8B | Exact | 1.15× [1.12, 1.18] | 1.13× | 17.18 / 4.33 | 308 / 307 | 25.11 / 20.17 |
| 8B | One nat | 1.40× [1.36, 1.44] | 1.40× | 46.12 / 4.73 | 304 / 303 | 25.64 / 20.17 |
| 14B | Exact | 1.26× [1.23, 1.29] | 1.26× | 15.83 / 4.06 | 300 / 300 | 42.00 / 33.98 |
| 14B | One nat | 1.63× [1.57, 1.69] | 1.62× | 43.40 / 4.42 | 299 / 294 | 42.00 / 33.59 |
| 32B | Exact | 1.36× [1.32, 1.40] | 1.37× | 15.05 / 3.99 | 332 / 334 | 86.83 / 68.80 |
| 32B | One nat | 1.81× [1.76, 1.86] | 1.78× | 46.20 / 4.50 | 333 / 332 | 86.36 / 68.77 |

The 32B one-nat run took 501.7 seconds versus 907.4 for DFlash, a 44.7% reduction. It returned 75,454 tokens versus 76,566. The 1.78× token-rate gain shows that little of the completion gain came from shorter answers. Under exact verification STEVE returned slightly more tokens and still cut total time from 1,010.4 to 744.7 seconds.

## What changes with size

At 4B and 32B, exact STEVE committed almost the same number of tokens per BF16 verification (15.06 and 15.05). The difference is the relative cost of a round. Divide end-to-end time, including prefill, by the number of BF16 checks. At 4B, the hierarchy spent 4.48 times as long per check as DFlash and used 27.0% as many checks. At 32B, the cost ratio fell to 2.75 while STEVE used 26.8% as many checks. Dividing the check-count ratio by the cost ratio recovers the completion speedup. At one nat, both effects helped. From 4B to 32B, the check-count ratio rose from 7.88 to 10.42 and the cost ratio fell from 9.13 to 5.76.

The gain from 8B to 32B is visible on the same prompts. The ratio of their respective speedups, 32B divided by 8B, was 1.179 [1.145, 1.215] under exact verification and 1.291 [1.243, 1.341] at one nat. These are comparisons of complete deployments. Drafter training, block length and replica calibration vary across sizes. The data establish how the relative costs change. Identifying a memory bandwidth or compute bottleneck would require separate profiling.

## Workload breakdown

Entries give completion speed relative to direct DFlash under exact / one-nat verification.

| Qwen3 | GSM8K | HumanEval | MBPP | Math and code pooled | Chat |
|---|---:|---:|---:|---:|---:|
| 4B | 1.05 / 1.26 | 1.02 / 1.09 | 1.04 / 1.04 | 1.04 / 1.18 | 0.73 / 0.73 |
| 8B | 1.35 / 1.45 | 1.13 / 1.31 | 1.26 / 1.35 | 1.29 / 1.40 | 1.06 / 1.40 |
| 14B | 1.38 / 1.64 | 1.42 / 1.44 | 1.44 / 1.52 | 1.40 / 1.57 | 1.17 / 1.68 |
| 32B | 1.48 / 1.81 | 1.58 / 1.74 | 1.44 / 1.56 | 1.49 / 1.75 | 1.26 / 1.87 |

At 4B and one nat the 80 chat requests accounted for 58.7% of DFlash time. STEVE saved 9.5 seconds on the 384 graded requests and spent 33.4 additional seconds on chat. At 32B the same 80 chat prompts took 256.0 seconds with STEVE and 478.7 with DFlash.

## Quality and grading sensitivity

Aggregate pass differences ranged from −2 to +5 questions. Every paired aggregate 95% interval includes zero. At 32B and one nat STEVE gained six GSM8K answers, lost six HumanEval programs and gained one MBPP program relative to DFlash. These task-level differences are exploratory. No quality score was assigned to chat. Exact verification requires agreement with the BF16 argmax in the current forward pass. The two exact decoders produced identical sequences on 349, 319, 357 and 311 of 464 prompts respectively as size increased.

The primary grades use the team's existing parser, which requires a numeric answer following the final four hashes. A post hoc sensitivity check allowed a closing LaTeX delimiter or a final numeric boxed answer. On 14B, exact STEVE and DFlash rose from 99 and 100 to 118 and 117 out of 128 on GSM8K. At one nat the corresponding change was from 98 and 92 to 120 and 117. No other size gained a correct answer under the extra rules. The low strict 14B math score is largely a formatting effect. All primary tables retain the original parser. See the [format audit](analysis/gsm8k-format.csv) and [affected prompts](analysis/gsm8k-format-rows.csv).

## Reproducibility

One physical 96 GB GPU ran every measurement sequentially at batch one. The reported peak is total device memory sampled via NVML every 50 ms across initialization, warmup and generation. The worker exposed 97,887 MiB. At peak measured usage, about 8.8 GiB remained free. The 32B configuration used no CPU offload or model sharding. All targets and KV caches used BF16, with thinking disabled, greedy decoding and a 1,024-token limit including the prompt. We used the paper's fixed direct INT8 and hierarchical INT4 drafters, W8 draft projection, shared prefill in STEVE, exact cap 48 with early verification and relaxed cap 64. The final BF16 verifier was unchanged. The DeepSeek 14B drafter uses a seven-position block. We used its first six predictions in both methods. Other drafters use 16 positions. See the protocol for checkpoint sources and quantization details.

All 16 configurations passed 12 synthetic smoke cases and a four-task 12-prompt pilot. Those 192 pilot results matched the tokens and check counts at the start of the full jobs. The 7,424 timed completions use 464 unique prompts. Each timing includes prefill and generation, with loading, warmup, auditing and grading excluded. Tokens per check count returned tokens after the first prefill token, including retained BF16 corrections. Prompt-paired intervals use 20,000 resamples within benchmark with seed 1729, carrying the same indices through the cross-size comparison. They quantify prompt variation in one run per configuration. Rankings and thresholds may change on different GPUs, workloads or batch sizes.

[Measurements](analysis/summary.csv) · [Paired comparisons](analysis/paired.csv) · [Size contrasts](analysis/size-contrasts.csv) · [Per-prompt records](analysis/requests.csv)
