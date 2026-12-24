# DDTree on Qwen3-8B and one L40S

**Exact STEVE completed the 464 Standard prompts in 386.6 seconds, compared with 599.9 for the DDTree reference implementation.** This corresponds to 1.55× completion speed (paired 95% interval 1.51–1.60×) and 1.52× the token rate. STEVE passed 305 of 384 graded prompts and DDTree passed 307. The paired difference was −0.52 percentage points (−1.82 to +0.78). The two methods returned identical token sequences on 309 of 464 prompts. Exact verification uses the BF16 argmax in each decoder's own forward pass.

| Runtime | Method | Time (s) | Tokens/s | BF16 checks | Tokens/check | Pass / 384 |
|---|---|---:|---:|---:|---:|---:|
| SGLang | STEVE, exact | 386.64 | 199.16 | 4,456 | 17.18 | 305 |
| SGLang | Linear DLoop | 514.27 | 150.60 | 16,050 | 4.80 | 306 |
| Transformers | DDTree + DLoop | 599.89 | 130.68 | 10,500 | 7.42 | 307 |
| Transformers | Linear DLoop | 615.70 | 127.20 | 15,921 | 4.89 | 310 |

## What the tree changed

Within the authors' Transformers implementation, the tree reduced BF16 checks by 34.0% and increased committed tokens per check from 4.89 to 7.42. The cost of each round rose. End-to-end time per check, including drafting and an amortized share of prefill, rose from 38.7 to 57.1 ms. Overall speed improved by 1.026× (1.002–1.049×). The gain was concentrated in chat. Across the three graded tasks together the tree ran at 0.944× (0.928–0.960×) the speed of linear DLoop.

| Workload | DDTree / reference linear | STEVE / DDTree |
|---|---:|---:|
| GSM8K | 0.94× | 1.59× |
| HumanEval | 0.96× | 1.70× |
| MBPP | 0.96× | 1.76× |
| Chat | 1.09× | 1.50× |
| Pooled | 1.03× | 1.55× |

The two SGLang systems give a separate comparison at the same −0.5 linear gate. Exact STEVE ran 1.33× as fast as linear DLoop (1.30–1.36×). Linear DLoop itself ran 1.20× as fast in SGLang as in Transformers. The 1.55× result compares deployed implementations across runtimes. It does not estimate performance against a fused SGLang tree. The tree uses the released 256-node budget with up to 64 additional nodes per extension. The threshold and budgets were fixed in advance.

## Measurement

The [protocol](protocol.md) specifies software, model revisions, warmups, verification checks and stopping. Counts use returned tokens after the first token per request, divided by actual BF16 verification rounds. Completion time includes prefill and decoding to a stop token or the context cap. We exclude model loading and grading. The three scored datasets each contribute 128 prompts. Chat contributes 80 ungraded prompts. We resampled paired prompts 20,000 times within the four tasks using seed 1729. Intervals reflect prompt variation within a run. Each configuration ran on the same physical GPU. All four configurations reproduced their four pilot outputs and check counts.

See the [measurements](analysis/qwen3-8b-summary.csv), [paired intervals](analysis/qwen3-8b-paired.csv), [per-prompt records](analysis/qwen3-8b-requests.csv) and [scores](analysis/grade/tree/accuracy.csv). See the [reproduction guide](../reproduce-studies.md).
