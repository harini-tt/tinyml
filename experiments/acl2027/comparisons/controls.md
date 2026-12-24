# Additional Qwen3-8B controls

All comparisons use a single request on an L40S. The Standard panel has 128 GSM8K, 128 HumanEval, 128 MBPP and 80 chat prompts. The 384 math and code prompts have automated grades. We report total generated tokens divided by total generation time, including prefill and excluding initialization, warmup and grading. Completion speed is baseline time divided by method time on the same prompts. Each interval resamples prompts 5,000 times within task, pairing methods and keeping the three seeds of a sampled prompt together. These intervals capture prompt variability. Each greedy timing is a single pass through the panel.

## DLoop and tuned DFlash

Exact DFlash-based STEVE finished **1.33× as fast as linear DLoop** [1.30, 1.36] and **1.31× as fast as tuned DFlash** [1.28, 1.35]. Against DLoop the gains were 1.26× on GSM8K, 1.37× on HumanEval, 1.43× on MBPP and 1.34× on chat. It reduced BF16 checks from 16,050 to 4,456. Total generated lengths differed by less than 1%.

| Greedy decoder | Seconds | Tok/s | Tokens/check | Graded passes / 384 | Identical to BF16 / 464 |
|---|---:|---:|---:|---:|---:|
| Tuned DFlash | 519.65 | 149.03 | 4.28 | 306 | 305 |
| DLoop, single stage | 518.57 | 149.34 | 4.70 | 306 | 305 |
| Linear DLoop | 525.52 | 147.38 | 4.80 | 306 | 308 |
| STEVE, exact | 395.96 | 194.48 | 17.18 | 305 | 307 |
| STEVE, one nat | 290.60 | 271.07 | 45.93 | 301 | 223 |
| Standalone INT8 | 290.85 | 264.56 | 4.29 | 308 | 308 |
| Standalone NVFP4 | 211.65 | 373.55 | 4.36 | 314 | 153 |

A check is a final-verifier decode pass, using BF16 for the first five rows and the indicated precision for the last two. Tokens/check includes corrections and excludes the first token from prefill. The exact policy follows the in-run BF16 argmax. Independent greedy decoding can produce different sequences across execution shapes. The last column compares full token sequences with the archived greedy BF16 run.

The trained DLoop gate extended 498 of 16,050 rounds (3.1%) beyond the initial block at threshold −0.5. Relative to the same trained head run as a single stage, the number of BF16 checks fell 2.1% and total time rose 1.3%. This small timing difference includes gate synchronization, per-round logging and implementation overhead. The strongest controlled result is the gap between STEVE and both BF16 baselines.

We used an SGLang port of the [NAVER linear decoder](https://github.com/naver-ai/DLoop/blob/307c88088644ee48152b996a2f7da22dba1714b0/eval/linear_decode.py) with at most 16 extra stages. On the pilot, a separate reference forward pass reproduced 387/387 gate decisions, 380/380 selected lengths and 5,624/5,805 proposed tokens. With the gate forced closed, all twelve smoke outputs matched stock single-stage decoding. The comparison covers this port, checkpoint and gate. The [two-device follow-up](loop-sweep/RESULTS.md) tests six thresholds without per-round logging. Tree verification remains untested.

[Greedy summaries](analysis/d/aggregate.csv) · [Paired intervals](analysis/d/paired.csv) · [Gate counts](analysis/d/stages.csv) · [Agreement](analysis/d/loop_and_agreement.csv)

### Checking the baseline

We used the [authors' linear evaluation setting](https://github.com/naver-ai/DLoop/blob/307c88088644ee48152b996a2f7da22dba1714b0/README.md#-evaluation) with the trained Qwen3-8B DLoop-DFlash drafter. The gate sums the 15 top-token log probabilities. A threshold of −0.5 requires a geometric mean top probability of at least 96.72%. The default CLI setting of +1 disables looping. The [reference pilot](analysis/d/reference-pilot-summary.json) checks the draft model on the same prefixes as our implementation. It covers four prompts, including four rounds that extended beyond one stage. Of 5,805 proposed tokens, 181 differed. No gate decision or chosen length differed.

| Task | Extended rounds | DLoop vs tuned DFlash | Exact STEVE vs DLoop |
|:--|--:|--:|--:|
| GSM8K | 332/3,792 (8.76%) | 1.20× | 1.26× |
| HumanEval | 63/1,220 (5.16%) | 0.95× | 1.37× |
| MBPP | 33/941 (3.51%) | 0.97× | 1.43× |
| Chat | 70/10,097 (0.69%) | 0.91× | 1.34× |
| Math and code | 428/5,953 (7.19%) | 1.11× | 1.31× |
| All | 498/16,050 (3.10%) | 0.99× | 1.33× |

Chat accounts for 62.9% of verification rounds. On GSM8K the trained checkpoint and gate together achieved 1.20× relative to tuned direct DFlash. Enabling the gate alone on the trained checkpoint gave 1.02×. Excluding chat, exact STEVE still finished 1.31× as fast as DLoop (paired interval 1.27–1.35×).

The original timed SGLang port used a BF16 drafter with synchronous gating and per-round logging. STEVE pipelines the INT4 drafter and replica. Both use a BF16 final target. This comparison measures implemented systems. The [upstream benchmark](https://github.com/naver-ai/DLoop/blob/307c88088644ee48152b996a2f7da22dba1714b0/eval/benchmark.py) averages per-request decode time per token. We use total generation time including prefill. Giving prompts equal weight by averaging time per output token, still including prefill, gives 1.32× for exact STEVE over DLoop.

The [gate replay](gate_audit.py) uses [first-stage scores](analysis/d/gates.csv) recorded at −0.5. Moving the threshold to −1, −2, −4 or −8 would admit 4.65%, 6.96%, 11.24% or 19.79% of the same first stages. These counts condition on observed histories. In the [follow-up](loop-sweep/RESULTS.md), we selected −1 on 58 separate calibration prompts and timed all 464 Standard prompts without per-round logging. Exact STEVE ran 1.33× as fast as calibrated linear DLoop [1.30, 1.36] and 1.31× as fast as the single-stage control [1.28, 1.34]. A tree variant requires a separate comparison.

## Sampling with alternative final verifiers

At temperature 1, each method used the same INT4 DFlash drafter, W8 draft head, full vocabulary and three seeds. The two standalone models verified in their own precision. STEVE used the 4-bit replica with one nat of slack and a final BF16 check. We measured forward KL from BF16 to each method by evaluating all conditional distributions at the same BF16-sampled histories and summing across the response.

| Final verification | Seconds, all seeds | Tok/s | Graded passes / 1,152 | KL, nats/response | Peak decode GiB |
|---|---:|---:|---:|---:|---:|
| NVFP4 | 705.84 | 342.28 | 916 | 3.360 | 10.4 |
| INT8 | 977.76 | 245.68 | 916 | 0.132 | 13.3 |
| STEVE, one nat | 907.42 | 265.67 | 920 | 1.606 | 28.0 |

STEVE completed the suite **1.08× as fast as INT8** [1.05, 1.11]. The advantage was largest on chat (1.12×). On the three graded tasks together the ratio was 1.02× [0.99, 1.06], including 0.90× on MBPP. The pass-rate difference was +0.35 percentage points against each standalone verifier, with intervals of [−1.65, +2.34] against INT8 and [−2.08, +2.60] against NVFP4. The peak for each arm is the largest sampled decode memory across its runs.

Relative to standalone NVFP4, STEVE retained 77.8% of completion speed and reduced forward KL **52.2%** [49.0%, 55.9%]. Giving the replica BF16 prompt state alone lowered the estimated KL from 3.360 to 2.579. Verification then reduced the remaining divergence by 37.7% [34.4%, 41.4%]. The corresponding replay measurements for NVFP4 and STEVE matched the prior study on all 1,392 histories. The observed speed and task scores do not establish superior fidelity to INT8, which had the lowest KL and used less memory.

### Why a single average KL can favor a different deployment

An offline calculation used the full-sequence likelihoods of both quantized models on the same BF16 samples. A server routing each request independently with equal probability to two warm standalone pools would have an estimated 1.08× [1.05, 1.10] completion rate relative to STEVE and a forward KL of 0.297 [0.257, 0.338] nats per response. Even the plug-in upper bound from the individual KLs was 0.786. The calculation assumes no queuing, model loading, routing overhead or change in utilization. The router was not benchmarked on hardware.

A per-request mixture benefits when one component assigns high probability to a trajectory the other component misses. It still allows large errors on individual next-token probabilities. For a paper claim about per-prefix fidelity, use the explicit local guarantee and stop-token treatment. For a claim about average distributional fidelity, include the INT8 and mixture comparisons. Standalone INT8 is a particularly strong control for greedy decoding, where its elapsed time was within 0.1% of relaxed STEVE.

[Sampling summaries](analysis/v/aggregate.csv) · [Paired intervals](analysis/v/paired.csv) · [KL decomposition](analysis/v/decomposition.csv) · [Projected routing](analysis/v/routing.csv) · [Offline protocol](offline-plan.md)
