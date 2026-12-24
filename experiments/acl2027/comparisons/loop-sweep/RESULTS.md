# Does tuning linear DLoop change STEVE’s advantage?

**Exact STEVE completed the 464 prompts 1.33× as fast as calibrated linear DLoop** (paired 95% interval 1.30–1.36×). This reduced total time by 24.7%. Both decoders used Qwen3-8B as the BF16 final verifier at temperature zero and batch size one. The speedup persisted on all four benchmarks and on the 384 math and code prompts alone (1.302× [1.269, 1.335]).

## Results on Standard

| Decoder | Seconds | Tokens/s | BF16 checks | Tokens/check | Pass / 384 | Greedy matches / 464 |
|---|---:|---:|---:|---:|---:|---:|
| Exact STEVE (K = 48) | 389.03 | 197.94 | 4,456 | 17.18 | 305 | 307 |
| Linear DLoop, calibrated (−1) | 516.85 | 150.18 | 15,943 | 4.84 | 304 | 308 |
| Linear DLoop, published (−0.5) | 517.61 | 149.63 | 16,050 | 4.80 | 306 | 308 |
| Linear DLoop, −0.5 with logging | 518.22 | 149.45 | 16,050 | 4.80 | 306 | 308 |
| DLoop drafter, looping disabled | 509.56 | 151.98 | 16,387 | 4.70 | 306 | 305 |

Seconds are the mean of the two complete suite times. Each time sums request generation latencies including prefill, excluding warm-up, process startup and grading. Throughput divides total output tokens by total generation time. Tokens/check counts committed tokens, including corrections, after the first token from prefill. Greedy matches count token-identical sequences relative to the archived standalone BF16 run. All five arms reproduced the same outputs and check counts across cards. Each prompt counts once in the grades.

| Task | Prompts | DLoop (s) | STEVE (s) | STEVE speedup [95% interval] | Passes, DLoop / STEVE |
|---|---:|---:|---:|---:|---:|
| GSM8K | 128 | 123.73 | 98.93 | 1.251× [1.206, 1.297] | 118 / 118 |
| HumanEval | 128 | 42.83 | 31.34 | 1.367× [1.307, 1.430] | 95 / 97 |
| MBPP | 128 | 33.53 | 23.39 | 1.433× [1.358, 1.510] | 91 / 90 |
| MT-Bench | 80 | 316.76 | 235.37 | 1.346× [1.303, 1.390] | — |

STEVE passed 4 graded prompts that calibrated DLoop missed. Calibrated DLoop passed 3 that STEVE missed. The grades support a descriptive comparison. We did not test statistical equivalence. Exact mode enforces the BF16 argmax at each position during verification. Execution shape can affect greedy outputs.

## Threshold and logging controls

We selected the lowest geometric mean time across devices on a separate calibration panel of 16 GSM8K, 16 HumanEval, 16 MBPP and 10 Alpaca prompts. Standard uses MT-Bench for chat. The MBPP and Alpaca prompts come from the previous transfer set, so those 26 prompts are no longer held out for this tuned comparison. All 348 prompt–gate pairs produced identical token sequences and check counts across the two GPUs.

| Gate | A (s) | B (s) | Geometric mean (s) | Checks per card |
|---:|---:|---:|---:|---:|
| -0.25 | 78.675 | 76.325 | 77.491 | 2,427 |
| -0.5 | 78.484 | 76.104 | 77.285 | 2,415 |
| -0.75 | 78.496 | 76.171 | 77.325 | 2,412 |
| -1 | 78.266 | 76.054 | 77.152 | 2,404 |
| -2 | 79.017 | 76.618 | 77.808 | 2,413 |
| -4 | 79.807 | 77.444 | 78.616 | 2,414 |

The −1 gate won on each device. It reduced time relative to −0.5 by 0.17% on calibration and 0.15% on Standard. The Standard speed ratio was 1.0015× [0.9958, 1.0084]. It saved 107 BF16 checks on Standard. The published gate extended 498 of 16,050 rounds (3.10%). The trace contains only decisions taken at −0.5. The other rows of [the gate replay](default-trace.csv) apply different cutoffs to the same first-stage scores. They do not measure the extension rate along new histories.

| L40S | Single stage (s) | −0.5 silent (s) | −0.5 logged (s) | −1 silent (s) | STEVE (s) | STEVE vs −1 |
|---|---:|---:|---:|---:|---:|---:|
| A | 516.08 | 526.12 | 526.52 | 525.18 | 394.67 | 1.3307× |
| B | 503.05 | 509.10 | 509.92 | 508.52 | 383.39 | 1.3264× |

Removing per-round logging reduced time by 0.12% in aggregate. The logged control and silent path produced identical outputs and check counts for all 928 paired requests. The silent path preserves the scalar synchronization used for the gate. The speed ratio was 1.0012× [1.0009, 1.0014]. The paired prompt interval does not capture run-to-run timing variability.

STEVE ran 1.331× [1.300, 1.362] as fast as the unlogged published gate, and 1.310× [1.278, 1.343] as fast as the trained single-stage control. Calibrated linear DLoop ran 0.986× [0.973, 0.997] as fast as that single-stage control. Looping helped the trained drafter on GSM8K (1.030×) but slowed it down on MT-Bench (0.968×). Exact STEVE was faster than calibrated DLoop on 420 of 464 prompts after averaging each prompt’s time over the two devices. STEVE reduced the number of BF16 passes versus calibrated DLoop by 72.1%. Its aggregate token throughput was 1.318× DLoop’s. Comparing the mean per-prompt time per generated token instead gives 1.319×, including prefill.

## Scope and checks

The comparison uses our SGLang port of [NAVER’s linear decoder](https://github.com/naver-ai/DLoop/blob/307c88088644ee48152b996a2f7da22dba1714b0/eval/linear_decode.py), a BF16 DLoop-DFlash drafter, 15 proposals per stage, and at most 16 additional stages. Exact STEVE uses a pipelined INT4 DFlash drafter and a four-bit target replica with early verification. Drafter precision and scheduling differ, so the speedup measures the complete implementations. The single-stage control uses the DLoop-trained checkpoint and differs from the separately tuned direct DFlash baseline.

Each worker passed six smoke configurations and five four-task pilot configurations. Forced looping exercised the full depth. Forcing the gate closed reproduced the native single-stage outputs. The separate reference pass matched 387/387 gate decisions, 380/380 draft lengths and 5,624/5,805 proposed tokens on the four-prompt pilot. No per-round files were produced by the silent arms. The two cards ran the same arms in reverse order. Worker B started the fixed single-stage control after its calibration finished, while A was still calibrating. Selection used only calibration times. No threshold-dependent evaluation started before selection.

The 95% intervals resample prompts within task 10,000 times, retaining both cards and all arms together. The estimand is the ratio of summed generation times. The intervals condition on these two devices and the selected gate. Repeated devices do not double the prompt count. GSM8K uses the project's answer parser. HumanEval and MBPP reuse sandbox grades only when the generated program, test harness and image digest all match.

## Is tree verification worth testing?

Yes, for claims against the strongest DLoop system. [DLoop Table A9](https://arxiv.org/pdf/2610.07659#page=21) reports 4.71× over autoregressive decoding for linear DLoop and 6.62× for DLoop with DDTree on Qwen3-8B with DFlash. Their H100 study uses a different suite and timing protocol. The ratio of those published averages is 1.41, large enough to motivate a matched L40S test. It cannot predict a winner here.

Start with the [released DDTree configuration](https://github.com/naver-ai/DLoop#-evaluation) (256 nodes, 64 per additional stage, gate −0.5) and validate the branch attention mask, accepted path, rollback and cache positions against the reference. Compare against the linear port with the same trained checkpoint, BF16 target and batch-one inputs. Measure tree construction and target verification in the timed path. Compare a smaller tree budget on calibration if the published setting is expensive on L40S. Freeze the configuration before Standard. No tree results are included in this sweep.

## Reproduction

[Protocol](protocol.md) · [GPU reproduction](run.md) · [Request-level numeric data](requests.csv) · [Calibration](calibration.csv) · [Per-arm summaries](timing.csv) · [Paired comparisons](paired.csv)

The numeric release excludes prompts, generated text, worker identities and credentials. With Python 3.12 and NumPy, run `python -m experiments.acl2027.loop_analysis <results-directory>` from the repository root to reproduce the timing and bootstrap tables from calibration.csv and requests.csv.
