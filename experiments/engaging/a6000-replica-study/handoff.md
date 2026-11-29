# A6000 replication and middle-model precision

The team asked whether the hierarchy transfers from L40S to RTX A6000, and how end-to-end speed changes when the middle model uses fewer bits. The two experiments share the pinned merged implementation at `575f88a`. [Experiment protocol](protocol.md)

## Starting evidence

The merged Engaging study already measured Qwen3-8B on A6000. Across 128 GSM8K and 128 HumanEval prompts, the original q276 hierarchy completed the panel **1.125× faster in exact mode** and **1.335× faster in relaxed mode** than the corresponding direct DFlash baseline. Token-throughput ratios were 1.112× and 1.337×. These are historical controls, extracted again from the per-request outputs of allocation `30786825`. The 1.32× and 1.61× L40S result in the earlier report used separately tuned learned DFlash layers. That was a different experiment. [Historical A6000 measurements](measurements/a6000-8b-controls-reference.json)

## New experiments

**RTX A6000.** Use the same prompt IDs and stopping rules for Qwen3-8B and Qwen3-4B. Measure math, code and single-turn chat at four verification thresholds. For 8B, also vary buffer size, measure physical batch occupancy, and grade instruction following with IFEval. The primary comparisons pair total completion time by prompt against direct DFlash at the same threshold. A separate traced replay counts actual accepted draft tokens. [Protocol and job setup](protocol.md)

**Middle-model precision.** On 128 GSM8K questions, change only the weights of the full Qwen3-8B middle replica. Compare symmetric, group-128 INT4 and INT8 to the production NVFP4/A16 format and a separate dense BF16 anchor. Keep the DFlash model, vocabulary projection, final verifier, activations, and KV cache at BF16. Both integer exports passed physical packing checks for all 252 projections and used the same 276 calibration sequences. The primary L40S job passed native decoding and independent BF16 token replay across all three packed formats.

The first dense control exposed a worker-selection bug. When both checkpoints had the same path, SGLang returned its stock direct DFlash worker. Allocation `30922960` stopped during smoke. Its outputs are excluded. The corrected launcher passes the model's explicit server role, allowing genuine dense-middle hierarchy with a distinct final BF16 runner. Regression checks cover both the inner and direct roles.

## L40S precision results on GSM8K

Each entry compares all 128 questions with direct DFlash under the same outer verification threshold. Larger time ratios mean faster completion. Both the DFlash drafter and final verifier use BF16. Brackets give paired 95% intervals. The two accuracy columns use lm-eval’s strict answer metric. [Paired measurements](measurements/l40s-8b-middle.json) · [Official GSM8K scoring](measurements/l40s-8b-middle.quality.json)

| Middle weights | Exact speedup, K=48 | Relaxed speedup, K=64 and gap=1 | Strict correct, exact | Strict correct, relaxed |
|---|---:|---:|---:|---:|
| INT4 | 1.16× [1.09, 1.22] | 1.51× [1.45, 1.58] | 114/128 | 114/128 |
| NVFP4 | 1.18× [1.13, 1.23] | 1.49× [1.44, 1.55] | 114/128 | 116/128 |
| INT8 | 1.18× [1.15, 1.21] | 1.22× [1.18, 1.27] | 114/128 | 114/128 |
| BF16 (separate allocation) | 0.82× [0.79, 0.84] | 0.83× [0.80, 0.87] | 114/128 | 114/128 |
| Direct DFlash | 1.00× | 1.00× | 114/128 | 113/128 |

All three middle formats produced identical token sequences on all 128 exact runs. INT4 needed 1,013 final checks and INT8 needed 797. INT4/INT8 completion speed was 0.98× [0.93, 1.02]. Under relaxed verification the check counts converged to 584 and 565. INT4 then completed the panel 1.24× faster than INT8 [1.20, 1.27], and generated 0.12% more tokens. This combination is consistent with the cheaper 4-bit model paying off once fewer of its proposals trigger costly final corrections. The speed and accuracy results apply to this prompt panel.

All 768 instrumented responses reproduced their respective timed token sequences. Under exact verification, BF16 accepted 71.2% of proposed INT4 tokens, 74.6% of NVFP4 tokens and 92.6% of INT8 tokens. Mean accepted tokens per check were 28.6, 30.0 and 36.8. At gap 1 those acceptance fractions rose to 97.1%, 98.9% and 99.997%, with 50.8, 52.5 and 52.5 accepted tokens per check. These are surviving draft tokens and exclude replacement tokens. [Precision and acceptance figure](middle-precision-l40s.png)

The dense BF16 middle model made hierarchy slower than direct DFlash in both modes. On that same card, swapping the dense middle for NVFP4 made hierarchy 1.44× faster in exact mode and 1.79× faster in relaxed mode. Its repeated NVFP4-to-direct ratios were 1.18× and 1.49×. The dense run's client used legacy counter labels, so dense acceptance is reconstructed from verifier traces. The launcher and client now both identify the middle by its server role. [Dense control measurements](measurements/l40s-8b-dense.json)

The repository's numeric grader accepts `7.00` for a gold answer of `7`. The official strict GSM8K filter and exact-match scorer can distinguish those spellings. The direct exact run passed 118 by the repository metric and 114 under lm-eval. All table rows use the same lm-eval metric.

## RTX A6000 results on Qwen3-8B

The merged-code rerun measured **1.14× exact** [1.11, 1.17] at K=48 and **1.32× relaxed** [1.26, 1.39] at K=64 and gap 1. Direct DFlash uses the same respective threshold. The rerun used the same prompts as the earlier 1.13×/1.33× result. It checks hardware reproducibility on the existing workload. [Timings and paired intervals](measurements/a6000-8b-frontier.json)

| BF16 logit gap | Buffer cap | All 256 | GSM8K, 128 | HumanEval, 128 |
|---|---:|---:|---:|---:|
| 0 | 48 | 1.14× | 1.18× | 1.00× |
| 0 | 64 | 1.06× | 1.11× | 0.92× |
| 0.25 | 64 | 1.25× | 1.35× | 0.99× |
| 0.5 | 64 | 1.29× | 1.40× | 1.01× |
| 1 | 64 | 1.32× | 1.43× | 1.05× |

GSM8K accounts for most of the overall time saved. On HumanEval alone, the gap-1 interval is 1.00–1.11× (unrounded lower bound 0.996). On GSM8K the corresponding interval is 1.35–1.51×. The exact K=48 and relaxed K=64 hierarchy each passed 113/128 GSM8K items under the strict lm-eval scorer, matching their direct baselines. Accuracy inference uses paired score changes across the full threshold sweep. [GSM8K quality](measurements/a6000-8b-frontier.quality.json)

On the original HumanEval tests, exact K=48 and relaxed K=64 hierarchy each passed 95/128, versus 96/128 for each matched direct baseline. On the expanded HumanEval+ checks, the canonical implementation of HumanEval/32 failed the reference check, leaving 127 eligible tasks. Exact K=48 and exact direct each passed 82/127. At gap 1, hierarchy passed 81/127 and direct passed 84/127. Three tasks flipped from pass to fail and none flipped the other way. The observed difference was −2.36 percentage points (paired bootstrap interval −5.51 to 0.00). The conservative one-sided lower bound was −6.75 points. A one-point code-quality loss is compatible with these results. [Expanded code grades](measurements/a6000-8b-evalplus.json)
