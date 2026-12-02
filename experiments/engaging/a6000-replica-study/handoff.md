# A6000 replication and middle-model precision

The team asked whether the hierarchy transfers from L40S to RTX A6000, and how end-to-end speed changes when the middle model uses fewer bits. The measurements below use the merged implementation at `575f88a`. While the runs were in progress, the team merged its MLSys paper suite at `33f1b55`. It changes the decoder, evaluation panels and batch schedule. [Experiment protocol](protocol.md) · [Updated team specification](https://github.com/harini-tt/tinyml/blob/33f1b5582c176e47d38a50320111cd06d63aa4b5/HANDOFF.md)

**Primary baseline.** Stock DFlash uses its released BF16 learned drafter to propose tokens directly to the BF16 Qwen target under exact verification. Hierarchy keeps the same BF16 target and adds the middle model. The table compares the time stock DFlash took to finish the same prompts with the time hierarchy took. A speedup above 1 favors hierarchy. Relaxed hierarchy uses a one-nat acceptance threshold and can change the answer.

| Production NVFP4 middle · math and code, 256 | Exact hierarchy / stock DFlash | Relaxed hierarchy / stock DFlash |
|---|---:|---:|
| RTX A6000, Qwen3-8B | 1.14× [1.10, 1.17] | 1.42× [1.38, 1.46] |
| RTX A6000, Qwen3-4B | 0.87× [0.84, 0.90] | 1.12× [1.08, 1.16] |
| L40S, Qwen3-8B | 1.11× [1.07, 1.15] | 1.47× [1.43, 1.51] |
| L40S, Qwen3-4B | 0.98× [0.94, 1.02] | 1.22× [1.17, 1.26] |

The primary item 8 precision sweep ran on **L40S**. Across 128 GSM8K questions its relaxed INT4, NVFP4, INT8 and FP8 hierarchies achieved 1.65×, 1.63×, 1.34× and 1.34× stock DFlash completion speed. On RTX A6000 the corresponding INT4, NVFP4 and INT8 ratios were 1.52×, 1.48× and 1.24×. Each comparison uses stock DFlash from the same allocation. Later tables also compare with directly relaxing DFlash to isolate what the middle model adds. [L40S precision data](measurements/l40s-8b-middle-fp8.json) · [A6000 precision data](measurements/a6000-8b-middle.json)

### Matched-threshold DFlash control

On RTX A6000, math benefited most from the extra verifier. For Qwen3-8B, relaxed hierarchy also improved chat completion speed. For Qwen3-4B, direct DFlash was competitive on chat and faster on code. Each number below is direct DFlash completion time divided by hierarchy completion time at the same verification threshold. Exact uses K=48, relaxed uses K=64 and gap 1.

| RTX A6000 workload | 8B exact | 8B relaxed | 4B exact | 4B relaxed |
|---|---:|---:|---:|---:|
| Math and code combined, 256 | **1.14×** | **1.32×** | **0.87×** | **1.08×** |
| GSM8K math, 128 | 1.18× | 1.43× | 0.91× | 1.20× |
| HumanEval code, 128 | 1.00× | 1.05× | 0.76× | 0.85× |
| MT-Bench first-turn chat, 40 | 0.65× | 1.22× | 0.52× | 0.98× |

On the same combined panel, L40S reached 1.11× exact and 1.38× relaxed for 8B, and 0.98× exact and 1.19× relaxed for 4B. The original A6000 expectation of about 1.1× exact and 1.3× relaxed held for 8B. On 4B, adding the middle model slowed exact completion on both code and math. [8B comparison](measurements/cross-gpu-8b-frontier.json) · [4B comparison](measurements/cross-gpu-4b-frontier.json)

Against plain BF16, relaxed 4B hierarchy passed 111 versus 115 strict math questions and 79 versus 80 expanded code tasks. In the 4B unchecked run, allowing the quantized replica to make the final decision brought the highest speed and 75 expanded code passes.

For the L40S middle-weight experiment on GSM8K, INT4 and INT8 completed exact decoding at similar speeds. Under the relaxed policy, INT4 finished 1.24× faster than INT8 [1.20, 1.27]. Both scored 114/128, with three tasks gained and three lost by INT4.

| Team task | Verified results | Remaining work |
|---|---|---|
| 6 · Replicate on RTX A6000 | 8B and 4B math, code and chat timings, GSM8K grades and original/expanded HumanEval grades. The 8B math/code threshold sweep used identical engine and benchmark sources on both cards. Both cards have 8B and 4B chat timing, and native A6000 acceptance traces cover math, code and chat for both models. The 8B buffer sweep covers five caps, the exact batch sweep covers occupancies 1, 2, 4 and 8, and all seven IFEval conditions have official grades. | The L40S 4B direct DFlash gap-0.25 arm failed independent BF16 replay. Standard, the 39-configuration batch sweep and the calibration control are complete. The OOD input is verified and its smoke test and both benchmark jobs were submitted December 1. The team now names Llama-3.1-8B-Instruct and Gemma-4-12B-IT for its four-model study. Only the Qwen models have reported A6000 results here. |
| 8 · Vary middle-model precision on one benchmark | On L40S, all 128 GSM8K prompts completed with INT4, NVFP4, INT8, FP8 and dense BF16 middle weights under both exact and relaxed verification. A second L40S crossed INT4 and INT8 with both caps and thresholds. Relaxed INT4 completed the panel 1.23× faster than INT8 at each buffer size. INT4, NVFP4, INT8 and dense BF16 also completed on RTX A6000. | Complete for the requested GSM8K-only comparison. A sweep with the paper’s W8 projection and INT4 learned drafter across Standard and OOD is still outstanding. |

### Item 6 scope audit against current main

The December 1 main revision `c054483` requests the unified Qwen3-8B 12-arm serial suite and batch sweep on RTX A6000. The four-model L40S study is item 1. The serving code, worker plugin, experiment configuration and evaluation scripts are unchanged from the `33f1b55` archive used for the A6000 jobs. The study file is identical after substituting the GPU name. It uses greedy decoding with thinking disabled, a 1,024-token sequence budget, the W8 replica vocabulary projection and the INT4 learned hierarchy drafter. The serial hierarchy uses shared BF16 prefill, K=48 with early risk for exact and K=64 for δ=1. The paper's fixed-round batched worker uses three exact or four relaxed rounds with shared prefill disabled. [Item 6 and reproduction commands](https://github.com/harini-tt/tinyml/blob/c054483ec6a420cdef30ebe9794a9cfda552215c/HANDOFF.md) · [Native runner](https://github.com/harini-tt/tinyml/blob/c054483ec6a420cdef30ebe9794a9cfda552215c/sglang_engine/exp2_runner.py)

| Input | Serial suite | Batch suite at B=1, 2, 4, 8 |
|---|---|---|
| Standard | 464 prompts × 12 paper configurations, complete | 256 prompts × 35 paper configurations plus four stock DFlash controls, complete |
| Untouched OOD | 320 prompts × 12 configurations, complete | 192 prompts × 35 paper configurations plus four stock controls, complete |
| Calibration control | 128 in-calibration prompts × six published configurations plus stock DFlash, complete | No calibration batch sweep in the team's protocol |

For each completed configuration, the audit matched its recorded parameters to the current runner's configuration, checked the ordered prompt IDs against the locked input or its prescribed batch subset, and verified the hash of the successful native output records. All 1,856 Standard serial and 3,840 Standard batched hierarchy replays reproduced the timed outputs. The paper’s original Modal CPU worker independently regraded all 3,072 Standard and 140 calibration code completions. Every pass/fail decision agreed with the local Python 3.12 grader on the same timed output. The recovered OOD inputs and OOD code grading also use the original Modal worker. [Per-configuration grading comparison](measurements/a6000-paper-code-grader-parity.json) [Standard figure and its data](../../../poster/a6000_replica/) · [Grading protocol](protocol.md)

### December 1 OOD replication

Harini's builder and the original Modal CPU grader reproduced the paper's 320-prompt OOD manifest. Its SHA-256 begins `99fc0dd0f8a72045`. The serial panel has 128 SVAMP math questions, 128 BigCodeBench code tasks, 32 chat prompts and 32 translation prompts. The paper's batch subset has 192 prompts. Thirty-two chat prompts are shared with Standard. [Manifest lock](measurements/ood-manifest-lock.json) · [Run and grading protocol](protocol.md)

On December 1, Slurm accepted A6000 smoke job `31184526`. The 12-configuration serial job `31184527` and the 39-configuration batch job `31184528` each request one A6000 and depend on the smoke test passing. Both include stock DFlash on the same BF16 Qwen3-8B target. At submission the smoke job was waiting for capacity. The Standard results below are from completed jobs.

### November 29 run status

Final Slurm accounting and the retrieved outputs confirm two completed follow-ups. All times are Central on November 29. The L40S precision sweep had already finished at 1:14 p.m., with 11 timed configurations and all 1,024 instrumented hierarchy outputs matching their timed tokens.

| Follow-up | Job | Final state |
|---|---:|---|
| RTX A6000, packed INT4 / NVFP4 / INT8 middle | `30924527` | Completed at 2:15 p.m. All nine configurations finished all 128 questions, and all 768 instrumented hierarchy responses matched their timed tokens. |
| RTX A6000, dense BF16 middle and NVFP4 reference | `30952429` | Slurm recorded `DEADLINE` at 2:14 p.m. The allocation never started and consumed zero GPU time. |
| L40S, Qwen3-4B chat reference | `30931253` | Completed at 4:01 p.m. Ten configurations finished 40 prompts each. All 200 instrumented hierarchy responses matched their timed tokens. Direct gap 0.25 failed its correctness check and was excluded. |

The last GPU job in the daytime window finished before the 4:14 p.m. cutoff. The cutoff job (`30936568`) exited successfully at 4:15 p.m. The final check of the daytime queue found zero active or pending study jobs.

The A6000 paper smoke retry (`31009170`) passed at 7:31 p.m. Four serial configurations processed six prompts each. Three batch configurations processed 16 prompts each and both traced hierarchies reached eight concurrent requests. The L40S FP8 study (`31002730`) finished at 8:03 p.m. after 11 timed configurations and eight instrumented replays. The A6000 dense control (`31002728`) finished at 10:13 p.m. All seven configurations completed the 128-question panel and all 512 instrumented hierarchy responses reproduced the timed tokens. The 464-prompt Standard suite began at 9:11 p.m. After the dense control finished, the independent 256-prompt batch sweep became eligible for the second slot. It includes stock DFlash at each occupancy. Standard finished at 12:22 a.m. Central on November 30, the batch sweep at 5:28 a.m., and calibration at 6:19 a.m. Slurm recorded a successful exit for each job. [Native A6000 smoke summary](measurements/a6000-paper-smoke.json)

## Verified A6000 paper replication on OOD

The OOD serial hierarchy reached 1.46× [1.41, 1.52] exact and 1.87× [1.79, 1.96] at δ = 1 versus stock DFlash. Against tuned DFlash at matching thresholds the OOD speedups were 1.36× [1.32, 1.42] and 1.58× [1.52, 1.64]. At batch 8 on the OOD subset, exact hierarchy reached 0.77× [0.71, 0.87] and relaxed hierarchy reached 0.91× [0.85, 0.99] versus stock DFlash.

| OOD benchmark | Prompts | Exact vs stock DFlash | δ = 1 vs stock DFlash | Exact / relaxed tokens per BF16 check |
|---|---:|---:|---:|---:|
| SVAMP | 128 | 1.71× [1.57, 1.88] | 2.17× [1.96, 2.41] | 22.82 / 45.31 |
| BigCodeBench | 128 | 1.44× [1.39, 1.49] | 1.66× [1.56, 1.75] | 23.47 / 42.30 |
| Chat | 32 | 1.32× [1.27, 1.38] | 1.86× [1.73, 1.98] | 12.73 / 46.81 |
| Translation | 32 | 1.63× [1.51, 1.74] | 1.78× [1.67, 1.90] | 15.77 / 22.78 |
| All OOD | 320 | 1.46× [1.41, 1.52] | 1.87× [1.79, 1.96] | 18.23 / 43.90 |

On SVAMP, stock DFlash scored 123/128, exact hierarchy scored 121/128 and relaxed hierarchy scored 123/128.

On BigCodeBench, stock DFlash scored 70/128, exact hierarchy scored 70/128 and relaxed hierarchy scored 73/128.

Exact hierarchy matched the independent plain BF16 output on 246/320 prompts. At the first differing token, 2 prompts exceeded the 0.25-nat tolerance. [All serial measurements](measurements/a6000-paper-ood.json) · [All batch measurements](measurements/a6000-paper-ood-batch.json) · [Poster figure](../../../poster/a6000_replica/)

## A6000 paper replication on Standard

All 12 configurations finished the same 464 requests at batch size one on an RTX A6000 with Qwen3-8B. The panel includes 128 GSM8K, 128 HumanEval, 128 MBPP and 80 chat prompts. Stock DFlash used its released BF16 drafter with the BF16 target. The paper hierarchy used an INT4 learned drafter and an NVFP4 middle with the same BF16 target. Speedup divides total stock DFlash request time by total hierarchy request time. Brackets give paired 95% intervals stratified by dataset. [Timings and per-dataset grades](measurements/a6000-paper-standard.json)

| Verification | Total request time | Speedup vs stock DFlash | Speedup vs tuned DFlash at the same threshold | GSM8K /128 | HumanEval /128 | MBPP /128 |
|---|---:|---:|---:|---:|---:|---:|
| Stock DFlash, exact | 586.9 s | 1.00× | — | 117 | 97 | 91 |
| Hierarchy, exact | 434.1 s | 1.35× [1.31, 1.40] | 1.26× | 120 | 96 | 92 |
| Hierarchy, gap 0.0001 | 418.7 s | 1.40× [1.37, 1.45] | 1.31× | 119 | 96 | 94 |
| Hierarchy, gap 0.5 | 395.3 s | 1.48× [1.40, 1.57] | 1.30× | 116 | 93 | 95 |
| Hierarchy, gap 1 | 325.8 s | 1.80× [1.75, 1.85] | 1.57× | 116 | 93 | 97 |

Gap 1 generated 78,692 tokens across the panel, versus 78,245 for stock DFlash. Its token-throughput ratio was 1.81×. Gap 1 passed four fewer HumanEval problems and six more MBPP problems than stock DFlash. GSM8K uses the paper’s numeric grader and the code tasks use executed tests. Chat contributes to timing only. All four instrumented hierarchy policies reproduced the corresponding timed tokens on every request (1,856/1,856). In an independent comparison with plain greedy BF16, the exact hierarchy matched all output tokens on 324/464 prompts. At the first difference on the other 140, its token fell within 0.25 nats of the independent scorer’s best on 135 prompts and farther below on five (maximum 0.75 nats). Stock DFlash had zero first differences above 0.25 nats in this run. Exact verification used the local verifier’s argmax; its acceptance checks alone do not establish token-for-token equivalence to plain BF16.

On the same Standard panel, the team's L40S tables report 1.32× exact and 1.68× gap 1 completion speed versus tuned DFlash at the matching threshold. The A6000 estimates against that control were 1.26× and 1.57×, respectively. Each speedup uses the control from its own hardware. [Published L40S Standard table](https://github.com/harini-tt/tinyml/blob/33f1b5582c176e47d38a50320111cd06d63aa4b5/experiments/tables/exp2_mlsys/table_standard_12arms.csv)

### Concurrent requests on Standard

All 39 configurations completed on a fixed subset of 256 Standard prompts. Each row uses stock DFlash on the same RTX A6000 at the same batch size as its reference. The batched hierarchy used three inner rounds for exact verification and four for relaxed verification. Numbers give completion speed with paired 95% intervals over prompt groups. [Batch measurements](measurements/a6000-paper-batch.json) · [Batch-size figure](a6000-paper-batch.png)

| Batch size | Exact | Gap 0.5 | Gap 1 |
|---:|---:|---:|---:|
| 1 | 1.15× [1.12, 1.20] | 1.39× [1.35, 1.45] | 1.39× [1.35, 1.43] |
| 2 | 1.08× [1.05, 1.11] | 1.28× [1.24, 1.33] | 1.29× [1.21, 1.34] |
| 4 | 1.00× [0.97, 1.02] | 1.14× [1.05, 1.20] | 1.21× [1.13, 1.27] |
| 8 | 0.81× [0.77, 0.85] | 0.95× [0.91, 0.99] | 0.97× [0.92, 1.01] |

At batch size 4 the relaxed hierarchy retained a speed advantage. At batch size 8 its gap-1 interval included parity, and exact hierarchy was slower. The full serial hierarchy also ran on these same 256 prompts and reached 1.80× at gap 1, compared with 1.39× for the fixed-round implementation at batch size 1. This measures the cost of switching implementations before adding concurrent requests. All 15 instrumented configurations reproduced the timed token sequences (3,840/3,840).

The seven-configuration calibration control completed on 128 prompts drawn from the calibration set. Exact hierarchy reached 1.54× stock DFlash and gap 0.5 reached 1.92×. All 384 traced responses matched. These estimates describe in-calibration performance. [Calibration control](measurements/a6000-paper-calibration.json)

## Starting evidence

The merged Engaging study already measured Qwen3-8B on A6000. Across 128 GSM8K and 128 HumanEval prompts, the original q276 hierarchy completed the panel **1.125× faster in exact mode** and **1.335× faster in relaxed mode** than the corresponding direct DFlash baseline. Token-throughput ratios were 1.112× and 1.337×. These are historical controls, extracted again from the per-request outputs of allocation `30786825`. The 1.32× and 1.61× L40S result in the earlier report used separately tuned learned DFlash layers. That was a different experiment. [Historical A6000 measurements](measurements/a6000-8b-controls-reference.json)

The original paired L40S allocation (`30786824`) used identical engine source, model weights and prompts. Exact hierarchy reached 1.15× direct DFlash on L40S versus 1.13× on RTX A6000. Relaxed hierarchy reached 1.41× versus 1.33×. Resampling the same questions across both cards puts the A6000-to-L40S ratio of speedups at 0.976 [0.949, 1.004] exact and 0.945 [0.914, 0.977] relaxed. The largest gap was on relaxed HumanEval, at 1.06× on A6000 versus 1.20× on L40S. These intervals measure variation across prompts within the two allocations. [Cross-hardware timing comparison](measurements/cross-gpu-8b-controls-reference.json)

## New experiments

**RTX A6000.** Use the same prompt IDs and stopping rules for Qwen3-8B and Qwen3-4B. Measure math, code and single-turn chat at four verification thresholds. For 8B, also vary buffer size, measure physical batch occupancy, and grade instruction following with IFEval. The primary comparisons pair total completion time by prompt against direct DFlash at the same threshold. A separate traced replay counts actual accepted draft tokens. [Protocol and job setup](protocol.md)

**Middle-model precision.** On 128 GSM8K questions, change only the weights of the full Qwen3-8B middle replica. Compare symmetric, group-128 INT4 and INT8 to the production NVFP4/A16 format and a separate dense BF16 anchor. Keep the DFlash model, vocabulary projection, final verifier, activations, and KV cache at BF16. Both integer exports passed physical packing checks for all 252 projections and used the same 276 calibration sequences. The primary L40S job passed native decoding and independent BF16 token replay across all three packed formats.

The first dense control exposed a worker-selection bug. When both checkpoints had the same path, SGLang returned its stock direct DFlash worker. Allocation `30922960` stopped during smoke. Its outputs are excluded. The corrected launcher passes the model's explicit server role, allowing genuine dense-middle hierarchy with a distinct final BF16 runner. Regression checks cover both the inner and direct roles.

## L40S precision results on GSM8K

The [item 8 poster figure and scope audit](../../../poster/middle_precision/README.md) show all four formats from one allocation. We verified that all 128 GSM8K question IDs, texts and answers match the GSM8K portion of Standard. The run kept the DFlash weights and vocabulary projection in BF16. The paper stack on main uses an INT4 DFlash drafter, W8 projection and shared prefill. The one-benchmark ablation does not establish a four-format ranking for the rest of Standard or OOD.

Each arm used the same 128 Qwen3-8B questions. Exact and relaxed hierarchy share a primary reference, stock DFlash on the BF16 target. The relaxed-DFlash column measures the additional benefit of hierarchy when both methods use the same one-nat relaxation. Brackets give paired 95% intervals, and scores use strict lm-eval. [Four-format timings](measurements/l40s-8b-middle-fp8.json) · [Dense control](measurements/l40s-8b-dense.json) · [Four-format grades](measurements/l40s-8b-middle-fp8.quality.json) · [Figure](middle-precision-l40s-fp8.png)

| Middle weights | Exact vs stock DFlash | Relaxed vs stock DFlash | Relaxed vs relaxed DFlash | Strict correct, exact | Strict correct, relaxed |
|---|---:|---:|---:|---:|---:|
| INT4 | 1.16× [1.09, 1.22] | 1.65× [1.60, 1.71] | 1.51× [1.45, 1.58] | 114/128 | 114/128 |
| NVFP4 | 1.18× [1.13, 1.23] | 1.63× [1.58, 1.69] | 1.49× [1.44, 1.56] | 114/128 | 116/128 |
| INT8 | 1.18× [1.15, 1.21] | 1.34× [1.30, 1.37] | 1.22× [1.18, 1.27] | 114/128 | 114/128 |
| FP8 | 1.14× [1.10, 1.18] | 1.34× [1.30, 1.40] | 1.23× [1.18, 1.28] | 114/128 | 114/128 |
| BF16 (separate allocation) | 0.82× [0.79, 0.84] | 0.91× [0.90, 0.91] | 0.83× [0.80, 0.87] | 114/128 | 114/128 |

On the packed allocation, stock DFlash scored 114/128 and relaxed direct DFlash scored 113/128. The dense allocation used its own direct controls.

All four packed middle formats produced identical token sequences on all 128 exact runs. INT4 needed 1,013 final checks and INT8 needed 797. INT4/INT8 completion speed was 0.98× [0.93, 1.02]. Under relaxed verification the check counts converged to 584 and 565. INT4 then completed the panel 1.24× faster than INT8 [1.20, 1.27], and generated 0.12% more tokens. This combination is consistent with the cheaper 4-bit model paying off once fewer of its proposals trigger costly final corrections. The speed and accuracy results apply to this prompt panel.

Dividing total request time by final check count gives 134 ms per check for exact INT4 and 168 ms for exact INT8. INT4 saved 20% per check but required 27% more checks. At gap 1, INT4 used 163 ms per check against 208 ms for INT8 and required only 3.4% more checks. These averages include drafting, prefill, verification and the rest of the serving loop.

In exact mode, INT4 beat INT8 on 72/128 individual requests, with a median speed ratio of 1.03×. At gap 1 it beat INT8 on 116/128, with a median ratio of 1.26×. The two relaxed engines generated identical tokens on 12 questions. INT4 used 80% of the INT8 time on that subset, which was selected after generation.

The two integer middles both scored 114/128 on relaxed GSM8K. Three questions were correct only with INT4 and three only with INT8. The paired 95% interval for INT4 minus INT8 accuracy was −3.91 to +3.91 percentage points. The exact pair agreed on every question.

All 768 instrumented responses reproduced their respective timed token sequences. Under exact verification, BF16 accepted 71.2% of proposed INT4 tokens, 74.6% of NVFP4 tokens and 92.6% of INT8 tokens. Mean accepted tokens per check were 28.6, 30.0 and 36.8. At gap 1 those acceptance fractions rose to 97.1%, 98.9% and 99.997%, with 50.8, 52.5 and 52.5 accepted tokens per check. These are surviving draft tokens and exclude replacement tokens. [Precision and acceptance figure](middle-precision-l40s.png)

The verifier can agree on most individual tokens while losing a substantial part of a buffer. At K=48, INT4 matched BF16’s argmax at 40,013 of 40,707 proposed positions (98.30%). Exact verification committed the matching prefix of each buffer and accepted 71.19% of proposals. INT8 matched 31,543 of 31,670 positions (99.60%) and accepted 92.59%. For NVFP4 the corresponding percentages were 98.61% and 74.57%, and for the separate dense BF16 middle they were 99.67% and 93.10%. Positions after a first rejection are scored on their proposed histories. [Packed traces](measurements/l40s-8b-middle.json) · [Dense traces](measurements/l40s-8b-dense.json)

On the Mac, a separate Metal implementation of prefix counting replayed all 7,398 verifier decisions for the ten native traces and matched the accepted and committed lengths. Holding the original exact INT4 proposals fixed at K=48, gaps of 0, 0.25, 0.5 and 1 would accept 71.2%, 86.6%, 92.4% and 97.5% of the proposed tokens. INT8 on its own exact proposals gave 92.6%, 99.9%, 99.9% and 100.0%. This replay isolates the immediate effect of the threshold on a fixed buffer. Later generated histories can change in a live relaxed run. [Fixed-buffer replay](measurements/mps-trace-replay.json)

The first token rejected by the exact verifier often had the same maximum logit as its selected token. This occurred in 106 of 456 rejected INT4 buffers and 50 of 113 rejected INT8 buffers. In a replay that admitted these tied tokens and preserved stop-token handling, accepted proposal tokens rose from 71.2% to 76.7% for INT4 and from 92.6% to 95.3% for INT8. Exact INT4 also had 29 first rejections more than one nat below the maximum and five stop-token mismatches. INT8 had neither on these prompts. A live tie-accepting run could test the speed and quality of this narrower relaxation. The replay holds all subsequent proposal buffers fixed. [First-rejection counts and replay](measurements/l40s-8b-middle-rejections.json)

The dense BF16 middle model made hierarchy slower than direct DFlash in both modes. On that same card, swapping the dense middle for NVFP4 made hierarchy 1.44× faster in exact mode and 1.79× faster in relaxed mode. Its repeated NVFP4-to-direct ratios were 1.18× and 1.49×. The dense run's client used legacy counter labels, so dense acceptance is reconstructed from verifier traces. The launcher and client now both identify the middle by its server role. [Dense control measurements](measurements/l40s-8b-dense.json)

The L40S and RTX A6000 runs use Marlin weight-only kernels with BF16 activations. The highest sampled device allocation on L40S during exact requests was 21.0 GiB for direct DFlash, 28.0 GiB with the INT4 middle, 28.3 GiB with NVFP4, 31.2 GiB with INT8 and 37.5 GiB with dense BF16. These readings include the full serving stack and its reserved pools. The middle-model safetensors files themselves were 5.65 GiB for INT4, 5.96 GiB for NVFP4 and 8.89 GiB for INT8.

Both models used the same 256 math and 20 code calibration prompts, with each model generating its own continuations. Math supplied 78,500 of 83,124 calibration tokens for 8B (94.4%) and 66,736 of 71,097 for 4B (93.9%). Every sequence fit the 1,024-token calibration cap. The calibration prompts had zero exact ID or normalized-text overlaps with the math/code evaluation and confirmation sets, MT-Bench, or IFEval. [Calibration receipts and domain counts](measurements/calibration-panel-audit.json)

One follow-up would replace a fixed token budget of math calibration data with independent conversational prompts, then test both chat acceptance and math accuracy on held-out inputs. The current calibration has no chat examples. Earlier code-versus-math calibration experiments matched token exposure, and the larger mixed replica gave 0.99× the original replica’s exact completion speed on a separate 256-prompt math/code set. The new chat test would address a domain those comparisons did not measure. [Previous calibration controls](../technical-report.md)

The repository's numeric grader accepts `7.00` for a gold answer of `7`. The official strict GSM8K filter and exact-match scorer can distinguish those spellings. The direct exact run passed 118 by the repository metric and 114 under lm-eval. All table rows use the same lm-eval metric.

Here *exact* means that a draft token must match the local BF16 verifier’s argmax. Different BF16 execution paths can produce different greedy sequences. Although the three packed hierarchies agreed with one another on every exact GSM8K output, only 67/128 matched direct DFlash token for token. On RTX A6000 the exact hierarchy and direct DFlash matched on 184/256 math and code outputs for 8B and 186/256 for 4B. Independent BF16 replay on smoke prompts uses the repository’s 0.25-nat numerical tolerance. The remaining end-to-end outputs are compared for speed, token identity and benchmark quality.

### Separating buffer size from the verification threshold

A second L40S allocation crossed the two buffer sizes with both verification policies. Relaxing the BF16 check gave the 4-bit middle a speed advantage over the 8-bit middle at **both** buffer sizes. The table gives INT4 completion speed divided by INT8 completion speed on the same 128 questions. The last column divides the relaxed ratio by the exact ratio, with a paired 95% interval that resamples all four times together. [Matched timing and acceptance](measurements/l40s-8b-middle-factorial.json) · [Figure](middle-precision-width-gap.png)

| Buffer cap | Exact INT4 / INT8 | Relaxed INT4 / INT8 | Change in the precision speed ratio |
|---|---:|---:|---:|
| 48 tokens | 0.980× [0.934, 1.022] | 1.232× [1.196, 1.269] | 1.257× [1.199, 1.320] |
| 64 tokens | 0.914× [0.859, 0.967] | 1.235× [1.195, 1.275] | 1.351× [1.265, 1.437] |

The FP8 exporter ran GPTQ on a two-layer BF16 Qwen fixture. It produced 14 E4M3 matrices with one scale per output channel and preserved the embedding and vocabulary projection bit for bit. On L40S, the full Qwen3-8B export then completed on all 276 locked calibration sequences. Its 36 layers contain 252 physically verified FP8 projection matrices. The serving logs confirmed weight-only FP8 Marlin in both timed policies on L40S. The released learned drafter, activations and final verifier used BF16. [CPU fixture](measurements/fp8-export-fixture.json) · [Full L40S export](measurements/l40s-8b-fp8-export.json)

On the L40S FP8 run, all 1,024 traced hierarchy outputs reproduced the timed tokens. Under relaxed verification, FP8 took 117.0 seconds for the panel, INT8 took 117.5 seconds, and INT4 took 95.0 seconds. The trace measured 18.58 ms per inner round for FP8, 18.74 ms for INT8 and 13.92 ms for INT4. FP8 needed 562 final checks and INT4 needed 584. The shorter INT4 rounds outweighed its extra checks on this workload. FP8 and stock DFlash each scored 114/128 under strict grading, with two gains and two losses for relaxed FP8. [Timed measurements and trace profiles](measurements/l40s-8b-middle-fp8.json) · [Paired grades](measurements/l40s-8b-middle-fp8.quality.json)

The four settings repeated from the first allocation reproduced all 512 original token sequences on a different physical L40S. Their aggregate request times differed by at most 0.31%. Within each precision and policy, every answer also had identical tokens at K=48 and K=64. Widening the buffer reduced exact INT4 speed by 5.4% and raised exact INT8 speed by 1.4%. Under relaxed verification it raised speed by about 4.3% for each format. Both integer formats scored 114/128 at every setting. Under relaxed verification they disagreed on which answer was correct on six questions, with three gains and three losses for INT4. [Official grades](measurements/l40s-8b-middle-factorial.quality.json)

All 1,024 traced responses matched their timed outputs. At K=64, exact verification needed 852 final checks for INT4 versus 622 for INT8, a 37.0% difference. With the same 64-token cap and gap 1, it needed 584 versus 565, a 3.4% difference. At K=48 the corresponding counts were 1,013 versus 797 exact and 759 versus 748 relaxed.

## RTX A6000 middle-weight precision on GSM8K

Stock DFlash and each hierarchy use the same BF16 Qwen3-8B final target. Exact and relaxed hierarchy below share one baseline, stock DFlash with its usual exact check. The last column changes only the baseline to DFlash with a one-nat relaxation. [Native paired comparisons](measurements/a6000-8b-middle.json)

| A6000 middle weights | Exact vs stock DFlash | Relaxed vs stock DFlash | Relaxed vs relaxed DFlash |
|---|---:|---:|---:|
| INT4 | 1.06× [1.03, 1.10] | 1.52× [1.46, 1.58] | 1.42× [1.34, 1.51] |
| NVFP4 | 1.14× [1.10, 1.18] | 1.48× [1.43, 1.52] | 1.38× [1.31, 1.46] |
| INT8 | 1.11× [1.09, 1.13] | 1.24× [1.22, 1.26] | 1.16× [1.11, 1.22] |
| Dense BF16 (separate allocation) | 0.82× [0.81, 0.84] | 0.89× [0.89, 0.90] | 0.83× [0.80, 0.87] |

All configurations used the same 128 questions. The three packed rows used nine configurations in one allocation. The dense row used its own stock and relaxed DFlash controls in a second allocation. Brackets give paired 95% intervals across prompts. Exact uses a 48-token buffer and relaxed uses a 64-token buffer. All three exact hierarchies and stock DFlash scored 113/128 on strict lm-eval. Relaxed INT4 scored 116, NVFP4 scored 113 and INT8 scored 115, versus 113 for relaxed direct DFlash. [Strict lm-eval scores](measurements/a6000-8b-middle.quality.json) · [Speed and acceptance figure](middle-precision-rtx-a6000.png)

The second allocation directly compared dense BF16 and NVFP4 middles while keeping the learned drafter and final target in BF16. With a dense middle, the hierarchy took 204.9 seconds exact and 188.8 seconds relaxed. Stock DFlash took 168.3 seconds. Switching the middle to NVFP4 reduced those times to 143.2 and 111.4 seconds, giving 1.18× and 1.51× stock DFlash completion speed. All seven configurations scored 113/128 on strict lm-eval. Across the two A6000 precision allocations, CPU and Metal replay agreed on all 7,432 recorded verification decisions. [Dense and NVFP4 timings](measurements/a6000-8b-dense.json) · [Strict grades](measurements/a6000-8b-dense.quality.json) · [Cross-card comparison](measurements/cross-gpu-8b-dense.json) · [Replay](measurements/a6000-8b-precision-replay.json)

**Relaxation changed which precision paid off.** In exact mode the three packed middles generated identical tokens on all 128 questions. INT4 needed 1,035 final checks versus 804 for INT8 and achieved 0.957× its completion speed [0.918, 0.995]. In relaxed mode INT4 needed 586 checks versus 561 for INT8. INT4 then reached **1.224× INT8’s completion speed** [1.176, 1.271] and 1.237× its token throughput while generating 1.1% more tokens. Three questions were correct only with relaxed INT4 and two only with relaxed INT8. The paired accuracy difference was +0.78 percentage points [−2.34, +3.93].

Relaxed INT4 and NVFP4 each generated about 266 tokens/s. INT4 generated 2.9% fewer tokens than NVFP4 and completed the panel 1.029× faster [0.991, 1.065]. On the original exact INT4 buffers, 104 of 473 first rejections were tied for the largest BF16 logit. Independent CPU and Metal replays reproduced all 4,524 native acceptance decisions across six traces and 202,623 proposed tokens. [Exact rejection counts](measurements/a6000-8b-middle-rejections.json) · [CPU and Metal replay](measurements/a6000-8b-precision-replay.json)

The relaxed INT4-over-INT8 speedup was 1.224× on A6000 and 1.235× on L40S. The A6000/L40S ratio of those speedups was 0.991 [0.964, 1.018]. The two runs used matching prompt IDs, checkpoints and SGLang revision. The launcher, worker-registration and study-script source hashes differed between the allocations, so this comparison includes those implementation differences. [Paired cross-card comparison](measurements/cross-gpu-8b-middle.json)

## RTX A6000 results on Qwen3-8B

The merged-code rerun measured **1.14× exact** [1.11, 1.17] at K=48 and **1.32× relaxed** [1.26, 1.39] at K=64 and gap 1. Direct DFlash uses the same respective threshold. The rerun used the same prompts as the earlier 1.13×/1.33× result. It checks hardware reproducibility on the existing workload. [Timings and paired intervals](measurements/a6000-8b-frontier.json)

| BF16 logit gap | Buffer cap | A6000, all 256 | L40S, all 256 | A6000 GSM8K, 128 | A6000 HumanEval, 128 |
|---|---:|---:|---:|---:|---:|
| 0 | 48 | 1.14× | 1.11× | 1.18× | 1.00× |
| 0 | 64 | 1.06× | 1.07× | 1.11× | 0.92× |
| 0.25 | 64 | 1.25× | 1.29× | 1.35× | 0.99× |
| 0.5 | 64 | 1.29× | 1.39× | 1.40× | 1.01× |
| 1 | 64 | 1.32× | 1.38× | 1.43× | 1.05× |

On L40S, all nine settings passed independent replay and completed the same 256 questions with identical engine-source, experiment-script, model and input hashes across the two cards. For the tuned exact policy the ratio of A6000 to L40S speedups was 1.025 [0.997, 1.053]. At gap 1 it was 0.957 [0.926, 0.989]. The relaxed difference was largest on code, where hierarchy reached 1.05× on A6000 versus 1.17× on L40S. On math it reached 1.43× versus 1.46×. These intervals resample matched prompts and describe the two measured allocations. [Paired hardware comparison](measurements/cross-gpu-8b-frontier.json) · [L40S per-method timings](measurements/l40s-8b-frontier.json) · [Hardware threshold figure](hardware-thresholds.png)

At gap 1, hierarchy produced the same tokens across GPUs on 170/256 questions, and direct DFlash did so on 165/256. Both conditions held on 131 questions. On that subset, the A6000-to-L40S ratio of speedups was 0.949, close to 0.957 on all prompts. This subset was selected after generation and includes 108 code questions and 23 math questions.

On the new L40S run, exact hierarchy and direct each passed 114/128 strict math questions and 97/128 original code tests. At gap 1, hierarchy passed 116 versus 113 strict math questions and 94 versus 96 original code tests. The expanded code results were 84 versus 83 exact, and 81 versus 83 relaxed, on the 127 eligible tasks. At gap 1, two code tasks changed from pass to fail and none changed from fail to pass. The corresponding RTX A6000 comparison lost three. [L40S strict math grades](measurements/l40s-8b-frontier.quality.json) · [L40S expanded code grades](measurements/l40s-8b-evalplus.json)

GSM8K accounts for most of the overall time saved. On HumanEval alone, the gap-1 interval is 1.00–1.11× (unrounded lower bound 0.996). On GSM8K the corresponding interval is 1.35–1.51×. The exact K=48 and relaxed K=64 hierarchy each passed 113/128 GSM8K items under the strict lm-eval scorer, matching their direct baselines. Accuracy inference uses paired score changes across the full threshold sweep. [GSM8K quality](measurements/a6000-8b-frontier.quality.json)

On the original HumanEval tests, exact K=48 and relaxed K=64 hierarchy each passed 95/128, versus 96/128 for each matched direct baseline. The expanded HumanEval+ panel includes 127 tasks. On HumanEval/32, the released reference passed all 100 base inputs but missed the root-residual tolerance on seven of 788 expanded inputs in a separate CPU replay. The first failure had absolute residual 0.002315 against the specified 0.0001. All methods share this exclusion. Exact K=48 and exact direct each passed 82/127, with one question gained and one lost. At gap 1, hierarchy passed 81/127 and direct passed 84/127. Three tasks flipped from pass to fail and none flipped the other way. The observed difference was −2.36 percentage points (paired bootstrap interval −5.51 to 0.00). The conservative one-sided lower bound was −6.75 points. A one-point code-quality loss is compatible with these results. [Expanded code grades](measurements/a6000-8b-evalplus.json)

On Qwen3-8B, keeping the hierarchy at K=64 and moving from gap 0 to gap 1 gained four strict math answers and lost four. The expanded code scores gained two tasks and lost three under the same fixed-width comparison. [Threshold-only math comparisons](measurements/a6000-8b-frontier.quality.json) · [Threshold-only code comparisons](measurements/a6000-8b-evalplus.json)

### Relaxed decoding across workloads

On RTX A6000, at the registered K=64 and gap 1, the BF16 verifier accepted almost every middle-model proposal on math. It accepted shorter prefixes on code and chat. Direct DFlash proposes in blocks of 16. Its column gives the accepted drafts per verification call reported by SGLang. Hierarchy's column counts surviving replica tokens from the native worker trace. Both exclude the verifier's replacement token. [Math and code](measurements/a6000-8b-frontier.json) · [Single-turn chat](measurements/a6000-8b-chat.json)

| Qwen3-8B workload | Prompts | Completion speed vs direct | Tokens/s vs direct | Hierarchy accepted per check | Hierarchy accepted / proposed | Direct accepted per check |
|---|---:|---:|---:|---:|---:|---:|
| GSM8K math | 128 | 1.43× | 1.42× | 52.6 | 99.1% | 5.4 |
| HumanEval code | 128 | 1.05× | 1.09× | 33.0 | 77.0% | 6.1 |
| MT-Bench first-turn chat | 40 | 1.22× | 1.23× | 45.4 | 82.7% | 2.6 |

Across the fixed 256-question math/code panel, gaps 0, 0.25, 0.5 and 1 yielded 33.8, 42.3, 45.0 and 46.6 accepted draft tokens per check. The fractions accepted were 66.7%, 83.6%, 89.7% and 93.3%. Rescoring the exact K=64 buffers on fixed histories gave 66.7%, 83.4%, 89.7% and 93.9% at those same thresholds. All 1,280 traced outputs across the four K=64 settings and the exact K=48 control matched their uninstrumented timed runs. [Threshold sweep with paired speed and acceptance](a6000-acceptance.png) · [Fixed-buffer math/code replay](measurements/a6000-8b-math-code-fixed-buffer.json)

### Varying the buffer on math

On 128 GSM8K questions at gap 1, K=96 reached 1.46× the completion speed of direct DFlash. Against K=64 on the same prompts, K=96 was 1.026× faster [1.016, 1.035] and matched its output tokens on 125/128 questions. Each width scored 113/128 on strict GSM8K, with identical pass/fail outcomes across widths. Against direct DFlash, each gained four questions and lost four. [Paired buffer timings](measurements/a6000-8b-buffers.json) · [Strict GSM8K grades](measurements/a6000-8b-buffers.quality.json)

| Buffer cap | Completion speed vs direct (95% interval) | Mean accepted per final check | Accepted share |
|---:|---:|---:|---:|
| 16 | 0.96× [0.91, 1.01] | 11.6 | 99.73% |
| 32 | 1.25× [1.18, 1.32] | 26.0 | 99.49% |
| 48 | 1.35× [1.29, 1.43] | 39.7 | 99.10% |
| 64 | 1.43× [1.35, 1.51] | 52.6 | 99.07% |
| 96 | 1.46× [1.39, 1.55] | 74.6 | 97.77% |

All 640 traced responses matched their timed outputs. A larger buffer let more tokens survive each final check despite a modest decline in the fraction accepted. [Buffer speed and acceptance figure](a6000-buffers.png)

The timed worker reported 584 final checks at K=64 and 412 at K=96. Total request time per check rose from 187 ms to 258 ms, leaving a smaller gain in overall time than the reduction in check count alone would suggest. K=96 was the fastest of the tested caps on this math panel. The 2.6% difference from K=64 was measured in a single allocation.

### Physical batch size on RTX A6000

The Qwen3-8B exact hierarchy drained a fixed backlog faster than matched direct DFlash at batch sizes 1 and 2. At size 4 the paired interval includes a tie. At size 8 direct DFlash processed 4.08 requests/s against 3.41 for hierarchy. Both methods gained throughput from batching. The gain was larger for direct DFlash. [Batch timing records](measurements/a6000-8b-batchgrid.json) · [Speedup and throughput figure](a6000-batching.png)

| Simultaneous requests on one GPU | Hierarchy speed vs direct (95% interval) | Direct requests/s | Hierarchy requests/s |
|---:|---:|---:|---:|
| 1 | 1.063× [1.037, 1.090] | 1.38 | 1.46 |
| 2 | 1.049× [1.009, 1.095] | 1.66 | 1.74 |
| 4 | 0.986× [0.939, 1.026] | 2.61 | 2.57 |
| 8 | 0.837× [0.774, 0.901] | 4.08 | 3.41 |

Each run used the same 32 GSM8K and 32 MBPP questions. Both methods used an 8-bit draft vocabulary projection, and hierarchy used three synchronous draft rounds per outer check. This batched implementation supports exact verification. Native smoke traces confirmed occupancies 1, 2, 4 and 8 and verified that generation continued after rejection. We ran the engines in forward and reverse launch order and resampled the eight shared blocks of eight questions. At batch 8 the two launch orders gave 0.835× and 0.839×. Hierarchy generated 8,605 tokens against 8,562 for direct in each order, a 0.5% difference. Its token-throughput ratio was also about 0.84×.

The repository grader gave hierarchy versus direct 54/64 versus 55/64 at batch 1, 55 versus 54 at batch 2, 54 versus 53 at batch 4 and 55 versus 55 at batch 8. At batch 8 the methods passed the same 31 math and 24 code questions. Both launch orders reproduced the paired grade counts at every size.

### Instruction following on RTX A6000

On all 541 IFEval prompts, exact Qwen3-8B hierarchy at K=64 took 92.2 request-minutes, versus 75.3 for plain BF16 and 41.0 for exact direct DFlash. Its completion speed relative to exact DFlash was 0.445× [0.429, 0.461]. At gap 0.25 the hierarchy finished in 59.2 minutes, or 1.27× plain BF16 [1.21, 1.34]. It issued 8,775 final checks versus 13,351 at gap 0 while generating nearly the same number of tokens (187,894 versus 187,819). Direct DFlash at gap 1 took 37.5 minutes. The original allocation did not include a direct gap-0.25 condition. [Five complete timing conditions](measurements/a6000-8b-ifeval-original-timings.json)

All seven settings completed all 541 IFEval prompts, containing 834 individual instructions. A strict prompt pass requires satisfying every instruction in that prompt. The official loose scorer also checks the framework’s permitted response transformations. [Official lm-eval grades and paired comparisons](measurements/a6000-8b-ifeval.quality.json) · [Accuracy across thresholds](a6000-quality.png)

| Serving policy | Strict prompts / 541 | Loose prompts / 541 | Strict instructions / 834 | Loose instructions / 834 |
|---|---:|---:|---:|---:|
| Plain BF16 | 435 | 455 | 724 | 744 |
| Direct DFlash, exact | 435 | 452 | 722 | 740 |
| Direct DFlash, gap 1 | 443 | 458 | 732 | 748 |
| Hierarchy K=64, exact | 442 | 462 | 731 | 751 |
| Hierarchy K=64, gap 0.25 | 447 | 463 | 732 | 748 |
| Hierarchy K=64, gap 0.5 | 443 | 462 | 730 | 749 |
| Hierarchy K=64, gap 1 | 437 | 456 | 725 | 744 |

At gap 1, hierarchy gained 19 strict prompt passes and lost 17 against plain BF16. The net difference was +0.37 percentage points [−1.85, +2.59]. Against exact hierarchy at the same buffer size it gained 19 and lost 24 (−0.92 points [−3.33, +1.48]). For 15 of those gains and 20 of those losses, both responses finished before the 1,280-token limit. Against direct DFlash at the same gap it gained 15 and lost 21. Gap 0.25 had the highest observed strict score, with 20 gains and eight losses against plain BF16. The conservative lower bounds adjusted for the four hierarchy thresholds reached −1.36 points at gap 0.25 and −3.70 at gap 1. These bounds leave room for a decrease greater than one point.

The first six-hour allocation saved 221 gap-0.5 responses. Slurm returned the same physical RTX A6000 for a fresh smoke-tested continuation that generated the other 320 and all 541 gap-1 responses. The complete gap-1 arm took 31.4 request-minutes, generated 185,002 tokens and reached 98.2 tokens/s. Comparing adjacent thresholds **within one allocation**, gap 0.5 was 1.35× faster than gap 0.25 [1.30, 1.42] on the first 221 prompts. Gap 1 was 1.47× faster than gap 0.5 [1.42, 1.52] on the last 320. Its token-rate ratio was 1.45× [1.37, 1.52]. The two paired comparisons cover different questions. [Native timings by allocation and prompt subset](measurements/a6000-8b-ifeval-continuation-timings.json)

## RTX A6000 results on Qwen3-4B

The smaller target changes the conclusion on the same 256 questions. Exact hierarchy at K=48 achieved **0.87×** direct DFlash [0.84, 0.90]. With K=64 and gap 1, it reached **1.08×** [1.05, 1.12]. Under the relaxed policy it generated 1.0% fewer tokens and had 1.07× the direct token throughput. [Timings and paired intervals](measurements/a6000-4b-frontier.json)

| BF16 logit gap | Buffer cap | All 256 | GSM8K, 128 | HumanEval, 128 |
|---|---:|---:|---:|---:|
| 0 | 48 | 0.87× | 0.91× | 0.76× |
| 0 | 64 | 0.85× | 0.87× | 0.79× |
| 0.25 | 64 | 0.98× | 1.06× | 0.79× |
| 0.5 | 64 | 1.03× | 1.13× | 0.81× |
| 1 | 64 | 1.08× | 1.20× | 0.85× |

At K=64 and gap 1, the 4B hierarchy accepted a smaller share of its proposed tokens than 8B on all three workloads. The largest difference was on chat, at 67.4% versus 82.7%. The 4B direct DFlash baseline used a 16-token block, accepting 5.0 tokens per check on math, 5.3 on code, and 2.5 on chat. [Math/code native traces](measurements/a6000-4b-frontier.json) · [Chat native traces](measurements/a6000-4b-chat.json)

| Qwen3-4B at gap 1 | Completion speed vs direct | Tokens/s vs direct | Hierarchy accepted per check | Accepted share |
|---|---:|---:|---:|---:|
| GSM8K math | 1.20× | 1.18× | 46.6 | 91.1% |
| HumanEval code | 0.85× | 0.86× | 27.2 | 67.8% |
| MT-Bench first-turn chat | 0.98× | 0.94× | 37.2 | 67.4% |

All 1,280 separately traced 4B math/code responses matched their timed outputs. At K=64, increasing the allowed gap through 0, 0.25, 0.5 and 1 gave mean accepted lengths of 30.3, 34.5, 37.2 and 39.9. The corresponding acceptance fractions were 62.0%, 71.7%, 78.3% and 84.2%. Rescoring the same exact proposals on fixed histories gave 62.0%, 74.4%, 80.5% and 86.4%. [Fixed-buffer 4B math/code replay](measurements/a6000-4b-math-code-fixed-buffer.json)

Direct DFlash finished the 4B code workloads faster at every tested threshold. The gain on math was large enough to produce an overall win at gap 1. The strict GSM8K counts were 115 versus 113 for K=48 exact hierarchy versus exact direct, and 111 versus 113 for K=64 relaxed hierarchy versus relaxed direct. [GSM8K quality](measurements/a6000-4b-frontier.quality.json)

At gap 1, 4B hierarchy saved an average of 103 ms per GSM8K request and added 37 ms per HumanEval request. Reweighting those two observed means puts the break-even point at about 26% math requests. The benchmark mix was 50% math. A production estimate would need the request lengths and task mix of that workload.

A second A6000 allocation repeated the same prompts with the same weights and engine source and added a plain BF16 control. Exact hierarchy ran at 0.935× [0.899, 0.973] matched direct DFlash and relaxed hierarchy at 1.109× [1.070, 1.147]. The first allocation gave 0.869× and 1.084×. Both show a reversal between exact and relaxed on the combined workload. In the second allocation, exact direct DFlash was 3.90× faster than plain BF16, relaxed hierarchy was 4.58× faster, and unchecked NVFP4 DFlash was 6.51× faster. In the unchecked configuration, the quantized replica makes the final token decision. [Six-method comparison](measurements/a6000-4b-controls.json)

Plain BF16 passed 115/128 strict GSM8K questions. The K=64, gap-1 hierarchy passed 111, losing four questions that BF16 got right and gaining none. That is a difference of −3.13 percentage points, with a paired bootstrap interval of −6.25 to −0.78 points. With only four discordant outcomes, the two-sided exact sign-test p-value is 0.125. All four relaxed responses gave a wrong final number under both the flexible lm-eval extractor and the repository numeric grader. All finished before the token cap. In one race problem, relaxed hierarchy reversed which racer finished ten minutes earlier and answered 39 minutes instead of 59. The conservative one-sided 95% lower bound was −7.81 points. Exact hierarchy and plain BF16 each passed 115, with two questions gained and two lost. [Paired strict grades against plain BF16](measurements/a6000-4b-controls.quality.json)

Holding the 4B hierarchy buffer at 64 and changing only its threshold from exact to gap 1 gave two strict math questions gained and four lost (−1.56 points, paired 95% interval −5.47 to +2.34). Three of the four losses against plain BF16 were correct in exact hierarchy at the same width. The fourth already failed at gap 0. On the expanded code tests, changing the threshold at K=64 gained two tasks and lost three. [Fixed-width math contrasts](measurements/a6000-4b-frontier.quality.json) · [Fixed-width code contrasts](measurements/a6000-4b-evalplus.json)

On the 127 eligible HumanEval+ tasks, 4B plain BF16 passed 80, unchecked NVFP4 DFlash passed 75, exact hierarchy passed 78 and relaxed hierarchy passed 79. Relative to plain BF16, the unchecked run gained five and lost ten. The relaxed hierarchy gained two and lost three. The original HumanEval tests gave 92, 87, 90 and 90 passes respectively out of 128. [Fresh 4B expanded code grades](measurements/a6000-4b-controls-evalplus.json)

For the historical A6000 8B control, unchecked NVFP4 DFlash achieved 7.81× plain BF16 completion speed, compared with 6.04× for relaxed hierarchy. Strict math gave 112/128 unchecked and 113/128 for both plain BF16 and relaxed hierarchy. Expanded code gave 84/127 unchecked, 82/127 for plain BF16, and 81/127 for relaxed hierarchy. All six raw timing and grading files matched the archived HumanEval+ receipt by hash. The two model sizes show different quality trade-offs on these workloads. [8B control timings](measurements/a6000-8b-controls-reference.json) · [8B expanded code grades](measurements/a6000-8b-controls-reference.evalplus.json)

The first token explains part of the 4B code slowdown. At gap 1, getting to that token accounted for 24.8% of hierarchy request time and 19.8% of direct request time. Subtracting the recorded first-token latency from each request raises the code speed ratio from 0.85× to 0.91×. For math the ratio rises from 1.20× to 1.26×. These ratios use full responses and include differences in answer length.

On the original HumanEval tests, exact hierarchy passed 90/128 against direct’s 92/128. Relaxed hierarchy passed 90/128 against 91/128. The expanded HumanEval+ tests gave 78/127 against 80/127 in exact mode and 79/127 for both methods at gap 1. Exact hierarchy lost two tasks and gained none. The relaxed tie includes two tasks gained and two lost, with a paired 95% interval of −3.15 to +3.15 percentage points. The same canonical-reference exclusion applies to both models. [Expanded code grades](measurements/a6000-4b-evalplus.json)

On L40S, Qwen3-4B reached **0.98×** direct DFlash [0.94, 1.02] in exact mode at K=48 and **1.19×** [1.13, 1.25] at K=64 and gap 1. The latter combined 1.31× on math with 0.90× on code. On the same prompts the A6000-to-L40S ratios of speedups were 0.886 [0.842, 0.930] exact and 0.915 [0.879, 0.949] relaxed. The L40S rerun used the updated launcher and per-setting replay guard. Of nine planned settings, eight passed. The direct gap-0.25 setting failed again and contributes no paired speed ratio. [L40S timings](measurements/l40s-4b-frontier.json) · [Cross-hardware comparison](measurements/cross-gpu-4b-frontier.json) · [Threshold figure](hardware-thresholds.png)

On these 128 L40S code tasks, exact hierarchy passed 92 versus 91 for direct, and relaxed hierarchy passed 87 versus 88. On the 128 strict-scored math tasks the counts were 115 versus 116 exact and 114 versus 115 relaxed. [L40S math grades](measurements/l40s-4b-frontier.quality.json)

The L40S 4B expanded code scores were 80 versus 79 for exact hierarchy and direct, and 75 versus 76 relaxed. Both GPUs used the same 127 eligible tasks and expanded tests. Each score receipt identifies the native timed outputs and original grades by their hashes. [L40S expanded code grades](measurements/l40s-4b-evalplus.json) · [A6000 expanded code grades](measurements/a6000-4b-evalplus.json)

## Single-turn chat

On RTX A6000, the Qwen3-8B math/code speedup did not transfer to exact chat. With K=48, hierarchy completed 40 MT-Bench first turns at **0.65×** the speed of direct DFlash [0.59, 0.73]. At K=64 and gap 1 it reached **1.22×** [1.12, 1.32], generated 1.3% more tokens and achieved 1.23× direct token throughput. The paired ratio of A6000 to L40S speedups at gap 1 was 0.879 [0.835, 0.921]. The input set and registered decoding policies matched. The launcher and plugin sources differed between allocations. [A6000 chat timings](measurements/a6000-8b-chat.json) · [Paired cross-hardware comparison](measurements/cross-gpu-8b-chat.json)

| Gap | Buffer | A6000 completion speed | L40S completion speed | A6000 tokens/s ratio | A6000 output length ratio |
|---|---:|---:|---:|---:|---:|
| 0 | 48 | 0.65× | 0.69× | 0.66× | 1.01× |
| 0 | 64 | 0.55× | 0.55× | 0.56× | 1.01× |
| 0.25 | 64 | 0.82× | 0.82× | 0.77× | 0.95× |
| 0.5 | 64 | 1.17× | 1.12× | 1.00× | 0.86× |
| 1 | 64 | 1.22× | 1.39× | 1.23× | 1.01× |

The gap-0.5 speedup on A6000 came from shorter answers. Hierarchy emitted 14.1% fewer tokens, and the token-throughput ratio was 1.00× [0.91, 1.10]. One direct response reached the cap. At gap 1 neither method reached the cap.

All 200 traced A6000 chat responses reproduced the timed token sequences. At fixed K=64, the four thresholds accepted 18.9, 27.0, 35.5 and 45.4 draft tokens per final check. The accepted shares of proposed tokens were 34.8%, 49.4%, 65.2% and 82.7%. Rescoring only the original exact buffers gave 34.8%, 52.4%, 65.9% and 83.4%. At gap 1 the two GPUs had nearly identical observed proposal acceptance despite the different completion speedups. [Fixed-buffer A6000 chat replay](measurements/a6000-8b-chat-fixed-buffer.json)

On the 40 MT-Bench first turns, exact Qwen3-8B hierarchy on L40S took longer than direct DFlash. At K=48 the completion speed ratio was **0.69×** [0.62, 0.77]. Hierarchy generated 4.7% more tokens and reached the output cap on one question. At K=64, increasing the gap from 0 to 0.25, 0.5 and 1 raised the matched speed ratio from **0.55× to 0.82×, 1.12× and 1.39×**. At gap 1 the token rate was 1.35× [1.28, 1.40], hierarchy generated 2.8% fewer tokens and neither method reached the cap. MT-Bench here measures inference speed. The prompts were run without an answer-quality judge. [Paired L40S chat results](measurements/l40s-8b-chat.json) · [Chat threshold figure](chat-thresholds.png)

All 200 traced chat responses matched their corresponding timed token sequences. At fixed K=64, the four thresholds accepted 18.0, 26.8, 35.5 and 45.5 draft tokens per final check, or 32.8%, 49.9%, 65.1% and 82.7% of proposed tokens. The relaxed run needed 414 final checks on the panel, down from 1,070 in exact mode. For comparison, at gap 1 the same production NVFP4 middle accepted 98.9% of proposed tokens on GSM8K. Rescoring only the original exact K=64 chat proposals at the four gaps gave 32.8%, 48.9%, 62.6% and 82.7%. Thus much of the increase in acceptance is already visible before any answers are regenerated. [Fixed-buffer chat replay](measurements/l40s-8b-chat-fixed-buffer.json)

### Qwen3-4B chat

On RTX A6000, the 4B hierarchy reached **0.52×** [0.46, 0.59] direct DFlash in exact mode at K=48. At fixed K=64, the four thresholds gave 0.40×, 0.51×, 0.69× and **0.98×** [0.86, 1.12]. At gap 1 hierarchy generated 3.5% fewer tokens and achieved 0.94× direct token throughput [0.86, 1.04]. Neither method hit the output cap at that threshold. On the same 40 prompts the relaxed hierarchy was 2.68× faster than plain BF16 [2.19, 3.39]. Direct DFlash already captures most of that gain for this model and workload. [Paired A6000 4B chat measurements](measurements/a6000-4b-chat.json)

All 200 A6000 4B chat replays matched their timed tokens. At K=64, gaps 0, 0.25, 0.5 and 1 accepted 15.7, 20.0, 25.6 and 37.2 proposed tokens per BF16 check. The accepted shares were 28.6%, 36.6%, 46.8% and 67.4%. At gap 1 the 8B model accepted 45.4 tokens per check (82.7%) on the same chat prompts. Holding the original 4B exact buffers fixed and rescoring their prefixes gave 28.6%, 39.4%, 47.5% and 65.9% across the four thresholds. [Fixed-buffer 4B chat replay](measurements/a6000-4b-chat-fixed-buffer.json)

On L40S, exact hierarchy at K=48 reached 0.55× direct DFlash [0.50, 0.62] on the same 40 chat prompts. At gap 1 and K=64 it reached 0.95× [0.85, 1.07], with 36.9 draft tokens accepted per final check. RTX A6000 reached 0.52× and 0.98× respectively. The relaxed intervals on both cards span parity. All five L40S hierarchy traces matched their timed answers on all 40 prompts. These chat comparisons measure speed and acceptance. [L40S chat results](measurements/l40s-4b-chat.json) · [Paired cross-card comparison](measurements/cross-gpu-4b-chat.json) · [Chat threshold figure](chat-thresholds.png)

The initial L40S Qwen3-4B chat and math/code runs both stopped during the direct DFlash gap-0.25 smoke test. At token 19 on HumanEval/126, independent BF16 replay measured a 0.75-nat gap, above the 0.50 bound including numerical tolerance. The 4B A6000 math/code and chat runs both passed that guard. The L40S comparison at this setting remains unqualified.

A focused rerun reproduced the stock failure. Three scoring shapes on the same answer measured gaps of 0.75, 1.00 and 0.75 nats at token 19. The repository's deterministic FlashInfer configuration with radix caching disabled generated exactly the same 47 tokens on this question, but all three replays agreed with the emitted token. Its six-prompt guard passed all 254 tokens. Five of the six complete answers matched between configurations. This isolates a numerical sensitivity in the stock verification/replay setup on L40S. The diagnostic does not establish a throughput number for the changed configuration. [Kernel and replay-shape diagnostic](measurements/l40s-4b-quarter-probe.json)
