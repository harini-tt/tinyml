# TinyML handoff

On RTX A6000, the Qwen3-8B hierarchy completed 128 math and 128 code prompts 1.14× faster than stock DFlash under exact verification and 1.42× faster under relaxed verification. Stock DFlash used its BF16 drafter and BF16 target in both comparisons. Giving direct DFlash the same relaxation reduced the relaxed speedup to 1.32×. The separate Qwen3-8B precision study ran on L40S with an RTX A6000 replication. [Results, figures, and reproduction commands](a6000-replica-study/handoff.md)

**The RTX A6000 prediction held at batch one.** On 128 GSM8K and 128 HumanEval questions, the hierarchy delivered **1.11× exact and 1.34× relaxed token throughput** over direct DFlash. Math accounted for most of the gain. Exact HumanEval alone reached 0.99×. Across repeated allocations, the measured times put 1.10× exact at 33–35% math requests and 1.30× relaxed at 40–44%, with HumanEval making up the rest.

The proposal explored 1-, 2- and 4-bit drafting. The working 8B system runs three models in one SGLang process. DFlash proposes short blocks, a 4-bit Qwen3 replica checks and extends them, and the BF16 target verifies the accumulated buffer. We rebuilt the production replica from 276 saved BF16 continuations. The repository also contains earlier two-server, 4B and 32B experiments. [Project history and upstream measurements](technical-report.md#how-the-upstream-project-evolved)

## What the GPUs showed

Each cell divides direct DFlash completion time by hierarchy completion time on the same 256 questions. Above 1 favors the hierarchy. Parentheses give paired 95% intervals. The relaxed worker allows a one-nat gap against its own BF16 scores and protects stop tokens.

| GPU | Exact | Relaxed |
|---|---:|---:|
| RTX A6000 | 1.13× (1.09–1.16) | 1.33× (1.28–1.40) |
| L40S | 1.15× (1.11–1.19) | 1.41× (1.37–1.46) |
| A100 SXM4 | 0.87× (0.85–0.90) | 1.03× (1.01–1.06) |
| A100 PCIe | 0.89× (0.86–0.91) | 1.03× (1.01–1.06) |
| H200 | 0.63× (0.60–0.66) | 0.78× (0.73–0.82) |
| B200 | 0.53× (0.51–0.54) | 0.64× (0.62–0.65) |

The 4-bit replica alone decoded 2.57× faster than BF16 on L40S and 1.30× faster on H200. With DFlash attached, the quantized path on H200 ran about as fast as direct BF16 DFlash, leaving little room for another check. On A6000, the QuantSpec-style baseline (4-bit autoregressive drafting, BF16 verification and BF16 KV) beat plain BF16 by 1.81×. The hierarchy beat that baseline by 2.67×. On the 48 GB A6000, median device usage after a request was 28.09 GiB for hierarchy and 20.78 GiB for direct. Engaging supplied all five original comparison GPUs, plus L4 and B200 allocations. [Hardware and allocation details](technical-report.md#engaging-hardware-and-audit-scope)

On B200, direct DFlash finished the panel in 30.6 s. Even the 4-bit replica with DFlash and no outer verification took 39.5 s. Adding BF16 verification brought exact hierarchy to 58.2 s. Exact hierarchy passed 218/256 versus 216 for direct.

## Which changes helped

- **A6000 drafting.** Quantizing the draft vocabulary projection to INT8 and checking BF16 earlier gave 1.21× (1.18–1.24) exact. Fixed-buffer relaxed reached 1.44× (1.40–1.48). Both comparisons use separately tuned direct DFlash with the same INT8 projection on 256 GSM8K/MBPP tasks. On a separate 128-task transfer cohort, INT4 learned layers in the hierarchy versus INT8 in direct DFlash reached 1.30× (1.23–1.38) exact and 1.44× (1.36–1.52) relaxed. Exact passed 106/128 versus 102 for direct. Relaxed passed 102 versus 106.
- **L40S drafting.** The INT8 projection and early verification reached 1.30× exact on 256 questions. Using INT4 for the learned DFlash layers in the hierarchy and INT8 in direct DFlash gave **1.32× (1.28–1.36) exact and 1.61× (1.56–1.65) relaxed**. Exact passed 210/256 versus 214 for direct. Relaxed passed 215 versus 211. Precision was selected on 32 development questions.
- **Prompt sharing.** Reusing the BF16 prompt pass on L40S improved ordinary hierarchy by 1.12× and preserved all 256 short outputs. At 4,096 input tokens with a 96-token output cap, it cut first-token time from 640 to 322 ms. On 49 intact documents with longer summaries, shared hierarchy reached only 0.78× direct DFlash (0.75–0.82). Direct was faster after the first token. On 128 math/code tasks, combining shared prefill with the selected INT4 drafter reached 1.46× (1.41–1.51) exact versus tuned direct, and 1.09× (1.06–1.12) versus the same hierarchy with ordinary prefill. It passed 101/128 versus 104 for direct.
- **Changes that missed.** Expanding calibration to 786 continuations gave 0.99× exact versus q276 on 256 questions. A W4 output projection, static vocabulary shortlist, suffix reuse and a cold low-margin fallback missed their development gates. At 16 rows, the tested packed 1-bit and 2-bit learned projections took 151 and 183 µs on L40S, compared with 112 µs for INT4.

## What can invalidate a claim

- **Token accounting.** The upstream worker could commit past the remaining budget. Direct and hierarchical relaxation also treated stop tokens differently. Legacy replay could join the wrong request or count discarded tokens as survivors. The patch fixes those paths. The new runs bind smoke proofs to the allocation and checkpoint, replay visible emissions, and grade the timed completions. [Code audit](technical-report.md#audit-of-the-original-repository)
- **Exactness.** On A6000, exact hierarchy reproduced 182/256 complete BF16 sequences and direct DFlash reproduced 188. Independent scoring flagged 10 of 38,095 exact hierarchy tokens above 0.25 nats. On 671 additional L40S tasks it flagged 9 of 83,829 relaxed hierarchy tokens above the policy and tolerance. The largest gap was 4.0 nats in full-sequence BF16. Prefix-only BF16 preferred the emitted digit on the same history. “Exact” describes the worker’s local greedy decision. The full-order native trace reproduced that digit as a BF16 correction.
- **Quality and repeated use of test questions.** On 671 disjoint tasks, fixed-buffer W8 reached 1.22× exact and 1.45× relaxed. Across 927 distinct questions, exact W8 supported a three-percentage-point loss budget against BF16. Removing 20 similar code tasks left the adjusted lower bound at −2.92 points. The one-point budget is unresolved. Four optimization comparisons reused the same 256 questions. Freeze one configuration and test it on an untouched corpus before claiming an overall winner.
- **The proposal’s fastest baseline.** On the original A6000 and L40S panels, DFlash attached to the 4-bit replica without BF16 verification was fastest among methods within one point of BF16 by observed grades. The intervals still allow larger losses. Include this control when comparing speed at a fixed accuracy budget. [Accuracy and speed against BF16](technical-report.md#what-the-one--and-three-point-accuracy-budgets-support)

## Where to take it next

1. **Choose the serving policy by load.** On A6000, four-slot direct DFlash reduced p95 from 3.15 to 2.30 s at 50% of serial capacity and from 9.67 to 2.47 s at 110%. A two-lane hierarchy won by 1.07× over two-slot direct on a fixed backlog. On 32 separate pairs, serial hierarchy’s mean-response speedup against four-slot direct rose from 0.84× for simultaneous arrivals to 1.18× with the arrivals spaced 1.5 service times apart. Under changing arrivals, the two-lane retry stopped on a 0.50-nat exact replay discrepancy. Four-slot direct remains the measured choice under sustained load.
2. **Specify a reference for fidelity.** Changing all future tokens at fixed length changed no scored logits on 8 selected histories. For the 4.0-nat event, eager attention in both BF16 and FP32 selected the emitted digit. Full-sequence BF16 scaled dot-product attention preferred the other digit. Report the kernel, precision and cache procedure alongside any bound.

## Model and precision transfer

- **4B transfer.** Stock 4B reached 0.98× exact and 1.19× relaxed on L40S. The first L4 run stopped at a plain-BF16 smoke discrepancy of 0.75 nats. Independent L4 scoring gave gaps of 0.25 nats in BF16 and 0.83 in FP32 for that token. Batch-invariant FlashInfer with the radix cache disabled passed plain BF16 replay on 252 tokens. The corrected L4 run passed the full native smoke test. With that configuration on L4, 4B reached 1.21× (1.16–1.28) exact and 1.45× (1.40–1.50) relaxed versus matched direct DFlash. Exact passed 206/256 versus 208 for direct. Relaxed passed 203 versus 206. Independent replay flagged 16 of 31,568 exact hierarchy tokens beyond tolerance and 13 for plain BF16.
- **8B on A100 SXM.** The INT8 projection with early exact verification reached 0.94× (0.92–0.96) versus tuned direct. Fixed-buffer relaxed reached 1.07× (1.03–1.10).
- **8B on B200.** FP4 activations cut two projection kernels from 40.9 to 24.3 µs. The 8B W4A4 checkpoint passed export checks on all 252 activation scales. On the 32 B200 development tasks, W4A4 reached 1.17× for unchecked drafting, 0.88× for exact hierarchy and 0.89× for relaxed hierarchy, each versus its own W4A16 baseline. This stopped the experiment before the 256-task panel. [Dated experiment queue](technical-report.md#overnight-experiment-queue)

## Next experiments

- **Confirm one candidate on new tasks.** Freeze W8 projection, INT4 learned hierarchy layers and early exact verification. On L40S use the shared BF16 prompt pass. On A6000 keep the ordinary prompt pass tested in the transfer panel. Compare with BF16, tuned INT8 direct DFlash, and the unchecked 4-bit replica plus DFlash. Use untouched math and code problems, grade timed outputs, and report passed tasks per hour and a paired one-sided quality bound. The 927-task evidence for the three-point budget applies to the fixed-buffer W8 configuration.
- **Test a deployment policy on held-out traffic.** On A6000, compare always-direct, always-hierarchy and a rule that uses hierarchy only for isolated requests. Include model residency, switching time, throughput and p95 response latency. The observed burst results put the unresolved crossover around a half service time between arrivals.
- **Separate interactive latency from full-document throughput.** On the same 16 documents in two request orders, shared hierarchy versus direct reached 0.88× (0.69–1.09) with a 96-token cap and 0.79× (0.72–0.86) with a 512-token cap. Direct won clearly at the longer cap. A larger sample of short responses would resolve whether the small first-token gain can improve total latency there.

## Reproduce

Apply the patch with `git am /path/to/engaging-validation.patch` at upstream `767ec70`. A clean patched checkout regenerated five locked panels and passed 447 tests. The archive contains timed records, grades, calibrated-input manifests and source snapshots. The large checkpoints are on Engaging scratch. [Technical report](technical-report.md) · [Results JSON](engaging-results.json) · [Patch](engaging-validation.patch) · [Evidence archive](engaging-evidence.tar.gz)

Last scheduler check was 2026-11-28 22:06 UTC. [Job IDs, states and decision criteria](technical-report.md#overnight-experiment-queue)
