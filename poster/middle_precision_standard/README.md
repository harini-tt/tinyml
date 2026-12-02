# Middle-model precision across Standard

**Owner** Ani

**Status** Final for the 464-prompt Standard suite.

**Claim** Across all prompts, completion speedups against matched direct DFlash were INT4 1.21×, NVFP4A16 1.31×, INT8 1.29×, FP8 1.26× under exact verification. With relaxed verification they were INT4 1.45×, NVFP4A16 1.63×, INT8 1.43×, FP8 1.42×.

**Setup** Qwen3-8B on one Modal L40S, batch size 1, thinking disabled. The four hierarchies share the INT4 learned drafter, W8 output projection and BF16 final target. All 3,712 instrumented hierarchy outputs reproduced the timed token sequences. The suite contains 128 GSM8K, 128 HumanEval, 128 MBPP and 80 MT-Bench prompts.

**Source** [Paper results, raw timing records and traces](../../experiments/engaging/a6000-replica-study/paper-suite/standard-middle/modal/README.md)

| Figure | Shows |
|---|---|
| fig_middle_precision_standard | Completion speedup for each middle format and verification policy by benchmark and pooled. |

**Caption.** Points show the time for tuned direct DFlash to finish each workload divided by the hierarchy time. Both use the same BF16 final target and threshold. Filled points use exact verification with a 48-token buffer. Open points use a one-nat threshold and a 64-token buffer. Bars show paired 95% bootstrap intervals. Values above one favor the hierarchy. The pooled comparison uses total prompt time across the four benchmarks.

The [table](data/table_middle_precision_standard.csv) also reports tokens per second, agreement with the final BF16 model, tokens committed per final check and comparisons with stock DFlash and BF16 autoregression. To redraw the figure, run `python plot.py` with Matplotlib installed.
