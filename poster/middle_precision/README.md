# Middle-model precision on GSM8K (item 8)

**Owner** Ani

**Status** Final for the controlled one-benchmark ablation.

**Claim** With relaxed verification, INT4 and NVFP4 delivered 314 tokens/s on one L40S, compared with 253 tokens/s for INT8 and FP8. Exact throughput clustered between 215 and 222 tokens/s.

**Setup** Qwen3-8B, one L40S, batch size 1, thinking disabled, 128 GSM8K questions. The BF16 final verifier, learned DFlash drafter, vocabulary projection, activations and KV cache were fixed. All four middle checkpoints used weight-only quantization.

**Source** Engaging job `31002730`, suite `middle-fp8`. [Measurements and paired intervals](../../experiments/engaging/a6000-replica-study/measurements/l40s-8b-middle-fp8.json) · [Table builder](../../tools/plot_middle_precision.py)

| Figure | Shows |
|---|---|
| fig_middle_precision | End-to-end throughput, completion-time speedup over direct DFlash at the same slack, middle-round latency and BF16 argmax agreement for the four requested formats. |

**Caption.** Varying the weights of the Qwen3-8B middle replica on GSM8K (128 prompts, one L40S, batch size 1). Filled points use exact verification and a 48-token buffer. Open points use a one-nat threshold and a 64-token buffer. (a) Generated tokens divided by total request time. (b) Time for direct DFlash to finish the same prompts divided by hierarchy time, including any change in output length. Both methods use the same threshold and BF16 target. The exact control is stock DFlash. Error bars give 95% paired bootstrap intervals over 2,000 resamples of the questions. (c) Mean synchronized time per inner drafting round. (d) Fraction of all proposed token positions matching the final BF16 argmax, including positions beyond the first rejection. The last two panels use instrumented replays. All 1,024 replays reproduced the timed tokens. The separate dense BF16 control is reported in the [study handoff](../../experiments/engaging/a6000-replica-study/handoff.md#l40s-precision-results-on-gsm8k).

## Scope against main

The original assignment asked for one benchmark. The run covers all four formats and all three metrics specified for Qwen3-8B/L40S in the [item 8 roadmap](https://github.com/harini-tt/tinyml/blob/c054483ec6a420cdef30ebe9794a9cfda552215c/HANDOFF.md). Its 128 question IDs, question texts and gold answers exactly match the GSM8K slice of the 464-prompt Standard suite. Within each policy only the middle format changes. The present figure has no four-format results on HumanEval, MBPP, chat, SVAMP, BigCodeBench or translation.

The paper configuration uses a W8 vocabulary projection, INT4 learned drafter, shared BF16 prefill and early risk checks for exact hierarchy. The controlled sweep used BF16 projection and learned drafter weights, ordinary prefill, and no early risk check. The paper's 464-prompt Standard and 320-prompt OOD tables use NVFP4 for the middle replica. They cannot supply the other precision rows. See the [paper study](https://github.com/harini-tt/tinyml/blob/c054483ec6a420cdef30ebe9794a9cfda552215c/experiments/studies/study.exp2.l40s.toml) and [paper runner](https://github.com/harini-tt/tinyml/blob/c054483ec6a420cdef30ebe9794a9cfda552215c/sglang_engine/exp2_runner.py).

## Data and reproduction

Each row of [the plot table](data/table_middle_precision.csv) is one format and verification policy. The table includes direct-control throughput and records the two ends of the paired completion-time interval. Agreement is proposal-weighted and round latency is call-weighted. Both are descriptive trace aggregates. The absolute throughput in panel (a) and the speedup in panel (b) can rank formats differently when output lengths differ.

Rebuild the table and figures from the repository root with `uv run --locked --with matplotlib python -m tools.plot_middle_precision`. To redraw from the bundled table alone, run `python plot.py` inside this folder with Matplotlib installed.
