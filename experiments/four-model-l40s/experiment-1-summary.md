# Experiment #1 · Four-model L40S evaluation

**Completed November 29, 2026.** All four models completed the full-split evaluation, including the 296-prompt comparison.

We compare one-server hierarchical speculative decoding against plain DFlash on one NVIDIA L40S per paired shard. Both methods process the same prompts at batch size 1, with a 4,096-token study context and a 2,048-token generation cap. The hierarchy uses a 48-token buffer and exact BF16 verification. Qwen3-4B runs the hierarchy with scheduler overlap disabled for stability. [Setup and run commands](reproduction.md)

Completion-time speedup is total DFlash completion time divided by total hierarchy completion time. Values above 1.00× favor the hierarchy. Acceptance length is the number of accepted candidate tokens per BF16 verification call, excluding correction and bonus tokens. Hierarchy acceptance comes from a separate trace pass.

## Full evaluation splits

The [paper table](experiment-1-table.tex) places speedup and acceptance length side by side for each benchmark, with paired method rows for each model.

The full evaluation covers 1,319 GSM8K prompts, 164 HumanEval prompts, and all 80 first-turn MT-Bench prompts from Spec-Bench, for 1,563 pairs per model. The report also includes a common 1,255-prompt subset after excluding known calibration overlap across checkpoint builds.

| Model | GSM8K | HumanEval | MT-Bench first turn | Overall completion-time speedup (paired 95% CI) | Report |
|---|---:|---:|---:|---:|---|
| Qwen3-8B | 1.19× | 0.98× | 0.69× | 1.05× (1.02–1.09) | [Saved report](fourmodel-full-v1-qwen3-8b-summary.json) |
| Qwen3-4B | 0.89× | 0.82× | 0.44× | 0.74× (0.71–0.78) | [Saved report](fourmodel-full-v1-qwen3-4b-summary.json) |
| Llama 3.1 8B | 1.07× | 1.03× | 0.66× | 0.99× (0.96–1.02) | [Saved report](fourmodel-full-v1-llama31-8b-summary.json) |
| Gemma 4 12B | 1.05× | 0.95× | 0.46× | 0.87× (0.84–0.91) | [Saved report](fourmodel-full-v1-gemma4-12b-summary.json) |

| Model | GSM8K accepted tokens/check | HumanEval accepted tokens/check | MT-Bench accepted tokens/check |
|---|---:|---:|---:|
| Qwen3-8B | 4.77 → 30.60 | 5.94 → 23.15 | 2.18 → 16.51 |
| Qwen3-4B | 4.52 → 25.53 | 5.20 → 21.10 | 2.20 → 11.36 |
| Llama 3.1 8B | 3.42 → 25.47 | 2.80 → 19.22 | 2.85 → 17.00 |
| Gemma 4 12B | 4.87 → 30.53 | 5.55 → 25.30 | 2.12 → 12.23 |

Acceptance values show DFlash → hierarchy. For each model, the acceptance trace reproduced all 1,563 timed hierarchy outputs token-for-token. The hierarchy accepted more candidate tokens per check on every benchmark and took longer on every chat run in aggregate.

Qwen3-8B improved completion time on GSM8K and across the full split. On the common calibration-disjoint subset, its overall estimate was 1.03× (paired 95% CI 0.99–1.07). Llama improved GSM8K completion time, finished near parity overall, and had a 0.97× estimate on that same subset (paired 95% CI 0.94–1.01).

Gemma improved GSM8K completion time and took longer overall. On the common calibration-disjoint subset, its overall estimate was 0.84× (paired 95% CI 0.80–0.89).

On Qwen3-4B, the hierarchy accepted more candidate tokens per check and took longer on all three benchmarks. Overall throughput was 0.74× DFlash. The common calibration-disjoint subset gave 0.72× completion-time speedup (paired 95% CI 0.68–0.76). [Qwen3-4B metrics](fourmodel-full-v1-qwen3-4b-summary.json)

## Completed 296-prompt comparison

Each model ran the same 128 GSM8K, 128 HumanEval, and 40 first-turn MT-Bench prompts. This panel is included in the full evaluation splits. The table reports completion-time speedup.

| Model | GSM8K | HumanEval | MT-Bench first turn | Overall |
|---|---:|---:|---:|---:|
| Qwen3-8B | 1.14× | 0.97× | 0.69× | 0.86× |
| Qwen3-4B | 0.89× | 0.80× | 0.44× | 0.59× |
| Llama 3.1 8B | 1.00× | 1.01× | 0.68× | 0.86× |
| Gemma 4 12B | 1.07× | 0.89× | 0.45× | 0.66× |

Qwen3-8B and Gemma improved GSM8K completion time on the panel. All four models took longer overall and on chat, and all four accepted more candidate tokens per BF16 check on every benchmark. [Panel results with acceptance lengths and confidence intervals](locked-panel-results.md)

## Tuned batch-size-1 follow-up

The follow-up uses the 464-prompt Standard panel from the paper suite. Each model runs five paired configurations on one L40S. Exact hierarchy uses a 48-token buffer and early verification. Relaxed hierarchy uses a 64-token buffer and a one-nat threshold. Both use an INT4 drafter, W8 replica projection, and shared BF16 prefill. Speedups below use total completion time, with paired 95% intervals. Acceptance counts candidate tokens per BF16 call. [Setup](reproduction.md#tuned-batch-size-1-follow-up)

| Model | Exact vs. stock DFlash | Exact vs. tuned exact DFlash | Relaxed vs. tuned relaxed DFlash | Exact / relaxed acceptance length | Report |
|---|---:|---:|---:|---:|---|
| Qwen3-4B | 0.98× (0.95–1.02) | 0.91× (0.88–0.95) | 1.03× (0.96–1.10) | 14.42 / 34.46 | [Saved report](fourmodel-tuned-v1-qwen3-4b-summary.json) |
| Qwen3-8B | 1.42× (1.38–1.46) | 1.32× (1.28–1.35) | 1.68× (1.62–1.73) | 16.83 / 45.74 | [Main paper-suite report](fourmodel-tuned-v1-qwen3-8b-main-summary.json) |
| Llama 3.1 8B | 1.34× (1.29–1.39) | 1.24× (1.20–1.28) | 1.80× (1.71–1.89) | 14.21 / 44.33 | [Saved report](fourmodel-tuned-v1-llama31-8b-summary.json) |
| Gemma 4 12B | 0.96× (0.92–1.02) | 0.92× (0.88–0.97) | 0.94× (0.87–1.01) | 16.80 / 34.91 | [Saved report](fourmodel-tuned-v1-gemma4-12b-summary.json) |

All 464 traced hierarchy outputs matched the timed outputs under each policy for all four models. The Qwen3-8B row comes from the team's `exp2_std_table1` run on the identical manifest. Llama reached 1.19× stock DFlash on exact chat and 1.66× tuned relaxed DFlash on relaxed chat. Qwen3-4B reached 1.24× stock DFlash on exact GSM8K and 0.88× on exact chat. Gemma reached 1.38× stock DFlash on exact GSM8K, 1.30× on MBPP, and 0.81× on chat. Under relaxed verification, Gemma reached 1.47× tuned relaxed DFlash on GSM8K, 1.41× on MBPP, and 0.76× on chat.

### Presentation figures

- [Four-model speedup and acceptance length](../../poster/exp1_four_models/fig_l40s_four_model.pdf) shows aggregate completion-time ratios with paired 95% intervals and measured accepted candidate tokens per BF16 check. The exact series uses stock DFlash. The relaxed series uses tuned relaxed DFlash at a one-nat threshold.
- [Speedup by benchmark](../../poster/exp1_four_models/fig_l40s_speedup_by_benchmark.pdf) breaks the same comparisons down by dataset. The MT-Bench panel covers first turns only.
- [Figure data](plots/l40s_four_model_data.csv) records each estimate, interval, comparison baseline, and source report. Rebuild the figures with `python plot_tuned_transfer.py` from the experiment folder in an environment with Matplotlib.
