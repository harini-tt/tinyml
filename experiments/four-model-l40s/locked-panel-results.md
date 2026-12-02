# Four-model L40S locked-panel results

All four models completed 296 paired DFlash and hierarchy prompts on a single L40S per model. The runs used batch size one, a 4,096-token study context, a 2,048-token generation cap, exact hierarchy verification, and a 48-token hierarchy buffer. Qwen3-4B used scheduler overlap disabled for the hierarchy, with the plain DFlash launch unchanged.

Completion-time speedup is total DFlash completion time divided by total hierarchy completion time. Throughput speedup is the hierarchy-to-DFlash ratio of generated tokens per second. Acceptance length counts accepted candidate tokens per BF16 verification call and excludes correction or bonus tokens. Hierarchy acceptance comes from a separate verifier-trace pass. All traced prompts matched their timed hierarchy output token-for-token.

| Model | Benchmark | Pairs | Completion-time speedup (paired 95% CI) | Throughput speedup | DFlash accepted/check | Hierarchy accepted/check | DFlash/hierarchy exact outputs |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-8B | GSM8K | 128 | 1.14× (1.09–1.19) | 1.15× | 4.66 | 29.70 | 67/128 |
| Qwen3-8B | HumanEval | 128 | 0.97× (0.91–1.03) | 0.95× | 5.93 | 22.68 | 118/128 |
| Qwen3-8B | MT-Bench first turn | 40 | 0.69× (0.61–0.79) | 0.72× | 2.21 | 17.22 | 11/40 |
| Qwen3-4B | GSM8K | 128 | 0.89× (0.85–0.94) | 0.89× | 4.50 | 25.43 | 84/128 |
| Qwen3-4B | HumanEval | 128 | 0.80× (0.76–0.85) | 0.80× | 5.19 | 20.84 | 118/128 |
| Qwen3-4B | MT-Bench first turn | 40 | 0.44× (0.40–0.50) | 0.44× | 2.26 | 11.67 | 13/40 |
| Llama 3.1 8B | GSM8K | 128 | 1.00× (0.86–1.15) | 1.08× | 3.38 | 25.71 | 66/128 |
| Llama 3.1 8B | HumanEval | 128 | 1.01× (0.95–1.09) | 1.03× | 2.84 | 19.01 | 114/128 |
| Llama 3.1 8B | MT-Bench first turn | 40 | 0.68× (0.61–0.77) | 0.70× | 2.97 | 17.16 | 11/40 |
| Gemma 4 12B | GSM8K | 128 | 1.07× (1.03–1.12) | 1.07× | 4.96 | 30.86 | 83/128 |
| Gemma 4 12B | HumanEval | 128 | 0.89× (0.81–0.99) | 0.88× | 5.43 | 24.71 | 123/128 |
| Gemma 4 12B | MT-Bench first turn | 40 | 0.45× (0.41–0.52) | 0.46× | 2.18 | 12.36 | 10/40 |

Across the 296 prompts, every hierarchy took longer than DFlash. Qwen3-8B had the strongest math result at 1.14× completion-time speedup. Llama was near parity on math and code. Every model was slower on chat despite accepting more tokens per BF16 check. Exact output agreement measures token equality and does not score answer quality.

| Model | Overall completion-time speedup | Overall throughput speedup | Run |
|---|---:|---:|---|
| Qwen3-8B | 0.86× | 0.88× | [Modal run](https://modal.com/apps/amogus/main/ap-P9fdtNJXGnDwhLSAJW6YMD) |
| Qwen3-4B | 0.59× | 0.58× | [Modal run](https://modal.com/apps/amogus/main/ap-6rlcui0OYjeE9tN3ouEFFh) |
| Llama 3.1 8B | 0.86× | 0.91× | [Modal run](https://modal.com/apps/amogus/main/ap-IZNauoBj9iaJel7POwMUeA) |
| Gemma 4 12B | 0.66× | 0.66× | [Modal run](https://modal.com/apps/amogus/main/ap-K4DwXhFK4ZVe7VodOraGn0) |

## Full-split follow-up

The locked inputs match the pinned sources by prompt content as well as ID. If the full run uses the same settings and first-turn chat format, 1,191 GSM8K, 36 HumanEval, and 40 chat prompts remain per model. The [full-split map](full-split-map.json) lists every remaining ID and the known calibration overlaps. Thirty-six HumanEval prompts and 272 GSM8K prompts outside the panel overlap with one or more of the tested checkpoint calibration sets. Excluding that union leaves 919 further GSM8K and 40 further chat prompts, with the common calibration-disjoint HumanEval split already covered.

The subsequent full-split runs are complete. The [experiment summary](experiment-1-summary.md#full-evaluation-splits) links the full-split and common calibration-disjoint results.
