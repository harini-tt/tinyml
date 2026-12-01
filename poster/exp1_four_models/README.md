# Four-model hierarchy comparison on L40S

**Owner** · Ben Volokh

**Status** · Draft

**Claim** · Qwen3-8B and Llama 3.1 8B delivered the clearest overall gains. Exact hierarchy reached 1.42× and 1.34× versus stock exact DFlash, respectively. Relaxed hierarchy reached 1.68× and 1.80× versus tuned relaxed DFlash at the same one-nat threshold. Qwen3-4B and Gemma 4 12B gained on some benchmarks and stayed near parity or below overall.

**Setup** · NVIDIA L40S at batch size 1 on the same 464-prompt Standard panel for all four models. The panel has 128 prompts each from GSM8K, HumanEval and MBPP and 80 first-turn MT-Bench prompts.

**Source** · Saved four-model Standard summaries, including the team's original Qwen3-8B result. [Run summaries and reproduction notes](../../experiments/four-model-l40s/) · [Paper table in LaTeX](../../experiments/four-model-l40s/experiment-1-tuned-table.tex)

| Figure | Shows |
|---|---|
| `fig_l40s_four_model` | Overall completion-time speedup and hierarchy acceptance length for each model |
| `fig_l40s_speedup_by_benchmark` | Completion-time speedup by benchmark and model for each verification policy |
| `fig_gemma_decode_phases` | Supporting profile of where exact Gemma decoding spends time on math and chat |

**Caption.** Hierarchical speculative decoding on four models on NVIDIA L40S at batch size 1, using the same 464-prompt Standard panel. Exact hierarchy is compared with stock exact DFlash. Relaxed hierarchy is compared with tuned relaxed DFlash at the same threshold of one nat. Speedup is total baseline completion time divided by total hierarchy completion time over matched prompts. Error bars show paired 95% intervals. Acceptance length is the total accepted draft tokens divided by the total BF16 verifier calls.

**Gemma caption.** We profiled stock exact DFlash and the tuned exact hierarchy on 16 GSM8K and 16 first-turn MT-Bench prompts on one L40S at batch size 1. Bars show pooled decode milliseconds per generated token from synchronized replays. Timings exclude prompt prefill and include synchronization overhead. See the [profile results](../../experiments/four-model-l40s/gemma-l40s-phase-profile-v1-summary.json) for uninstrumented completion-time speedups and replay checks.

## Data and plotting

`data/l40s_four_model_data.csv` has one row per model, verification policy and benchmark, plus a pooled `all` row for each model and policy. It records the baseline arm, prompt count, completion-time speedup, paired interval bounds and accepted draft tokens per BF16 verifier call. `source` names the originating summary JSON. The CSV comes from `experiments/four-model-l40s/plot_tuned_transfer.py`.

`data/gemma_decode_phases.csv` has one row per benchmark and method, with the prompt and token counts and the per-token phase timings from the verified Gemma profile.

Run `python plot.py` with Matplotlib 3.7 or later from this folder or a standalone copy. It reads only the committed CSVs and renders each figure as a PDF and a 300 dpi PNG.
