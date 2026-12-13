# Four-model L40S experiments

This study compares STEVE with DFlash on Qwen3-4B, Qwen3-8B, Llama 3.1 8B and Gemma 4 12B. The [experiment summary](experiment-1-summary.md) separates two comparisons: exact verification on 1,563 prompts per model and tuned exact and relaxed verification on the 464-prompt Standard panel.

## Read the results

After [setup](../../README.md#installation-and-quick-start), run these commands from the repository root. Both use saved measurements and run offline.

```sh
bash reproduce.sh models
bash reproduce.sh figures
```

`models` prints eight CSV rows, one per model and verification policy. The exact baseline is stock DFlash; the relaxed baseline is tuned DFlash at the same one-nat threshold. Speedup above 1 means STEVE finished sooner. `figures` rebuilds the paper tables and charts in a new directory under `results/`. The live CLI targets Qwen3-8B only.

[Measurement methods](reproduction.md) · [Technical report](../engaging/technical-report.md#four-model-evaluation-on-l40s) · [Tuned table](experiment-1-tuned-table.png) ([LaTeX](experiment-1-tuned-table.tex)) · [Figure data](plots/l40s_four_model_data.csv)

## Llama batch-size follow-up

The [batch sweep](llama-l40s-batch-v1-summary.json) paired tuned DFlash and fixed-round STEVE on 256 Standard prompts, 64 per task. Both ran on the same L40S at batch sizes 1, 2, 4 and 8 with Llama’s trained 10-token draft block. The runner checked concurrency before timing and replayed each policy to verify its outputs. The [batch-scaling figure](plots/fig_llama_batch_scaling.pdf) shows paired bootstrap intervals over matched batches.

## Llama output quality

The [quality report](llama-l40s-standard-quality-v1.json) scores the saved batch-size-1 outputs for all five configurations. GSM8K uses numeric exact match. HumanEval and MBPP use pinned execution tests in isolated CPU containers. Chat contributes to timing only. See [pass counts and paired differences](../engaging/technical-report.md#llama-answer-quality-on-the-standard-panel).

## Gemma math and chat phase profile

We sampled 16 GSM8K and 16 first-turn MT-Bench prompts from Standard with seed 42. We timed stock DFlash and tuned exact STEVE without instrumentation, then replayed both with synchronized timing. Both replays matched all 32 timed sequences. The [phase summary](gemma-l40s-phase-profile-v1-summary.json), reconstructed from verified logs, records and traces, breaks down draft, replica, BF16 and other decode time per generated token. The [analysis](../engaging/technical-report.md#why-gemma-speeds-up-math-and-slows-down-chat) uses the uninstrumented passes for speedups.

## Matched calibration

We compared replicas calibrated on 32 and 276 sequences (q32 and q276) for [Qwen3-4B](matched-calibration-qwen3-4b-summary.json), [Llama](matched-calibration-llama31-8b-summary.json) and [Gemma](matched-calibration-gemma4-12b-summary.json). Qwen3-8B already used q276. Calibration size and prompt mix changed together, so the comparison measures their combined effect.

Each target generated its own BF16 rollouts for the same 276 prompts, disjoint from Standard. The replicas used NVFP4A16 GPTQ and a W8 output projection. For each model, one L40S timed both replicas and three DFlash controls at batch size 1 on Standard. The reports include paired speedups, output lengths and acceptance from verified trace replays.

The [quality comparison](../engaging/technical-report.md#answer-quality-with-matched-q276-calibration) pairs q276 with tuned DFlash at each threshold on GSM8K, HumanEval and MBPP. The [Llama transfer study](llama-l40s-q276-ood-v1-summary.json) also evaluates 320 Untouched prompts. None overlap calibration, but 32 chat prompts appear in Standard, so the report gives separate estimates for the 288 disjoint prompts.
