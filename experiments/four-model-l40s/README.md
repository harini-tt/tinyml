# Four-model L40S experiments

The [technical report](../engaging/technical-report.md#four-model-evaluation-on-l40s) covers the original 1,563-prompt exact comparison and the tuned 464-prompt Standard comparison. The [grouped paper table](experiment-1-tuned-table.tex), the [rendered table](experiment-1-tuned-table.png), the [figures](plots/), and the source JSON summaries are in this directory.

[Experiment summary](experiment-1-summary.md) · [Pilot, full-split, and tuned reproduction steps](reproduction.md)

## Llama batch-size follow-up

This study reuses the tuned Llama 3.1 8B checkpoints and the 256-prompt batch subset selected by the team’s Standard-panel runner. It compares tuned DFlash with the fixed-round hierarchy at batch sizes 1, 2, 4, and 8, under exact verification and one-nat relaxation. Batch size 1 runs through the same batch runner. The study retains Llama’s trained 10-token draft block.

The short guard checks actual eight-request concurrency and verifies each hierarchy policy before timing. Every timed arm and its trace run on the same physical L40S. The final report records completion-time and throughput ratios with paired bootstrap intervals over matched groups and acceptance length excluding bonus and correction tokens.

Prepare a checkout of the exact runner used on `main`. From the repository root, with the Modal CLI installed and access to the team workspace, run the following commands.

```sh
assets="$PWD/experiments/four-model-l40s"
stage=$(mktemp -d)
git archive 2c6db57 | tar -xf - -C "$stage"
git -C "$stage" apply "$assets/llama-batch-runner.patch"
cp "$assets/modal_llama_batch.py" "$assets/study.llama-batch-l40s.toml" "$stage/"
cd "$stage"
TINYML_GPU=L40S modal run --detach --profile amogus --env main modal_llama_batch.py::sweep
```

Use `--smoke-only` to run just the guard. The runner logs its attempt directory below `runs/llama-l40s-batch-v1/` on the `tinyml-experiments` volume. A finished attempt writes `paired-summary.json` next to the raw timing groups and trace-validation report.

[Llama batch sweep on Modal](https://modal.com/apps/amogus/main/ap-NsA9oJFkMqG6xjzBriSGq7)

The sweep is complete. See the [report section](../engaging/technical-report.md#llama-with-concurrent-requests), [verified batch results](llama-l40s-batch-v1-summary.json), and [batch-scaling figure](plots/fig_llama_batch_scaling.pdf). Run `python plot_llama_batch.py` with Matplotlib to reproduce the figure.

## Llama output quality

The quality follow-up uses the original batch-size-1 Standard timing outputs for all five Llama configurations. It runs the repository’s numeric GSM8K grader and executes the pinned HumanEval and MBPP tests in Modal CPU containers without network access, checkpoints, or secrets. The report gives pass counts and paired differences per benchmark. Chat contributes to the timing study and has no task grade in this evaluation.

Copy [the grading launcher](modal_llama_quality.py) into the checkout prepared above and launch it with the batch attempt printed by the sweep.

```sh
cp "$assets/modal_llama_quality.py" "$stage/"
cd "$stage"
TINYML_GPU=L40S modal run --detach --profile amogus --env main \
  modal_llama_quality.py::grade --after-attempt attempt-8e2de6a249a2
```

Grading starts after the batch report is saved and writes `results/llama-l40s-standard-quality-v1.json` on the shared volume. Its source hashes identify the exact timed completions used for scoring. [Dependent grading job on Modal](https://modal.com/apps/amogus/main/ap-tDovz1NaucatycjQET5zHS)

All five arms were graded. The [quality results](llama-l40s-standard-quality-v1.json) and [report table](../engaging/technical-report.md#llama-answer-quality-on-the-standard-panel) are available here.

## Gemma math and chat phase profile

The profile selects 16 GSM8K and 16 first-turn MT-Bench prompts from the pinned Standard manifest with seed 42. On one L40S, it first times stock DFlash and the exact tuned hierarchy without instrumentation, then replays both arms with synchronized phase timing. It records DFlash draft-model forward time, the hierarchy’s 4-bit middle verifier, both methods’ final BF16 verification, and the remaining decode work. Each phase is reported per generated token. The report retains any token differences between timed and profiled outputs so the synchronized replay can be interpreted alongside clean timings.

From the repository root, prepare the pinned source and apply the Gemma serving and instrumentation changes.

```sh
assets="$PWD/experiments/four-model-l40s"
stage=$(mktemp -d)
git archive 2c6db57 | tar -xf - -C "$stage"
git -C "$stage" apply \
  --include=sglang_engine/gemma_replica.py \
  --include=sglang_engine/runtime.py \
  --include=sglang_plugin/tinyml_sglang/worker.py \
  --include=sglang_plugin/tinyml_sglang/kv_diagnostics.py "$assets/retest.patch"
git -C "$stage" apply "$assets/tuned-transfer.patch"
git -C "$stage" apply "$assets/gemma-phase-profile.patch"
cp "$assets/gemma_phase_profile.py" "$stage/sglang_plugin/tinyml_sglang/"
cp "$assets/modal_gemma_profile.py" "$assets/study.gemma-profile-l40s.toml" "$stage/"
cd "$stage"
TINYML_GPU=L40S modal run --detach --profile amogus --env main modal_gemma_profile.py::run_profile
```

The workflow saves `profile-summary.json` under its attempt directory in `runs/gemma-l40s-phase-profile-v1/` on the team volume. [Gemma profile run on Modal](https://modal.com/apps/amogus/main/ap-vjENCKv2Y3LemnBqOv2Wpg)

The [verified summary](gemma-l40s-phase-profile-v1-summary.json) and [report table](../engaging/technical-report.md#why-gemma-speeds-up-math-and-slows-down-chat) use the four passes saved in `attempt-f89104fcecab`. The original post-run checker rejected the instrumented worker's log label. The summary was rebuilt from the saved logs, records and phase traces after verifying the hierarchy settings and all timed-to-profile token matches. The worker now preserves the activation log label expected by the checker.

## Matched-calibration rerun

This follow-up compares the original 32-sequence middle replicas with new 276-sequence replicas for Qwen3-4B, Llama 3.1 8B and Gemma 4 12B. Each new replica uses the team's q276 prompt file, independently generated BF16 rollouts from its own target, NVFP4A16 GPTQ and the same W8 output-projection conversion as the original stack. The launcher verifies prompt IDs and file hashes, and checks that none of the q276 prompts appear in the Standard evaluation panel. The team's original Qwen3-8B q276 result remains the reference.

For each model, one L40S times both replicas and all three DFlash controls on the 464-prompt Standard panel at batch size 1. Exact keeps the original 48-token buffer and early verification. Relaxed keeps the 64-token buffer and one-nat threshold. The summary includes direct q276-versus-q32 comparisons, speedups and output lengths against DFlash, and acceptance from verified trace replays. The original 32-sequence calibration differs in both size and prompt mix from q276. This comparison tests their combined effect.

From the repository root, prepare the pinned serving source and apply the transfer changes.

```sh
assets="$PWD/experiments/four-model-l40s"
stage=$(mktemp -d)
git archive 2c6db57 | tar -xf - -C "$stage"
git -C "$stage" apply \
  --include=sglang_engine/gemma_replica.py \
  --include=sglang_engine/runtime.py \
  --include=sglang_plugin/tinyml_sglang/worker.py \
  --include=sglang_plugin/tinyml_sglang/kv_diagnostics.py "$assets/retest.patch"
git -C "$stage" apply "$assets/tuned-transfer.patch"
cp "$assets/modal_matched_calibration.py" "$assets/study.matched-calibration-l40s.toml" "$stage/"
cd "$stage"
TINYML_GPU=L40S modal run --detach --profile amogus --env main modal_matched_calibration.py::run_suite
```

The controller prints the attempt directory under `runs/matched-calibration-l40s-v1/`. Each model's `timing-*/summary.json` is written after the matched comparisons and trace checks finish. To retry a failed model, pass `--model` with its key (`qwen3_4b`, `llama31_8b` or `gemma4_12b`) and the original `--attempt` ID. Verified sequences and checkpoints are reused. The timed comparisons start together on a fresh allocation. [First run on Modal](https://modal.com/apps/amogus/main/ap-MwlMwrpBeRhJOcHtDV5jWB)

## Matched-calibration quality and Llama transfer

The CPU grader scores the saved batch-size-1 q276 and tuned DFlash outputs from the matched-calibration runs on GSM8K, HumanEval and MBPP. It reports exact and relaxed quality differences separately, using matched prompts and the same grading tests. It commits one result per model under `results/q276-standard-quality-v1/` on the team volume. [Modal run](https://modal.com/apps/amogus/main/ap-unbmAduO0iCYnsc0TmbA13)

The Llama benchmark reuses the matched-calibration q276 checkpoint on one L40S. It times stock DFlash, tuned DFlash and the hierarchy across exact and relaxed settings. The team’s Untouched panel contains 320 prompts, with zero overlap with q276 calibration. Its 32 chat prompts also appear in Standard. The summary reports the full panel and pairs timings again on the 288 prompts absent from Standard. Results are saved under `runs/llama-l40s-q276-ood-v1/` on the team volume. [Verified benchmark summary](llama-l40s-q276-ood-v1-summary.json) · [Modal run](https://modal.com/apps/amogus/main/ap-OGzlIFkuArvSK9BivQKd6C)

To reproduce, prepare the pinned serving source as above through the `cd "$stage"` step. Then run:

```sh
cp "$assets"/modal_llama_quality.py "$assets"/modal_q276_quality.py \
  "$assets"/modal_llama_q276_ood.py .
TINYML_GPU=L40S modal run --detach --profile amogus --env main modal_q276_quality.py::grade
TINYML_GPU=L40S modal run --detach --profile amogus --env main modal_llama_q276_ood.py::benchmark
```
