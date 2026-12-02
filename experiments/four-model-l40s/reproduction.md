# Experiment 1 on L40S

This directory saves the corrected one-server pilot launchers, code, studies, and trial plans as [a patch](retest.patch) against merged main at `575f88aa7ab124ec11ad7af42f19e35721824d3b`. It also contains [the paired pilot metrics](pilot-results.json). Raw prompt records and GPU logs are stored on the team Modal volume `tinyml-experiments` in `amogus/main`.

Each pilot uses batch size one, a 256-token generation cap, and eight shared prompts each from GSM8K, HumanEval, and first-turn Spec-Bench chat. The hierarchy uses the in-process BF16 verifier and a 48-token buffer. Gemma restores processor and configuration metadata in a temporary serving view of its existing quantized export and uses Triton extend attention for the verifier. Llama uses the team’s existing Modal secret `tinyml-llama-hf`.

## Paired pilot results

The hierarchy’s speedup is its generation throughput divided by DFlash throughput. The table uses eight paired prompts per benchmark, batch size one, and a 256-token cap. GSM8K uses the runner’s exact-answer grading. HumanEval uses the original execution tests in a separate CPU-only Modal grader. [Grading run](https://modal.com/apps/amogus/main/ap-sK3z2sXXqVq0yhCuDqlVZC)

| Model | GSM8K speedup | GSM8K correct DFlash → hierarchy | HumanEval speedup | HumanEval passed DFlash → hierarchy | Chat speedup |
|---|---:|---:|---:|---:|---:|
| Qwen3-8B | 2.08× | 5/8 → 6/8 | 1.03× | 8/8 → 8/8 | 0.65× |
| Qwen3-4B | 2.01× | 5/8 → 6/8 | 0.79× | 5/8 → 5/8 | 0.37× |
| Llama 3.1 8B | 1.60× | 7/8 → 6/8 | 0.99× | 3/8 → 3/8 | 0.58× |
| Gemma 4 12B | 1.00× | 2/8 → 2/8 | 1.36× | 8/8 → 8/8 | 0.50× |

The small panels show how the methods behaved on these prompts. The Qwen3-4B hierarchy used scheduler overlap disabled, with the plain DFlash launch unchanged. [Qwen3-4B grading run](https://modal.com/apps/amogus/main/ap-F6n24vSR68gH1DOGxV7frb) Chat has timing and output agreement but no quality grades.

## Reproduce the saved pilot

From the repository root, create a separate checkout of the pinned source and apply the patch.

```sh
repo="$PWD"
checkout="$(mktemp -d)"
git archive 575f88aa7ab124ec11ad7af42f19e35721824d3b | tar -x -C "$checkout"
git -C "$checkout" apply "$repo/experiments/four-model-l40s/retest.patch"

modal volume get --profile amogus --env main tinyml-experiments \
  data/manifests/evaluation.jsonl "$checkout/evaluation.jsonl"
curl -fsSL \
  https://raw.githubusercontent.com/hemingkx/Spec-Bench/fd2c1cd7d2201ef71db4c5f4e455008f017967bf/data/spec_bench/question.jsonl \
  -o "$checkout/spec-bench.jsonl"
python3 "$repo/experiments/four-model-l40s/build_manifests.py" \
  "$checkout/evaluation.jsonl" "$checkout/spec-bench.jsonl" "$checkout"
cd "$checkout"
```

For the Qwen3-4B single-prompt diagnostic with synchronous CUDA launches, use the command below. Choose a fresh output name for each rerun.

```sh
TINYML_GPU=L40S modal run --detach --profile amogus --env main \
  modal_one_server_retest.py::serve \
  --command 'run.py --study study.pilot-qwen3-4b-single-prompt-blocking.toml run --plan pilot-qwen3-4b-single-prompt-plan.jsonl --manifest pilot-qwen3-4b-single-prompt-manifest.jsonl --backend sglang --output runs/fourmodel-retest-qwen3-4b-single-prompt-blocking-repro'
```

For the matched panel, use the same launcher with `study.pilot-<model>-one-server-panel.toml`, `pilot-<model>-one-server-panel.jsonl`, and `pilot-one-server-panel.jsonl`. For Llama, use `modal_one_server_llama_retest.py::serve`.

## Qwen3-4B eager drafter retest

This diagnostic disables decode graph capture for the DFlash drafter while preserving the replica and BF16 verifier graph settings. The launcher first runs the isolated GSM8K prompt, then starts the paired pilot in the same Modal task if the prompt passes.

```sh
TINYML_GPU=L40S modal run --detach --profile amogus --env main \
  modal_one_server_retest.py::qwen4_eager_drafter
```

The follow-up changes only the eager drafter’s attention backend to Triton. The BF16 verifier and replica retain their original attention settings.

```sh
TINYML_GPU=L40S modal run --detach --profile amogus --env main \
  modal_one_server_retest.py::qwen4_triton_drafter
```

### Match the scheduler setting used in the working 4B configuration

Ani’s working Qwen3-4B study disables SGLang scheduler overlap for the hierarchical server. The failing Modal pilot left it on, and its CUDA error stack includes `event_loop_overlap`. This retest adds only `--disable-overlap-schedule` to the original hierarchy launch. It keeps the same checkpoint, FlashInfer drafter, generation cap, and plain DFlash baseline.

```sh
TINYML_GPU=L40S modal run --detach --profile amogus --env main \
  modal_one_server_retest.py::serve \
  --command 'run.py --study study.pilot-qwen3-4b-one-server-panel-no-overlap.toml run --plan pilot-qwen3-4b-one-server-panel.jsonl --manifest pilot-one-server-panel.jsonl --backend sglang --output runs/fourmodel-qwen3-4b-no-overlap-repro'
```

## Candidate shared panel

Ani’s [related L40S/A6000 protocol](https://github.com/harini-tt/tinyml/blob/1cda3f2d9dce40806f4603a8b2508ea34ba94740/experiments/engaging/a6000-replica-study/protocol.md) specifies 128 GSM8K tasks, 128 HumanEval tasks, and 40 first-turn MT-Bench prompts. The Modal math/code manifest matches the [Engaging evaluation lock](https://github.com/harini-tt/tinyml/blob/1cda3f2d9dce40806f4603a8b2508ea34ba94740/tools/engaging/panel-lock.json) byte for byte at SHA-256 `b3521d3e553d1d8907d29bb847231333807a895248f51bb5c78b90de40bde30f`. Its chat manifest was reconstructed from the pinned Spec-Bench source with the registered SHA-256 `0604c86040ca56c5c5dbf6886f837f858198ea6ed5483757d8b0086d1c036c89`. Its chat runs use a 4,096-token context and a 2,048-token response cap. This is a candidate for aligning results across the team. The document covers assignment items 6 and 8, so the datasets and sample sizes for the four-model experiment still need confirmation.

Ani’s [Engaging L40S Qwen3-4B result](https://github.com/harini-tt/tinyml/blob/1cda3f2d9dce40806f4603a8b2508ea34ba94740/experiments/engaging/a6000-replica-study/measurements/l40s-4b-frontier.json) covers the locked 256-prompt math/code panel. It uses the same pinned Qwen target, drafter, and SGLang revisions as the Modal pilot, with Ani’s verified q276 middle checkpoint in place of the Modal pilot’s 32-sample build. The [handoff](https://github.com/harini-tt/tinyml/blob/1cda3f2d9dce40806f4603a8b2508ea34ba94740/experiments/engaging/a6000-replica-study/handoff.md) reports 0.98× completion-time speedup versus DFlash in exact mode at buffer 48, with a paired 95% interval of 0.94–1.02. The same handoff reports a Qwen3-4B chat comparison on A6000 and an unqualified L40S chat attempt. Use the Engaging result as a separate reference until the team confirms the four-model protocol and matches the checkpoint, runner, and timing metric.

## Prepare the 296-prompt comparison

Use [the panel preparation script](prepare_locked_panel.py) with the downloaded math/code manifest and the reconstructed `team-chat40.jsonl`. It checks both registered hashes and creates a shared manifest, a paired timing study, and a separate hierarchy trace study per model. These configurations use batch size one, a 4,096-token context, a 2,048-token generation cap, exact verification, and a 48-token buffer. The four studies and manifests passed local validation. Qwen3-4B uses the scheduler setting from its successful pilot and still needs a GPU smoke at the increased limits.

```sh
python3 "$repo/experiments/four-model-l40s/prepare_locked_panel.py" \
  "$checkout/evaluation.jsonl" "$checkout/team-chat40.jsonl" "$checkout" --label locked-v1
```

For each model, the timing study is named `study.pilot-<model>-one-server-locked.toml`. Use `pilot-<model>-one-server-panel.jsonl` as the paired plan. The trace study has suffix `-trace.toml` and uses `pilot-<model>-one-server-locked-trace.jsonl`. Both read `pilot-locked-panel.jsonl`. The trace study writes native verifier events to the team volume under `results/fourmodel-locked-v1-<model>-verifier.jsonl`. Use a fresh label and output directory for repeats. Keep trace timing separate from the paired timing run.

After downloading the timing records, the separate hierarchy records, and the verifier events, run the [locked-panel summarizer](summarize_locked_panel.py). It verifies prompt pairing and replays the trace before reporting completion-time ratios, throughput ratios, accepted tokens per BF16 check, and how many traced outputs match the uninstrumented run.

```sh
python3 "$repo/experiments/four-model-l40s/summarize_locked_panel.py" \
  "$checkout" "$timed_records" "$traced_records" "$trace_events"
```

## Locked-panel outcome

All four models completed the 296-prompt locked comparison and separate verifier traces. See [the combined results table](locked-panel-results.md), [the validated summaries](locked-panel-results.json), and [the remaining prompt IDs for a full-split extension](full-split-map.json).

## Run the locked panel on Modal

The [locked-panel launcher builder](build_locked_launcher.py) creates a detached pipeline for each model after the configured-cap smoke validates. The pipeline runs both methods on the same L40S, collects a separate hierarchy trace, and saves the per-model summary if the trace validates. Each model has a three-hour GPU timeout.

```sh
cp "$repo/experiments/four-model-l40s/summarize_locked_panel.py" "$checkout/"
python3 "$repo/experiments/four-model-l40s/build_locked_launcher.py" "$checkout"
cd "$checkout"
TINYML_GPU=L40S modal run --detach --profile amogus --env main \
  modal_locked_panel.py::public_model --model qwen3-8b
TINYML_GPU=L40S modal run --detach --profile amogus --env main \
  modal_locked_panel.py::llama_model
```

Use the public entry point for Qwen3-4B and Gemma. With label `locked-v1`, each model writes three run directories under `runs/fourmodel-locked-v1-<model>-{smoke,timing,trace}` and saves validated metrics to `results/fourmodel-locked-v1-<model>-summary.json` on the team volume.

| Model | Locked-panel Modal run |
|---|---|
| Qwen3-8B | [Completed timing and trace](https://modal.com/apps/amogus/main/ap-P9fdtNJXGnDwhLSAJW6YMD) |
| Qwen3-4B | [Completed timing and trace](https://modal.com/apps/amogus/main/ap-6rlcui0OYjeE9tN3ouEFFh) |
| Llama 3.1 8B | [Completed timing and trace](https://modal.com/apps/amogus/main/ap-IZNauoBj9iaJel7POwMUeA) |
| Gemma 4 12B | [Completed timing and trace](https://modal.com/apps/amogus/main/ap-K4DwXhFK4ZVe7VodOraGn0) |

## Full-split extension

All four full-split evaluations are complete. See the [experiment #1 summary](experiment-1-summary.md) and [paper table](experiment-1-table.tex).

The full-split extension reuses the completed 296 prompt pairs per model and runs the remaining 1,267 prompts in two disjoint shards. It uses the pinned GSM8K test split (1,319), HumanEval (164), and the first turn of all 80 MT-Bench items in Spec-Bench. Both methods use the same input rows within each shard and retain the locked timing and decoding settings. Each shard pairs both methods on one L40S and collects independent hierarchy verification traces. The combined report includes the full splits and a common subset that excludes known replica calibration overlap.

After preparing the locked checkout and downloading the pinned public datasets in the [full-split map](full-split-map.json), prepare and launch from the repository root. The HumanEval source can be supplied as the original gzip file.

```sh
python3 "$repo/experiments/four-model-l40s/prepare_full_extension.py" \
  "$gsm8k_test_jsonl" "$humaneval_jsonl_gz" "$checkout/spec-bench.jsonl" \
  "$repo/experiments/four-model-l40s/full-split-map.json" "$checkout"
cp "$repo/experiments/four-model-l40s/"{summarize_full_extension.py,summarize_locked_panel.py,full-split-map.json} "$checkout/"
python3 "$repo/experiments/four-model-l40s/build_full_launcher.py" "$checkout"
cd "$checkout"
TINYML_GPU=L40S modal run --detach --profile amogus --env main \
  modal_full_splits.py::full_pipeline --model qwen3-8b
```

The other model keys are `qwen3-4b`, `llama31-8b`, and `gemma4-12b`. The detached controller stops a model if a shard fails. On success it validates the original and new study settings and aggregates all recorded rows into `results/fourmodel-full-v1-<model>-summary.json`. A GPU shard has a three-hour timeout. Reusing the same label resumes from completed stage summaries.

| Model | Full-split extension |
|---|---|
| Qwen3-8B | [Retry](https://modal.com/apps/amogus/main/ap-xGbyxd25nZW4IZ4mZRMt1L), [original](https://modal.com/apps/amogus/main/ap-TVvUwtvbAx6b5lwoQuephq) |
| Qwen3-4B | [Retry](https://modal.com/apps/amogus/main/ap-Dy4Ia2YAxpYCSe03aeFEqn), [original](https://modal.com/apps/amogus/main/ap-W1n2GRHae8rbtxMPnKXqoZ) |
| Llama 3.1 8B | [Retry](https://modal.com/apps/amogus/main/ap-FJzq491r88QiXZrIjKfYlY), [original](https://modal.com/apps/amogus/main/ap-seoXyPxY4KNlQXbv6ODWOQ) |
| Gemma 4 12B | [Modal](https://modal.com/apps/amogus/main/ap-PQb5VKPNGrvHs4y2pmhhHN) |

## Tuned batch-size-1 follow-up

The follow-up uses the paper runner from `main` at `2c6db57`, the previously validated per-model serving fixes, and the team's 464-prompt `standard_v1.jsonl` panel. Its five arms are stock DFlash, tuned exact DFlash, tuned exact hierarchy, tuned relaxed DFlash, and tuned relaxed hierarchy at a one-nat threshold. The hierarchy uses a W8 replica vocabulary projection, an INT4 DFlash drafter, and shared BF16 prefill. Exact verification uses a 48-token buffer and the paper's early-verification parameters. Relaxed verification uses a 64-token buffer. Llama retains its trained 10-token DFlash block size.

In a temporary archive of `2c6db57`, copy `sglang_engine/{gemma_replica,runtime}.py` and `sglang_plugin/tinyml_sglang/{worker,kv_diagnostics}.py` from the prepared full-split checkout, together with each model's `study.pilot-<model>-one-server-full-v1-s1.toml`. Apply [the transfer patch](tuned-transfer.patch) and copy [the Modal launcher](modal_tuned_transfer.py) to the archive root. Run the launcher from there.

```sh
TINYML_GPU=L40S modal run --detach --profile amogus --env main \
  modal_tuned_transfer.py::transfer --model qwen3-4b
```

The launcher exports model-specific checkpoints to separately named paths, then smoke-tests the five arms. The launcher defaults to smoke only. A subsequent run with `--no-smoke-only` reuses completed exports, repeats the smoke gate, and proceeds to timing and verifier traces. The study keys for the other models are `llama31-8b` and `gemma4-12b`.

| Model | Export and smoke run |
|---|---|
| Qwen3-4B | [Export and smoke](https://modal.com/apps/amogus/main/ap-BFXWyH32QJo90uA8LHXiPW), [queued timing after smoke](https://modal.com/apps/amogus/main/ap-HUHU7XUqJIvJgpPeBexS3F) |
| Llama 3.1 8B | [Export, smoke, and conditional timing](https://modal.com/apps/amogus/main/ap-LzOqOY7UsKDLx86Plcw1kv) |
| Gemma 4 12B | [Export, smoke, and conditional timing](https://modal.com/apps/amogus/main/ap-Lqvdr0fjRtBr8vj6tKXhTw) |

The transfer patch extends the Qwen shared-prefill implementation to Llama and Gemma Unified. It preserves Gemma's tied input embedding, creates a separate packed replica projection, and translates the two sliding-window KV allocations independently. GPU smoke requires proof of the shared BF16 prefill and verifies the copied rows before collecting timing results.

## Context-cap and cache diagnostics

The panel preparation script also emits `pilot-locked-cap-smoke-manifest.jsonl` and `pilot-<model>-locked-cap-smoke.jsonl` for one chat prompt in both arms. Use the locked timing study and the appropriate public or Llama launcher. These checks validate loading and generation at the configured limits. Their outputs may stop before the 2,048-token cap. The initial Modal jobs retained the smaller 4,096-token KV pool for Llama and Gemma. The preparation script now reserves at least 4,160 KV slots so SGLang can keep its 64-token server headroom. That adjustment has passed configuration validation and still needs a GPU check. The initial smokes completed both methods for all three models. The paired completions used 83 tokens for Qwen3-8B, 73 for Llama, and 85 for Gemma, so the tests did not reach the generation cap or the context boundary.

The Qwen3-4B cache diagnostic adds a host-side guard before eager KV stores and verifies the planned BF16 verifier write slots. It retains the paired Triton-drafter setup that fails on its first timed hierarchy prompt. The extra synchronizations affect timing, so these records are diagnostic.

```sh
TINYML_GPU=L40S modal run --detach --profile amogus --env main \
  modal_one_server_retest.py::serve \
  --command 'run.py --study study.pilot-qwen3-4b-one-server-panel-kv-bounds.toml run --plan pilot-qwen3-4b-one-server-panel.jsonl --manifest pilot-one-server-panel.jsonl --backend sglang --output runs/fourmodel-qwen3-4b-kv-bounds-repro'
```

## Run records

| Model or diagnostic | Modal run |
|---|---|
| Qwen3-8B paired pilot | [Completed](https://modal.com/apps/amogus/main/ap-6kucSH3ILlNHuONQDp8h2C) |
| Llama 3.1 8B paired pilot | [Completed](https://modal.com/apps/amogus/main/ap-CqH4h2BgbinjAxCXDPi3cK) |
| Gemma 4 12B paired pilot | [Completed](https://modal.com/apps/amogus/main/ap-rKVFE8tOLgJU1QTjMDi4ho) |
| Qwen3-4B paired pilot | [CUDA illegal memory access](https://modal.com/apps/amogus/main/ap-sE8wiwXUKAno3UOmXpuCSq) |
| Qwen3-4B isolated prompt | [Crash reproduced](https://modal.com/apps/amogus/main/ap-IVJkKzHzoNb64vsX3O2Gdp) |
| Qwen3-4B isolated prompt with metadata pipeline disabled | [Crash reproduced](https://modal.com/apps/amogus/main/ap-eRHTaWbFK1FEQxNxtALEVL) |
| Qwen3-4B isolated prompt with synchronous CUDA launches | [CUDA illegal memory access during DFlash drafter graph replay](https://modal.com/apps/amogus/main/ap-mLh3rj5iEjboxMaxFodOj6) |
| Qwen3-4B eager drafter startup attempts | [First startup check](https://modal.com/apps/amogus/main/ap-CglEXkoTfhY9dGe2W7Rszo) · [Explicit no-capture check](https://modal.com/apps/amogus/main/ap-Buy7exT02v1cf0efJbcHeb) |
| Qwen3-4B eager drafter retest with corrected runner check | [CUDA illegal memory access persisted with eager drafter](https://modal.com/apps/amogus/main/ap-WWTzHxra39mb3iYvfG2RMj) |
| Qwen3-4B eager drafter with synchronous CUDA launches | [Illegal memory access in the drafter’s FlashInfer paged-KV attention call](https://modal.com/apps/amogus/main/ap-gKFZieNeB9IhAeESazuwk2) |
| Qwen3-4B eager Triton drafter | [Isolated prompt passed. Paired pilot completed DFlash and hit an out-of-range KV-cache write on the first timed hierarchy prompt.](https://modal.com/apps/amogus/main/ap-butdJf5Slgc5JtBroa6osa) |
| Qwen3-8B context-cap smoke | [Both methods completed the prompt at the configured caps](https://modal.com/apps/amogus/main/ap-Lua1hXVc97CqMvSlZPOjEh) |
| Llama 3.1 8B context-cap smoke | [Both methods completed the prompt. Server reported KV pool headroom warning.](https://modal.com/apps/amogus/main/ap-kaYgetDDastBW3HfnAOp6u) |
| Gemma 4 12B context-cap smoke | [Both methods completed the prompt. Server reported KV pool headroom warning.](https://modal.com/apps/amogus/main/ap-g9YoJmEb35mum0XXnpczfh) |
| Qwen3-4B KV write bounds | [CUDA illegal access persisted. The host guard did not report an invalid slot.](https://modal.com/apps/amogus/main/ap-pxhPEZrTqEUtOabkUKx1zw) |
| Qwen3-4B with hierarchy scheduler overlap disabled | [Completed all 48 method/prompt rows](https://modal.com/apps/amogus/main/ap-KAGSx86mJhQeZhNAXeReph) |

The saved pilot metrics include both throughput and elapsed-time ratios, exact output matches, and generated tokens per BF16 verification call. The [output audit](audit_outputs.py) also records exact agreement among pairs where neither method hit the generation cap and the runner’s GSM8K exact-answer scores. The saved metrics include HumanEval execution grades from the separate CPU grader. True accepted candidate tokens per call require verifier traces for the hierarchy.
