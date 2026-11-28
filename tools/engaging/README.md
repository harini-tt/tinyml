# Engaging experiments

Run commands from the repository root at the validation commit. Use a scratch directory for checkpoints, images, caches and job outputs. CPU image builds and model downloads can overlap with scheduler inspection. The GPU job binds scratch explicitly and preserves the device assigned by Slurm.

## Prepare the inputs

Use Python 3.12 to reconstruct the pinned public datasets and check the committed panel hashes. The first four ordinary smoke prompts use up to 96 output tokens. Two extra prompts exercise one- and two-token budgets. The separate kernel warm-up uses at most 64 tokens.

```sh
python -m tools.engaging_data
python -m tools.engaging_bench plan
sinfo -h -N -o '%P %G' | sort -u
```

Set the shell variable `state` to an absolute project scratch directory. The CPU jobs build from the same CUDA base and source commits as the project's Modal environments. The serve image checks its imports and runs focused tests. Use an existing compatible image if available. The driver, installed plugin source, SGLang commit and CUDA device are checked on the compute node.

```sh
mkdir -p "$state"
serve_job=$(sbatch --parsable tools/engaging/build.sbatch serve "$state")
asset_job=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency="afterok:$serve_job" tools/engaging/assets.sbatch "$state")
```

An existing q276 export should contain its shards, quantization configuration and `sglang_engine_prepare.json`. The run records the shard hashes and preparation metadata. It labels a checkpoint verified q276 only when the consumed IDs match. An older export that records only a count remains identifiable by its digest.

When a rebuild is needed, wait for the pinned assets and serve image. The rollout job checks short BF16 outputs against a separate teacher-forced BF16 pass before collecting all 276 sequences. The pack job exercises the GPTQ and packed-weight export on a two-layer Qwen3 fixture before quantizing the 8B model. The full rebuild explicitly uses 276 samples.

```sh
quant_job=$(sbatch --parsable tools/engaging/build.sbatch quant "$state")
roll_job=$(sbatch --parsable --kill-on-invalid-dep=yes --dependency="afterok:$asset_job" --gres=gpu:l40s:1 tools/engaging/replica.sbatch rollouts "$state")
sbatch --kill-on-invalid-dep=yes --dependency="afterok:$roll_job:$quant_job" --gres=gpu:h200:1 tools/engaging/replica.sbatch pack "$state"
```

The standalone `quant-smoke` stage exercises the same two-layer export immediately after the quantization image becomes available. Both L40S and H200 ran it successfully. An independent L40S Transformers reference uses the six smoke prompts and compares cached greedy decoding against a full forward pass at every emitted position. Set `TINYML_REFERENCE_PYTHON` to the interpreter for that reference. If Slurm has already purged a completed job from its dependency cache, check its accounting state and output files before submitting the next stage directly.

The rebuilt replica lands under `$state/q276-rebuild/qwen3_8b-replica-nvfp4-a16-q276-rebuilt`. Keep it distinct from any recovered original.

## Validate and measure

Set `replica` to the absolute checkpoint directory. Start with one L40S smoke. Inspect the controls, GPU identity, per-method rows and trace before reserving a comparison job.

```sh
sbatch tools/engaging/bench.sbatch "$state" "$replica" smoke
```

Each comparison allocates one card, repeats the smoke in that allocation and proceeds only on success. The smoke covers BF16 AR, exact and relaxed DFlash, unverified replica+DFlash, and exact and relaxed hierarchy. Both hierarchy policies run again with the timing configuration's fast path. The independently launched BF16 scorer checks each output token against its own causal history. A 0.25-nat cross-graph tolerance is a diagnostic threshold inherited from 32B. A failure calls for examining the scores and a BF16 control. A pass does not certify bitwise equivalence.

```sh
sbatch tools/engaging/bench.sbatch "$state" "$replica" evaluation 0
sbatch tools/engaging/bench.sbatch "$state" "$replica" evaluation 3
sbatch tools/engaging/bench.sbatch "$state" "$replica" confirmation 0
```

Use separate launches for order checks. Substitute the GRES and partition reported by the live scheduler for A40, H100 or an actual RTX A6000. Record model names precisely. The evaluation panel reproduces the original prompt IDs. The frozen confirmation panel has 128 fresh GSM8K and 128 MBPP problems. MBPP results belong in their own column. The confirmation lock fixes the width, relaxation, metric and quality budget before observing model outputs.

Results live under `$state/runs/$SLURM_JOB_ID`. Each method writes its own log, metadata and per-prompt records. The paired report gives the ratio of summed generation times, token throughput, output lengths, cap hits, prompt counts and paired bootstrap intervals. Generation time starts after tokenization and engine startup. Server TTFT is reported when available. The fallback is labeled in each record. Report per-launch variability separately from the prompt bootstrap.

## Mechanism experiments

Pass `timing` as the panel for synchronized phase timing on the calibration set. The hierarchy prints prefill, replica-round and BF16-check timings in its method logs. Pass `pilot` for the fixed-width and early-verification comparison. Each policy clears a traced and a fast-path smoke before the timed calibration stage. `branches` measures ordinary one- versus two-lane SGLang batches at observed second-choice corrections. It warms only the common prefix, clears caches between comparisons and records cache usage. Replica continuation costs and BF16 prefix-check costs are recorded separately. A custom tree implementation would also incur cache bookkeeping. Neither diagnostic should enter the main speed table.

The smoke trace counts nonterminal full matches with a spare BF16 row. In the current worker the final candidate still needs replica/drafter KV state before the next token can be published. Charge that state update when interpreting a putative bonus-token gain.

## Grade completions

The grader runs on a CPU node. Give it a Python 3.12 interpreter with NumPy and a local Python 3.12 container image. Prepare the image in a CPU allocation with `apptainer pull "$state/images/grade-python.sif" docker://python:3.12-slim`. Preserve the image digest with the grade outputs. The grader requires a separate network namespace and hidden host scratch. It checks isolation and positive/negative controls before running generated code.

```sh
export TINYML_GRADER_PYTHON=/absolute/path/to/python
sbatch tools/engaging/grade.sbatch "$state" "$completed_run" confirmation
```

The grader retains the strict continuation format of the original HumanEval implementation. Each method gets its own scored per-prompt file. The paired report includes wins, losses and a conservative 95% lower bound for the accuracy difference. With 128 tasks and zero discordances this lower bound is −2.84 percentage points, so that outcome leaves a one-point loss budget unresolved.


## Hardware and rejection diagnostics

The `gemm.sbatch` job takes the scratch directory and an explicit GPU request, such as `--gres=gpu:l40s:1`. It checks Marlin's output against an independently unpacked FP4 matrix, then times Qwen3-8B MLP projections with 1, 16, 48 and 64 input rows. Eight rotating weight allocations exercise device memory. Interpret the result per layer alongside whole-request measurements.

Use the `trace` argument to `bench.sbatch` for an exact 32-prompt calibration trace after the allocation smoke. It reports prospective low-margin flag rates, correction coverage, and rejection transitions with a within-prompt permutation control for drafted width. The `branches` probe measures the incremental cost of a second lane at observed runner-up corrections.

The independent BF16 replay job scores every completion against its own token history and groups counts by method and dataset. It first checks a BF16 reference run and an intentionally incorrect token. The vocabulary-projection screen uses fixed BF16 hidden states from 32 seeded calibration prompts. It compares top-1 decisions and KL divergence after row-wise INT8 or block-16 NVFP4 rounding. Both projections use BF16 arithmetic after dequantization for this screen.

```sh
export TINYML_REFERENCE_PYTHON=/absolute/path/to/transformers/python
sbatch tools/engaging/fidelity.sbatch "$state" "$completed_run" evaluation
sbatch tools/engaging/head_precision.sbatch "$state"
```

## Output projection and calibration follow-ups

Run `head_kernel.sbatch` with the scratch and replica directories to test the actual 151,936 × 4,096 vocabulary projection on a chosen GPU. It checks INT8 packing against a dense dequantization at four widths before timing. `head_variant.sbatch` writes a separate single-shard replica with a row-wise INT8 output head and verifies every unchanged tensor. The held-out comparison continues to use the original checkpoint.

```sh
sbatch --gres=gpu:l40s:1 tools/engaging/head_kernel.sbatch "$state" "$replica"
sbatch tools/engaging/head_variant.sbatch "$state" "$replica" "$state/variants/q276-lmhead-w8"
sbatch tools/engaging/development.sbatch "$state" head "$replica" "$state/variants/q276-lmhead-w8"
sbatch tools/engaging/development.sbatch "$state" length "$replica"
```

The head development job tests the native loader, repeats the complete gate for both checkpoints on the same GPU, and times three affected methods on 32 calibration prompts. The output-cap study compares stock DFlash and exact hierarchy at 8, 32, 128 and 512 output tokens. Each condition starts a fresh engine and uses the same separate warm-up.

The calibration mixture study reuses the validated q276 rollouts. It compares 255 extra GSM8K examples, 255 extra MBPP examples, both blocks, and all 767 additions that fit the fixed context. Reconstruct the plan from the pinned tokenizer with `python -m tools.engaging.calibration_mix plan --out "$state/calibration-mix-lock.json"`. The rollout stage verifies this lock and the base corpus. Submit `calibration_mix.sbatch "$state" rollout` on an L40S, then `calibration_mix.sbatch "$state" pack` on an H200. The packing job produces four separate checkpoints. Run `mix_pilot.sbatch "$state"` after packing. Its output contains same-GPU paired development timings, input corpus sizes, full exact traces and the candidate selected by the prespecified completion-time rule.

For a larger branch probe, pass `branches 0 "$completed_trace/calibration-trace"` after the usual scratch and replica arguments to `bench.sbatch`. It samples up to eight distinct calibration prompts per dataset, with one observed runner-up correction per prompt. A standalone cross-GPU comparison of two completed original panels is available through `python -m tools.engaging.hardware_interaction FIRST_RUN SECOND_RUN OUTPUT.json`.

## Paired follow-up experiments

The native sequential baseline uses SGLang STANDALONE with the q276 autoregressive drafter and BF16 KV. Run `native_qs.sbatch "$state" "$replica"`. Each draft length 2, 4, 8 and 16 gets a smoke replay. The lowest length within 1% of the minimum time on 32 development prompts advances to a four-method comparison on the original 256 prompts. Its output records the chosen length, per-prompt timings and comparisons with DFlash and hierarchical decoding.

The matched checkpoint experiment runs both replicas on the same GPU under `confirm_variant.sbatch "$state" "$parent_replica" "$candidate" confirmation`. Use `evaluation` as the fourth argument for the original panel. The three direct BF16-target controls share identical records across checkpoint conditions. Each checkpoint supplies its own allocation-bound smoke, and the two checks must record the same GPU UUID. The result directory contains the order, both per-prompt panels and their paired checkpoint comparison.

Two mechanism studies accept a separate checkout, which lets an ongoing replication retain its original worker code and source hashes. The checkout must contain the matching SGLang plugin and research scripts. The draft-only W8 study uses `direct_projection.sbatch "$state" "$parent_replica" "$w8_replica" "$checkout"`. It gives direct DFlash a private compressed draft projection while retaining its original BF16 target output weights and verification. Both CUDA-graph and eager draft sampling use the new matrix. Positive development timing and per-policy BF16 replay release a fresh comparison with the W8 hierarchy. The relaxation study uses `relaxation_curve.sbatch "$state" "$parent_replica" "$checkout"` to measure both direct and hierarchical decoding at 0, 0.25, 0.5 and 1 nat. It fixes hierarchical width at 64 and adds a width-48 exact control. Each condition receives its own six-prompt numerical gate. Use `grade_study.sbatch "$state" STUDY JOB "$checkout"` after the experiment; STUDY is `native-qs`, `draft-w8` or `delta-curve`. The grader checks the measurements against the source records and runs the official code tests in the same isolated CPU container as the main panel.

The SGLang response field `spec_verify_ct` counts scheduler steps. In hierarchical mode, each scheduler step can run several inner DFlash rounds. Use `python -m tools.engaging.trace_metrics --records RECORDS --trace TRACE --width K --out RESULT` for actual round counts, proposed positions, BF16 acceptance and commits per check. Ordinary request records produced by the corrected counter adapter report `hierarchy_outer_checks` for this worker.

The backlog study, `backlog.sbatch "$state" "$parent_replica" "$w8_replica" "$checkout"`, times an already-waiting list of 32 math and code requests in two method orders. Stock DFlash serves static batches of 1, 2, 4 or 8. Both hierarchy variants serve each request serially. Each tested batch size must pass a causal BF16 replay on eight prompts with different token budgets. Report the total time to finish the list, the number of tokens, and requests per second. This design measures batch makespan and excludes model startup.

The fresh exact-policy trial uses `policy_factorial.sbatch "$state" "$parent_replica" "$w8_replica" "$checkout"`. It compares fixed versus cumulative-risk verification at width 48 under both output-head precisions, with direct DFlash on the same device. Each checkpoint must pass the general smoke and separate traced and fast cumulative-risk smokes. `grade_study.sbatch` also accepts the study name `policy-factorial`. The additional A100 control uses `hardware_panel.sbatch "$state" "$parent_replica"`; the projection numerical check, timing kernels, six-method smoke and end-to-end panel share the same actual GPU.

For a decision-level audit of a complete fresh run, submit `full_trace.sbatch "$state" "$replica" "$checkout" "$fresh_run/confirmation-3"`. It records both hierarchy rules with one outer-check event per scheduled verification and compares their tokens with the corresponding uninstrumented run. The output quantifies the actual accepted fraction, candidates per inner round, verifier calls, prospective branch triggers, and how frequently a discarded tail matches the observed continuation after the correction. These instrumented diagnostics have their own timings.

For flagged full-panel BF16 replay positions, submit `adjudicate.sbatch "$state" "$timing_dir" evaluation "$prior_fidelity_attempt"` on the same GPU model. The host Transformers interpreter and the pinned SGLang image score the recorded histories independently. Keep the original full-sequence, prefix-only and cached-shape results. A subsequent `flag_trace.sbatch "$state" "$adjudication_job" "$timing_dir" evaluation` reruns the original hierarchy and attributes an event only if the complete preceding history matches.

The controlled input-length study uses `context_sweep.sbatch "$state" "$replica"`. It compares cold requests with requests after an untimed sibling sharing 75% of their input token IDs, at native prompt length, 1,024 and 4,096 tokens. It reports server first-token time, wall completion time, actual radix hits and output lengths from two counterbalanced launches. The contextual guard passes before either timing launch.

The FP4 output-head screening job is `fp4_head.sbatch "$state" "$replica"`. It compares the real vocabulary projection in BF16, rowwise W8A16 and group-16 NVFP4A16, with independent checks on the reconstruction and native results.

### Follow-up controls

The q276 output-projection comparison uses a common 32-prompt development set, then evaluates promoted variants on disjoint prompts. `fp4_head.sbatch` measures the real FP4 matrix in isolation. `fp4_variant.sbatch` checks the kernel result, exports a sibling from the original dense-head replica, and tests it against the W8 sibling. `drafter_body_pack.sbatch` independently validates both a small fixture and the actual five-layer learned drafter before `drafter_body.sbatch` runs its precision sweep. `scheduler_control.sbatch` varies overlap scheduling and reserved server context for direct DFlash while preserving the 1,024-token request budget. These controls use the same W8 vocabulary optimization for direct and hierarchy on the W8 panel.

`quality_extension.sbatch` locks additional GSM8K and canonical-positive MBPP tasks before evaluating and grading the optimized methods. It records the IDs and hashes of all exclusions and the source manifests. `plus_quality.sbatch` checks compatible expanded tests in the isolated Python image and records canonical failures. `model_scale.sbatch` prepares a separate 4B target, matched DFlash drafter and q276 replica. `model_replay.sbatch` uses that target's own revision and control outputs.

`adjudicate.sbatch` rescans flagged token histories under multiple independent BF16 execution shapes. `flag_trace.sbatch` locates the native accepted token or correction. `causal_probe.sbatch` changes future input IDs in the live verification graph before restoring the original inputs and KV. `window_replay.sbatch` tests the same graph width and candidate window against a newly prefilled prefix and independently replays the exact segment lengths in Transformers. These diagnostic launches record their own source hashes. Use uninstrumented panels for performance.
