# A6000 replication and middle-model precision

The starting revision is `575f88aa7ab124ec11ad7af42f19e35721824d3b` on the team's merged main branch. These experiments address items 6 and 8 in the group assignment.

## A6000 replication

Use a single physical RTX A6000 on Engaging. For each model with a calibrated replica available in the merged study (Qwen3-8B and Qwen3-4B), run the native six-method correctness smoke and then the existing fixed-width threshold experiment. The frozen evaluation set is 128 GSM8K and 128 HumanEval prompts. At batch one, compare direct DFlash and hierarchy at BF16 logit gaps of 0, 0.25, 0.5 and 1. The DFlash block is 16. Fix the hierarchy buffer at 64 for the threshold curve and include the tuned exact buffer of 48. Use matched stopping rules, prompts, weights, activation types, and output budgets. Preserve each model's actual ID and revision.

The chat panel uses the first turn of the merged repo's 40-question MT-Bench subset from Spec-Bench. Rebuild it with `tools/build_regime.py QUESTION_FILE OUTPUT_DIRECTORY 40` from Spec-Bench revision `fd2c1cd7d2201ef71db4c5f4e455008f017967bf`. The input JSONL SHA-256 is `4b6d33e79484f9841c487ee87d1cf6aa8c6066f61d5d482ff09e5a007fafdf04`. Filter to the chat rows, set the split to evaluation, and save as `data/manifests/team-chat40.jsonl` (SHA-256 `0604c86040ca56c5c5dbf6886f837f858198ea6ed5483757d8b0086d1c036c89`). Match the repo's 4,096-token context and 2,048-token maximum response. Report single-turn MT-Bench as such. A matched L40S comparison must use the same model, prompt IDs, cap, method, and verification settings. The published hardware name is L40S. An NVIDIA L40 is a different device.

Report total completion-time speedup relative to the matching direct policy, speed relative to plain BF16 where measured, tokens per second, output length, and per-domain paired intervals. Report mean accepted replica tokens per outer BF16 check, accepted/proposed fraction, and committed tokens per check separately. Reconstruct the first two from the native worker trace, validate its emitted tokens, and report how many traced outputs match the uninstrumented timing run. Keep trace timings separate. Grade actual timed math and code completions. Compare relaxed quality against plain BF16, against direct DFlash at the same threshold where available, and against exact hierarchy at the same 64-token cap. The last comparison holds the hierarchy implementation and width fixed. MT-Bench latency by itself does not measure answer quality.

## Middle-replica precision

Hold the Qwen3-8B final verifier at BF16, the DFlash drafter and vocabulary head at BF16, activations and KV cache at BF16, and the prompt order and decode settings fixed. Use the same 128 GSM8K questions on L40S. The primary comparison varies the weights of the middle model between INT8 and INT4, both symmetric group-128 GPTQ using the same 276 BF16 calibration sequences. Include the production NVFP4-weight/A16 replica as a distinct format at the same bit width. An auxiliary allocation compares a dense BF16 middle model with the NVFP4 anchor and the same direct baseline. Separate allocations are identified when comparing these controls.

Within exact mode use K=48, and within relaxed mode use K=64 and delta=1. Each precision has an actual packed-checkpoint guard and independent BF16 token replay before measurement. Record the device, checkpoint hash, physical packing, correction/stop behavior, memory, timing and per-task grades. Compare precision levels under the same policy. Distinguish the two four-bit formats in every figure. The 1- and 2-bit reference paths have no validated whole-replica serving kernel in this stack.

## Interpretation

The two primary serving policies change both the outer gap and the buffer cap. The follow-up `middle-factorial` suite crosses gaps 0 and 1 with caps 48 and 64 and the two integer formats on the same L40S allocation. Its primary comparisons are INT4 versus INT8 at each fixed gap and cap. To test whether relaxing verification changes the relative advantage of INT4, divide its gap-1 speedup over INT8 by its gap-0 speedup at the same cap and resample the four timings jointly by question. The run repeats both original policy cells, alternates which precision goes first, and uses the same GSM8K manifest, native replay checks, and task scorer.

Previously reported A6000 measurements are reference points; reused prompts are labeled. A timing gain alone does not establish a task-accuracy bound. Report numerator/denominator and uncertainty for correctness. The two non-Qwen model IDs, their calibrated middle checkpoints, and a shared multi-model benchmark manifest were absent from the pinned main revision. Align further model rows with the team’s four-model study as those inputs become available.

For the RTX A6000 buffer figure, use Qwen3-8B on the 128 GSM8K tasks with delta fixed at 1 and proposed-buffer caps of 16, 32, 48, 64, and 96. Use the same single-stream direct relaxed baseline throughout. Also compare each width directly with K=64 on matched questions. That comparison measures the effect of changing the buffer from the registered relaxed setting. For instruction-following quality, run all 541 google/IFEval prompts from revision `966cd89545d6b6acfd7638bc708b98261ca58e84` with the lm-evaluation-harness cap of 1,280 generated tokens. Score strict and loose task and instruction accuracy using the official harness implementation at `d6de81643928d653435c431bae19945d41d32520`. The preregistered primary is strict prompt-level accuracy against plain BF16, paired by IFEval key. This provides a deterministic quality benchmark alongside MT-Bench timing.

For the batch-size comparison, use the merged exact three-round batched worker with W8 draft vocabulary projection on both engines. Measure the same fixed backlog of 64 math/code requests at occupancies 1, 2, 4 and 8, in forward and reverse engine launch order. Require actual occupancy, continued decoding after rejection, complete request-level trace replay and independent token scoring in the smoke. Report wall-clock time to drain the backlog and compare the engines at the same occupancy. The published batched implementation explicitly supports only exact verification. Use the original single-stream results for lossy decoding or wait for a verified multi-request lossy implementation before making that claim.

The merged Modal chat table uses two servers, an adaptive buffer, and 39 matched chat questions. The new Engaging chat comparison runs the same 40 first-turn inputs on both GPU types using the same single-server implementation. The two-server result has a different denominator.

GSM8K uses the repository's zero-shot chat prompt with the final `#### number` answer format. The official lm-eval GSM8K strict and flexible extraction filters score the saved completions. The stock five-shot lm-eval prompting protocol produces a separate benchmark number. For HumanEval, report original test passes and the joint original-plus-expanded score with its effective coverage. Preserve changed output lengths and cap hits in every speed comparison.

## Reproducing the runs

The commands below use the shared scratch layout from the Engaging handoff. Set `STATE` to the study's scratch directory and `SRC` to an isolated checkout with its input manifests. The container images, pinned target and DFlash snapshots, and the rebuilt q276 exports are prerequisites. Native worker logs and per-request outputs stay in the job directory. The analysis exports aggregate measurements and source digests.

```bash
python experiments/engaging/a6000-replica-study/rebuild_inputs.py
cd "$SRC"
# One export for each level, using the same calibration token file.
sbatch -p mit_normal_gpu --gres=gpu:l40s:1 tools/engaging/middle_pack.sbatch "$STATE" "$SRC" int4
sbatch -p mit_normal_gpu --gres=gpu:l40s:1 tools/engaging/middle_pack.sbatch "$STATE" "$SRC" int8
# After both export jobs pass, run the ranked precision comparison and the dense anchor.
sbatch -p mit_normal_gpu --gres=gpu:l40s:1 tools/engaging/team_panel.sbatch "$STATE" "$SRC" middle qwen3_8b
sbatch -p mit_normal_gpu --gres=gpu:l40s:1 tools/engaging/team_panel.sbatch "$STATE" "$SRC" dense qwen3_8b
# A6000 math/code threshold panel. Set both the checkpoint and model variable for 4B.
export APPTAINERENV_TINYML_BENCH_MODEL=qwen3_8b
sbatch -p mit_preemptable --gres=gpu:rtx_a6000:1 tools/engaging/relaxation_curve.sbatch "$STATE" "$STATE/q276-rebuild/qwen3_8b-replica-nvfp4-a16-q276-rebuilt" "$SRC"
# The chat, buffers and ifeval suite names use the same argument order as middle.
sbatch -p mit_preemptable --gres=gpu:rtx_a6000:1 tools/engaging/team_panel.sbatch "$STATE" "$SRC" chat qwen3_8b
```

For acceptance reconstruction on a separate allocation, export `APPTAINERENV_TINYML_TEAM_FRONTIER_JOB` with the completed frontier job ID and select `acceptance`. Run both the packed `middle` and dense `dense` suites for the A6000 precision transfer. In both cases export `APPTAINERENV_TINYML_TEAM_MIDDLE_GPU="NVIDIA RTX A6000"` and request the corresponding Slurm GPU. Every panel runs its own smoke before timing.

Use `analyze_run.py ALLOCATION summary.json` to recompute a completed unbatched run. If the IFEval allocation ends early, `--completed-ifeval-only` computes timings for conditions with 541 successful native records and lists every omitted condition. Quality scoring can use completed prompts from a separately smoke-tested continuation with explicit source attribution. Add `--trace-run TRACE_ALLOCATION` for a frontier with a separate trace. Use `analyze_batches.py ALLOCATION batch.json` for the batch grid and `figures.py OUTPUT_DIR SUMMARY_JSON ...` to render the comparisons. Source the grading environment pinned in this protocol and call `python -m tools.engaging.team_quality` for scoring saved GSM8K and IFEval generations.

The production NVFP4 checkpoint uses 16-weight groups. INT4 and INT8 use 128-weight groups. All three exclude `lm_head` from quantization. The integer pair isolates the weight bit width at the same group size. The NVFP4-to-INT4 comparison includes the change of format and group size. Completion timings start after model loading and warm-up. Device-memory readings sample the total live allocation after requests, including preallocated serving pools.

For the hardware comparison, `compare_hardware.py A6000_SUMMARY L40S_SUMMARY A6000_RUN L40S_RUN OUTPUT` computes the ratio of the within-card speedups. Resample each prompt jointly across all four timings, preserving dataset sizes. A ratio of 1 means that hierarchy delivered the same relative speedup over direct DFlash on both cards. The intervals describe uncertainty across prompts on these allocations. The output lists changes in engine source files and flags differences between experiment scripts. For the middle-precision comparison, also match integer checkpoint hashes and packing layouts. Estimate INT4 versus INT8 on each card and compare those two ratios using the same question draws.

To reproduce the fixed-buffer analysis, run `python replay_acceptance.py --device mps --out replay.json MIDDLE_RUN DENSE_RUN` from this directory on an Apple GPU, or use `--device cpu`. Each run directory must contain its design, native trace and validated acceptance receipts. The analysis checks the actual accepted and committed length at the native threshold before rescoring the fixed buffers.

Run `python precision_rejections.py MIDDLE_RUN rejection-counts.json` to classify the first rejected token of each exact buffer. The alternative replay accepts tied maximum logits while retaining the native stop-token rule. It measures acceptance on the same histories and excludes warm-up requests by request ID.

Run `python audit_calibration.py MANIFEST_DIR audit.json --source SMOKE_JSON TOKEN_CORPUS_JSONL` to compare the original calibration IDs and normalized prompt text with the evaluation sets. Repeat the `--source` argument for another model. The audit matches the actual corpus digest to the checkpoint receipt and counts prompt and completion tokens by domain.

For the isolated 4B L40S diagnostic, choose the `quarter-gap qwen3_4b` suite in `team_panel.sbatch`. To retain independently qualified cells after a finite replay-gap failure in a stock threshold panel, export `APPTAINERENV_TINYML_TEAM_KEEP_PASSING=1`. A failed required baseline aborts the run. Each rejected setting is recorded, and only passing comparisons supply speed ratios.

### Continuing the IFEval allocation

Allocation `30923204` reached its six-hour limit after five complete conditions and 221 complete responses at gap 0.5. Allocation `30953373` uses the original source checkout, repeats the six-method smoke and the independent guards for the two remaining policies, and runs the native worker on each missing suffix. Its plan records the original prefix digest and the ordered missing prompt IDs. Use the five complete conditions from the original allocation for same-allocation timing. [Archived recovery launcher and sources](ifeval-recovery/)

To reconstruct the original source on another machine, start a disposable checkout at `575f88aa7ab124ec11ad7af42f19e35721824d3b`. The following commands assume that `SRC` names that checkout and `REC` names a copy of the archived recovery directory under `STATE`, which the launcher mounts in the container. Both commits are reachable from the repository. Install the locked manifests and point the launcher at the study images and q276 weights as described above.

```bash
git -C "$SRC" restore --source=dbf6d989297c2d85760c87d7881c41cb72190032 -- \
    config.py tools/engaging_replica.py tools/engaging/middle_precision.py tools/engaging/team_panel.sbatch
cp "$REC/pinned_team_panel.py" "$SRC/tools/engaging/team_panel.py"
sbatch -p mit_preemptable --gres=gpu:rtx_a6000:1 --time=2:20:00 \
    "$REC/recover.sbatch" "$STATE" "$SRC" "$ORIGINAL_RUN" "$REC"
```

All 42 engine-source hashes from the original allocation can be reconstructed from these commits. The archived native panel has SHA-256 `f077097f5630af12fb8c7f4966c4590db6fc3526dca256fb8abf3512b869c7af`. Its middle-precision helper in the original checkout and the published copy have identical Python syntax trees. To assemble the native responses after the continuation, run `python "$REC/ifeval_join.py" ORIGINAL_RUN SUPPLEMENT_RUN PRIVATE_OUTPUT` with the original checkout and its plugin on the Python module path. The join checks the per-record prompt manifest, generation limits, policy, verifier, draft head and middle weights. Its provenance file gives the native record counts and file hashes separately for each allocation.

Run `python ifeval_timings.py ORIGINAL_RUN SUPPLEMENT_RUN PRIVATE_OUTPUT/provenance.json TIMING_JSON` to recover native timing for each part. It also pairs gap 0.5 with gap 0.25 on the common original prompts and gap 1 with gap 0.5 on the common continuation prompts. Both comparisons hold K=64 and allocation fixed. They cover different subsets of IFEval.

### The later MLSys paper suite

On Engaging, stage `offline_hub.py` and `batch_with_stock.py` beside the paper source archive. SGLang reads the stock drafter configuration once without supplying a revision when it selects a speculative decoding algorithm. Each allocation uses a private Hugging Face cache whose default refs resolve to the exact target and drafter revisions in the study. The cache links to the existing weight snapshots. CPU job `31009034` verified that both default lookups opened the pinned files and that the installed SGLang resolver selected DFlash for the stock, tuned and hierarchical configurations and STANDALONE for QuantSpec. [Cache setup](paper-suite/offline_hub.py)

Team main changed to `33f1b5582c176e47d38a50320111cd06d63aa4b5` during the Engaging study. Its 12-arm serial comparison uses an INT4 learned drafter for hierarchy, an INT8 learned drafter for tuned direct DFlash, W8 draft-side vocabulary projections and shared prefill. The primary precision ablation above keeps the learned drafter and head in BF16. The paper suite separately tests fixed-round lossy batches at occupancies 1, 2, 4 and 8. [Merged specification and L40S tables](https://github.com/harini-tt/tinyml/blob/33f1b5582c176e47d38a50320111cd06d63aa4b5/HANDOFF.md)

The Standard manifest rebuilt to `e68e4977b32fbbe382eb0dca34c999e6138664a22a7f5b94fcb3b90b6d3b27ed` (464 prompts). It includes all 256 earlier math/code prompt IDs and all 40 earlier chat IDs, alongside 128 MBPP questions and 40 more chat prompts. Generation settings and calibration/packing choices still differ between the two studies. The 128-prompt in-calibration control rebuilt to `62e926ac7bdda8d4989533578802dfc8b19d6e99b8fcf8e760c693a478703a28`. Keep this control separate from held-out estimates. The team's OOD builder selects 32 chat prompts that also appear in Standard. Treat the two tables as overlapping panels when combining estimates.

The Engaging wrapper below runs the pinned paper code from a Git archive, links the study's existing q276 and learned-drafter checkpoints, verifies the manifest digest and records the physical GPU. Native table and batch commands run their own per-arm smoke before measurement. The paper launcher's smoke and timing results must be checked on A6000 before reporting that hardware transfer. [Slurm launcher](paper-suite/a6000.sbatch)

Create the tar file on a checkout containing the paper merge. On Engaging, `STATE` is the original scratch study root, `ARCHIVE` is the tar file, and `MANIFESTS` holds the locked paper inputs. Supply a partition and time budget appropriate to the allocation. These commands show each stage individually.

```bash
git archive --format=tar -o paper-33f1b55.tar 33f1b5582c176e47d38a50320111cd06d63aa4b5
sbatch -p mit_preemptable --time=00:40:00 a6000.sbatch "$STATE" "$ARCHIVE" "$MANIFESTS/standard_v1.jsonl" smoke_gate
# After the smoke gate passes, run the paper commands on that same manifest.
sbatch -p mit_preemptable --time=06:00:00 a6000.sbatch "$STATE" "$ARCHIVE" "$MANIFESTS/standard_v1.jsonl" table1
sbatch -p mit_preemptable --time=06:00:00 a6000.sbatch "$STATE" "$ARCHIVE" "$MANIFESTS/standard_v1.jsonl" batch --batches 1,2,4,8 --deltas 0,0.5,1
```

For a fixed stock DFlash baseline at every batch size, place `batch_with_stock.py` beside the archive when using the Engaging wrapper. It adds four controls to the team's 35 original batch configurations. Each added arm uses the released BF16 DFlash drafter and the same BF16 Qwen3-8B target, prompt batches, occupancy and token capacity as the corresponding tuned direct arm. The native runner performs the B=8 stock guard before timing. The original matched-threshold comparisons remain available. [Batch setup](paper-suite/batch_with_stock.py)

The 320-prompt OOD manifest was reproduced from `harini/exp` at `3361c19` with `uv run --locked python tools/build_untouched.py` and the team's Modal CPU grader. The resulting SHA-256 is `99fc0dd0f8a72045670663d73b72fe0b7c0d262ad4c4033432a258eeef309b06`, matching the paper's published 16-character prefix. The Modal worker passed 236 of the 243 eligible BigCodeBench reference solutions. All 128 selected code tasks passed. Two earlier builds using a local Python 3.12 container produced different fingerprints. The Engaging launcher checks the full recovered digest. [Manifest lock, source pins and exclusions](measurements/ood-manifest-lock.json)

The serial comparison uses stock DFlash on the BF16 Qwen3-8B target and all 320 prompts. The batch sweep uses 192 prompts (64 SVAMP, 64 BigCodeBench, 32 chat and 32 translation), with a separate stock DFlash control at each of B=1, 2, 4 and 8. For serial BigCodeBench quality, run the helper below with the pinned paper checkout and its locked environment. It checks a known pass and failure before grading the exact timed completions and recording their checksums. SVAMP has numeric answer grades. Chat and translation contribute throughput and acceptance measurements. [Modal grading helper](paper-suite/grade_ood.py)

```bash
PYTHONPATH="$PAPER:$PAPER/sglang_plugin" uv run --project "$PAPER" --locked python \
  "$STUDY/paper-suite/grade_ood.py" --paper-source "$PAPER" --table1 "$ATTEMPT/table1"
```

### FP8 middle requested in the paper roadmap

The `middle-fp8` suite runs the same 128 GSM8K questions on L40S with all four middle formats in one allocation. Exact uses K=48 and gap 1 uses K=64. The new E4M3FN weights have one scale per output channel. The INT4/INT8 pair uses 128-weight groups and NVFP4 uses 16-weight groups. Each format preserves BF16 activations, KV, learned DFlash and final verifier. The FP8 exporter uses the same locked 276 calibration trajectories as the integer exports. A CPU fixture verified the GPTQ export, physical FP8 matrices and unchanged output head. The serving stack dispatches weight-only E4M3 to its FP8 Marlin implementation. [Pinned SGLang kernel](https://github.com/sgl-project/sglang/blob/a3f0bff5babfe18d3862e134449cd8fd11fcb84a/python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w8a16_fp8.py)

Run `tools/engaging/middle_pack.sbatch STATE SOURCE fp8` on one L40S to exercise the GPU quantizer fixture before the full export. Then run `tools/engaging/team_panel.sbatch STATE SOURCE middle-fp8 qwen3_8b` on one L40S. Both scripts use the Engaging environment and the same frozen manifests as the other precision runs. Append `--smoke-only` to the panel command to stop after the native six-method smoke and all per-configuration replay guards. The full panel repeats the guards, times each arm without GPU synchronization between phases, then runs instrumented replays. The replays record synchronized wall time for each inner replica round and outer BF16 check. The reduction excludes warm-up requests and records how many trace outputs reproduce their timed tokens. It reports mean, median and p95 phase times, per-position BF16 argmax agreement and accepted prefix length. Only the uninstrumented runs contribute to throughput.
