# Sampling replication and fidelity controls

These are the additional experiments after the original ACL run. Start from the source overlay at the commit in the archive README, or use the corresponding checkout. Run all modules from the repository root. See [README.md](README.md) for the original GPU environment, calibration inputs, target shard checks, base benchmarks and grading sandbox.

## Reproduce statistics on a CPU

The numerical evidence ZIP is independent of the model checkpoints. After extraction, run `python3 evidence_check.py analysis` in its root with Python 3.11 or later and assertions enabled. For a repeat of the inference statistics with NumPy installed, use the following commands from the source checkout.

```sh
export PYTHONPATH="$PWD:$PWD/sglang_plugin"
export OPENBLAS_NUM_THREADS=1
# E is the absolute path to the extracted evidence directory.
python -m experiments.acl2027.followup --csv "$E/analysis/primary/per_prompt.csv" --out replay-primary
python -m experiments.acl2027.gain_bound --csv "$E/analysis/gain/blocks.csv" --out replay-gain
python -m experiments.acl2027.gain_bound --csv "$E/analysis/transfer-gain/blocks.csv" --out replay-gain-transfer
python -m experiments.acl2027.followup --csv "$E/analysis/transfer/per_prompt.csv" --out replay-transfer
cp "$E/analysis/primary/per_prompt.csv" replay-primary/
python -m experiments.acl2027.task_costs replay-primary
```

The first command resamples 10,000 sets of prompt IDs separately by benchmark and keeps the outputs of all seeds and methods together. Timing uses a ratio of elapsed-time sums including prefill. Forward KL sums conditional divergences along each BF16 sample through the first stop or the fixed cap and averages over samples. A mean KL per token divides by the total number of reference tokens. In particular, a ratio of throughputs and a ratio of completion times can differ. Keep the seed-specific files when quoting variability across runs. Never combine a subset and its parent as fresh samples.

## Rebuild inputs and validate the device

Use the Standard manifest at its locked hash. Use the builders in README.md for Qwen3-8B and the following for Llama-3.1-8B-Instruct and the additional prompt panel. The Llama builder checks token IDs against the prior frozen model run. The extension builder de-duplicates normalized text, verifies the exclusion manifests, and samples only the instruction field from the fixed AlpacaEval revision indicated in transfer_panel.py. It does not run a judge. The held-out grade key stays on the scoring host. The panel uses a separate three-prompt pilot.

```sh
python -m experiments.acl2027.llama_panels STANDARD_JSONL LLAMA_TOKENIZER OLD_LLAMA_RECORDS INPUTS/llama
python -m experiments.acl2027.transfer_panel --source MANIFEST_DIRECTORY --alpaca ALPACAEVAL_JSON \
  --inputs INPUTS --qwen QWEN_TOKENIZER --llama LLAMA_TOKENIZER --out EXTENSION
```

Prepare a disposable, single-L40S directory for each model and frozen build. Copy only tokenized inputs, dependency locks, source, the code manifest digest in build.sha256, model snapshots and calibrated checkpoints. The inputs directory must be named acl-inputs and match the model. Use the separate EXTENSION/model directory for the transfer study. The server must be able to resolve its pinned snapshots offline. Keep the same physical GPU for all timing arms within each model and seed, and initialize a fresh engine per arm. Keep the manifest for each stage. Do not mix smoke tests across builds.

```sh
source experiments/acl2027/env.sh
mkdir -p runs
python -m experiments.acl2027.preflight
ACL_TEST_DEVICE=cuda python -m pytest -q experiments/acl2027
```

The launchers support `--dry` to check arm configuration on a prepared host. Smoke tests use 12 short synthetic prompts, including partial blocks and tiny budgets. Standard pilots use the first prompt per task, rerun with a fresh engine in the measurement. Inspect the generated lengths, token IDs, stop handling, sampled proposals, first corrections, post-exhaustion behavior, KL totals, engine flags and device before starting a measured stage. Failure of any check stops that stage. A completed arm has its own complete.json and a validated stage has validated.json. Quarantine any interrupted arm and its log before retrying. Check the hash of every copied records.jsonl and keep the full timing and preflight records.

## Standard measurement

Set M to qwen3_8b or llama31_8b. Run the gates once per device, then repeat the measured commands for each assigned seed in 17, 43 and 109. The experiment reused the earlier Qwen BF16 samples for replay and grades, with no reuse of their timings. Llama's main stage produces its own BF16 samples. Set REF to the corresponding records.jsonl generated on Standard at the same seed and model. The timesteps in a replay are teacher-forced. The launcher's temperature-zero flag for this scoring-only path does not change the full-vocabulary, temperature-one law being scored.

```sh
python -m experiments.acl2027.request_suite smoke --model "$M" --root runs/smoke
python -m experiments.acl2027.request_suite pilot --model "$M" --root runs/pilot
# Inspect both gates before proceeding.
python -m experiments.acl2027.request_suite main --model "$M" --seed "$S" --root "runs/t$S"
python -m experiments.acl2027.request_suite diagnostic --model "$M" --seed "$S" \
  --teacher "$REF" --root "runs/kl$S"
# Seed 43 only.
python -m experiments.acl2027.request_suite sensitivity --model "$M" --seed 43 --root runs/b43
```

The main controls use the native exact kernel for direct DFlash and for the standalone replica. A relaxed direct arm couples a point proposal from the block drafter to the admissible output law. The d4 ablation replaces the INT8 drafter by the hierarchical decoder's INT4 checkpoint, holding the W8 output head fixed. Both hierarchies and direct baselines include the overhead of the acceptance rule. The full-vocabulary budget controller adds a numerical reserve of two millionths of a nat to each changed row. It debits through the correction only. Subsequent proposals from a discarded suffix have no cost in the ledger.

## Additional controls

For each module use the same environment, repeat preflight for its source, and pass `--model "$M" --root runs/NAME`. Here NAME is the exact gate name for smoke or pilot, and a new directory per measured stage and seed. The table lists execution order. Stop to inspect the gates before the timed or diagnostic runs. Every non-transfer module accepts `--seed "$S"`. For a replay, pass the corresponding `--teacher` file, including the synthetic BF16 records for a smoke replay. Pilot references use the full Standard file because the launcher restricts IDs internally.

| Module in experiments.acl2027 | Gates | Measurements and additional arguments |
|---|---|---|
| challenge_suite | xsmoke and xpilot, both with --teacher | challenge at 43 and 109, pathkl at each seed with --teacher, paired at 17 once for Llama |
| marginal_suite | msmoke at 17, mpilot at 43 | marginal at 43, --teacher in all stages |
| duplex_suite | rsmoke at 17, rpilot at 43 | duplex at 43, --teacher and --timed runs/t43 in all stages |
| preset_suite | nsmoke and npilot at 17 | preset at 43, filtered sampling with the model-specific parameters in presets.py |
| inner_suite | ismoke and ipilot at 17 | pairedinner at 43 and 109, with point proposals, full proposals and one-coin routing |
| transfer_suite | hsmoke and hpilot | htime, hkl, then hmarginal and optional hcontrol, fixed seed 2027 and runs/STAGE names |

The challenge arm fd1 samples the drafter distribution at every block position and applies maximal coupling with the locally relaxed law. Its posterior over latent block ages changes after a correction. The marginal replay integrates over these ages and treats a block bonus as an exact BF16 draw. The marginal result is specific to fd1. The full-draft budget arm fdb also depends on a hidden remaining balance. The point-proposal forward KL cannot be substituted for either of these laws.

Inner full proposals change how cheaply the replica distribution can be sampled. They preserve that conditional law by exactly correcting the drafter at the replica, followed by an unchanged BF16 check. Route arms use a single seeded coin per prompt. The exp(-2) branch uses the exact law and the other branch uses the one-nat law. The decision is paired across methods and independent of the answers. The stepwise ledger, two-sided prefix guard and request routing impose different constraints. Compare their speed at a named guarantee.

## Independent grading and analysis

Run grading on a separate scoring host following grade.py and README.md. Provide the matching tokenizer. Execute candidate Python only in the unprivileged, isolated disposable grading environment with a timeout, resource limits and no network. The same graded programs under the same tests may use the digest-keyed cache. Use --heldout and the separate heldout.jsonl manifest for the transfer panel. Never include the chat or instruction prompts in task accuracy.

The input to followup.py is a JSON array. Each element has model (qwen or llama), integer seed, timed (runs/tSEED), diagnostic (runs/klSEED), grade (the corresponding grade directory), reference (BF16 records file) and, for Qwen, reference_grade (previous BF16 grade file). Add sensitivity, challenge or nested directories with their corresponding sensitivity_grade, challenge_grade or nested_grade directories. Add pathkl and marginal for the separate replays. Preserve the parent directory's preflight.json for each run. The analysis verifies the common device, model, input digests, prompt IDs, seeds and arm sets. Use --partial only for in-progress checks. A final analysis requires the full paired panel.

```sh
python -m experiments.acl2027.followup --manifest PRIMARY_JSON --out analysis/primary
python -m experiments.acl2027.gain_bound --manifest PRIMARY_JSON --out analysis/gain
python -m experiments.acl2027.crosscheck analysis/primary
python -m experiments.acl2027.evidence_check analysis
```

Separate estimators for filtered sampling, reverse KL and the transfer panel are in profile_results.py, duplex_results.py and transfer_results.py. The offline evidence archive excludes the prompts, generated completions, unrestricted test harnesses, credentials and licensed model weights. Read the study protocol and time-stamped follow-up decisions alongside the results.

## Selecting a direct baseline separately on each task

After building the paired tables, run the following exploratory sensitivity check.

```sh
python -m experiments.acl2027.task_choice analysis/challenges analysis/nested analysis/transfer
```

For each measured model and requirement, choose the best observed direct method within each task with no switching cost. Keep the same choice across all prompts and seeds of a task. The numerator sums these minimized times. The denominator sums times for the specified STEVE configuration on exactly the same requests. The eligibility sets in task_choice.py include the exact samplers. A guard with threshold 2 also meets the two-nat forward and 2.785-nat reverse KL ceilings. Whole-request routing qualifies only in the forward-only test. A 4-bit final verifier has no local ratio constraint and is excluded.

For a one-sided simultaneous bootstrap sensitivity limit, resample prompt IDs within each task, retaining all paired methods and seeds. For every fixed assignment of methods to tasks, center the resampled speed ratio at its original estimate. The largest centered error over assignments is the sum of the taskwise maxima, since the total STEVE time is common to every assignment within a resample. Subtract the 95th percentile of this maximum from the measured minimum. This is a first-order bootstrap approximation within one model, requirement and panel. It does not correct for selection of the scientific questions or for changing the measured hardware. test_task_choice.py checks the reduction against exhaustive enumeration on small synthetic data.

## Paired screening test

Reconstruct every greedy response from the stored accepted prefixes and BF16 corrections. For the first sample, the original BF16 prefill token is already present. Run the following after obtaining both screen arms at each slack on both models.

```sh
python -m experiments.acl2027.screen_pairs --runs QWEN_SCREEN LLAMA_PAIRED --out analysis/screening
```

The two choices use the same BF16 history. A paired position ends at the first outer rejection inclusive for the main comparison. Exclude replica bonus tokens without a raw counterpart. The strict subset retains only positions where both proposals differ from the BF16 choice by a strictly positive gap and neither proposal nor the BF16 choice is a stop token. This is a secondary conditional diagnostic. The fixed and induced counts are respectively transitions from a failure to a pass and from a pass to a failure at one nat on the same history. Report these separately from the rate among each method's own disagreements. The intervals resample whole prompts within task. These shadow scores do not measure the behavior of a separate autoregressive DFlash rollout.

## Direction of divergence and answer format

`reverse_budget.py` uses both conditional divergences from each diagnostic block. Target histories estimate forward KL. Reverse sequence KL requires the decoder's own histories. To score the latter, keep the same pinned build and the same gates as for the original run. Use `request_suite diagnostic --include shared` with teacher `runs/t$S/sb/records.jsonl`, and `--include directkl` with teacher `runs/t$S/db/records.jsonl`, each with its own output directory. Include the paths to those two new directories as `own.sb` and `own.db` in the corresponding manifest entry. Leave `own` out of entries without reverse runs. Run `python -m experiments.acl2027.reverse_budget --manifest MANIFEST --out analysis/primary`. Check each seed's record hashes and avoid treating the opposite conditional sum on the same prefixes as a sequence KL. The arithmetic checks in `evidence_check.py` work offline.

`math_outcomes.py` takes a cases JSON list with model, seed and an arms map from method name to records.jsonl. Supply the same panel file via `--problems`, both local tokenizer folders via `--llama` and `--qwen`, and the panel analysis directory via `--out`. The labels distinguish numeric errors from unparsed final answers under the repository's unchanged GSM8K contract. A cap is recorded independently. The four mutually exclusive pair strata sum to the original score gap. Conditioning on observed stopping is descriptive.

## Two-sided prefix audit

Run `python -m experiments.acl2027.prefix_audit PATH/TO/challenges` after the two-seed follow-up reduction. The log likelihood ratio is the sum up to the first exit of the safe interval, inclusive, or the whole answer if there is no exit. On a BF16 draw let W = G(y)/P(y), where G switches permanently to the exact law at that exit. The common cap and stop rule are part of the sample space. W is positive and bounded by exp(2), and its mean is one. Averaging W log W − W + 1 estimates reverse KL, averaging W − 1 − log W checks forward KL, and averaging |W − 1|/2 estimates total variation. The main forward estimator sums conditional KL on the same histories. Report the normalization check and prompt-clustered intervals. The unguarded decoder has no corresponding fixed likelihood-ratio bound, so use its own generated histories for reverse KL. A score change on the task need not track a change in these divergences.

The fixed-slack filter merges ages only when the conditional proposal law and the next state depend on that age and the observed prefix. A stochastic direct drafter under a cumulative budget can also have an unobserved balance. For that arm we report timings, grades and the analytical budget bound. To verify the bound, augment the target with the sampler's state transition conditional on the observed token and preceding hidden state, drawing the token itself from the target. Both processes now use the same transition kernel after emitting the token. The KL charges depend on the conditional token laws alone, and dropping the hidden trajectory contracts both KLs. The exhaustive tests in test_hidden_budget.py check this construction, including histories with the same visible prefix and age but different balances.

## Complete-answer checks

For duplex_results supply a `log_replay` path to the validated pathkl directory for each seed-43 block in addition to `timed`, `reference`, `diagnostic`, `root` (the duplex pass), `model` and `seed`. Verify the reference IDs and the original output IDs on each side. Only the target histories estimate forward KL and only the alternative's own histories estimate reverse KL. Both use the conditional KL accumulated over the corresponding prefixes. The signed log likelihood ratio is a higher-variance check.

If L = log(Q(Y)/P(Y)), then |tanh(L/2)| = |P(Y)-Q(Y)|/(P(Y)+Q(Y)). Taking one draw from each law and averaging the two values estimates complete-answer total variation with bounded summands. The two one-sided estimates use the positive and negative parts of P-Q separately. Mixing in an exact route with probability a shrinks TV by 1-a. For routed_reverse, subtract the route mutual information from (1-a) times the unrouted reverse KL. Estimate mutual information by averaging the posterior-to-prior Bernoulli KL over the two sample sources weighted by a and 1-a. Fields prefixed routed_ use a=exp(-2). The separate mix20 row uses a=0.2 and its KL columns come from the token-level posterior replay. No additional sampling run is needed.

When testing the GPU preset without Hub access, the `ServerArgs` device unit test uses the original model ID. Run in a scratch checkout with a symlink from that relative path to the same pinned snapshot as preflight. Use an empty directory for each run. The model server itself uses the pinned checkpoint.

## Additional sampling panel

The transfer manifest has one entry per model, with `model`, `root` (the run directory containing htime, hkl, hmarginal and hcontrol), `inputs` (the panel directory), `grade` (containing htime and hcontrol grade files), and true flags `hmarginal` and `hcontrol`. Run `python -m experiments.acl2027.transfer_results --manifest FILE --out DIR` and then `python -m experiments.acl2027.task_costs DIR`. For gain_bound, each manifest entry uses seed 2027, the same model code, `diagnostic` set to the hkl directory and `reference` set to htime/bf16/records.jsonl. These are 336 new sampling inputs, with grades on the 256 math and code prompts only. The transfer guard runs do not include the additional prefix replay and the stochastic budget has hidden state, so their KL entries stay empty.

The budgeted reverse replay reuses the exact direct and hierarchical diagnostic commands with the corresponding budgeted answers as the teacher. In a copy of the primary manifest, set `own` on each replayed seed to a dictionary with `sb` and `db` pointing at the validated stage roots containing shared/ and directkl/ respectively. Run `python -m experiments.acl2027.reverse_budget --manifest FILE --out DIR`. Report reverse KL only on the generating decoder's paths. The target-side arithmetic checks extend to all three seeds.

## Equal-retention diagnostic

This additional analysis uses Qwen and the same 336 target trajectories as the transfer sample. Point SOURCE to the earlier frozen run directory containing hpilot, htime and hkl. Keep that directory separate from the new build. Verify the same physical device, weights, inputs and packages against its preflight manifest. In the new build use the following commands after the regular preflight.

```sh
ACL_TEST_DEVICE=cuda python -m pytest -q experiments/acl2027/test_minimum_kl.py
python -m experiments.acl2027.equal_retention waterpilot --source "$SOURCE"
# Check prompt and output IDs, reference scores and the local inequalities first.
python -m experiments.acl2027.equal_retention water --source "$SOURCE"
```

The diagnostic uses the full logits for each position following BF16 prefill. At fixed maximal retention, minimize conditional forward KL by giving each unsaturated token on one side the same ratio to BF16. Clip the changes to the feasible token-wise capacities. The tighter side spends all of its available mass. The other side requires a single scalar threshold, estimated here by 42 iterations of bisection in float64. The untimed audit checks local retention, the stop probabilities, normalization, the ratio limits and both conditional KL inequalities. Each non-prefill row stores four costs per position. They are forward and reverse under the original law followed by forward and reverse under the alternative, evaluated at the same BF16 prefixes. Use only forward costs to estimate sequence KL on these trajectories. Exceedance counts use the ideal mathematical costs before clipping or rounding. The timed decoder continues to use the proportional allocation.

Use the following reducer for the disjoint pilot and then the complete experiment. The reducer compares token IDs, prompts, prefill, block alignment, conditional costs in both directions, retention error and the original replay. The output table contains no generated token IDs or texts.

```sh
python -m experiments.acl2027.collect_allocation --root runs --source "$SOURCE" --out "$OUT" --pilot
python -m experiments.acl2027.collect_allocation --root runs --source "$SOURCE" --out "$OUT"
```

## Paired uncertainty checks

Run the following in the extracted evidence archive with NumPy. The first program verifies the saved 10,000-draw intervals by reconstructing prompt-level means and order statistics separately from the GPU analysis code. The second recomputes the exploratory simultaneous lower limits for the three-seed Standard task table. All three seeds of a given prompt move together. The 32 comparisons comprise two objectives, two model families, four tasks and two direct drafter precisions. The one-sided tail level is 0.05/32. This sensitivity check was planned after looking at the individual point estimates. It covers the specified family of speed and KL comparisons and makes no inference about accuracy equivalence.

```sh
python3 check_intervals.py
python3 task_sensitivity.py analysis/primary --out verified-limits.csv
```
