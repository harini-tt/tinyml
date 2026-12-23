# Reproducing EAGLE-3, linear DLoop and the verifier controls

[Results and CPU reproduction](../comparisons/README.md) · [Baseline audit](../comparisons/controls.md) · [EAGLE-3 protocol](../comparisons/eagle-protocol.md)

## Prepare inputs

Run from the repository root with Python 3.12. Use the [base study](../README.md) to construct the pinned Qwen3-8B panels and collect the three BF16 sampling runs. Place each BF16 run's `records.jsonl` at `acl-inputs/refSEED.jsonl` for seeds 17, 43 and 109. These are sampled continuations used for teacher forcing. Stage the three calibrated base checkpoints, plus the W8A16 GPTQ final verifier at `checkpoints/sglang/qwen3_8b-replica-int8-final`. The verifier has a quantized output projection and a 276-prompt calibration set disjoint from Standard. The drivers verify exact weights. The repository does not redistribute these checkpoints or tokenized prompts.

Use the project's 32-example calibration manifest and the Qwen tokenizer at revision `b968826d9c46dd6066d109eabc6255188de91218`. Set TOKENIZER_DIR to the local snapshot path. The reference command prepares a standalone draft model for numerical checks using the [upstream implementation](https://github.com/naver-ai/DLoop/tree/307c88088644ee48152b996a2f7da22dba1714b0). See the [license](../comparisons/DLoop-LICENSE) and [notices](../comparisons/DLoop-NOTICE).

```bash
export PYTHONPATH="$PWD:$PWD/sglang_plugin"
git clone https://github.com/naver-ai/DLoop.git ../DLoop-reference
git -C ../DLoop-reference checkout 307c88088644ee48152b996a2f7da22dba1714b0
python -m experiments.acl2027.comparisons.prepare reference --checkout ../DLoop-reference
python -m experiments.acl2027.comparisons.prepare calibration --tokenizer "$TOKENIZER_DIR"
python -m experiments.acl2027.comparisons.prepare lock
```

## GPU comparisons

Use a fresh directory and a single dedicated L40S for each comparison or sampling seed. Follow the base study's disposable Ubuntu CUDA container instructions. The worker pins SGLang at `a3f0bff5babfe18d3862e134449cd8fd11fcb84a`. A new build of this branch will have a new source digest. Leave the same code and device in place between smoke tests, pilots and measurement.

```bash
set -e
bash experiments/acl2027/bootstrap.sh
source experiments/acl2027/env.sh
python -m experiments.acl2027.preflight
python -m experiments.acl2027.baseline_weights
```

Run greedy validation and inspect both reference summaries before timing. The trained DLoop checkpoint is fetched at a pinned revision. The one-stage control uses the same weights with looping disabled. The separate direct baseline uses the study's tuned INT8 DFlash configuration.

```bash
HF_HUB_OFFLINE=0 python -m experiments.acl2027.baseline_weights --loop
python -m experiments.acl2027.compare dsmoke
python -m experiments.acl2027.check_loop_reference
python -m experiments.acl2027.compare dpilot
python -m experiments.acl2027.reference_pilot
```

After checking gate decisions, lengths and proposed-token agreement, run `python -m experiments.acl2027.compare dfull`. To reproduce the sampling comparison, run the following once on each sampling worker with SEED set to 17, 43 or 109. Inspect the smoke and pilot reports before launching the full measurement. Standalone and STEVE timings use the same prompts. Teacher-forced replays are separate.

```bash
python -m experiments.acl2027.compare vsmoke --seed "$SEED"
python -m experiments.acl2027.compare vpilot --seed "$SEED"
python -m experiments.acl2027.compare vfull --seed "$SEED"
```

## EAGLE-3 transfer

Use the worker that completed vfull17. Stage [the EAGLE-3 checkpoint](https://huggingface.co/naver-ai/EAGLE3-Qwen3-8B/tree/c97616087f502097fbe7db7db5d3f3c854d350cd) at `checkpoints/sglang/eagle3`. The driver verifies the model and configuration hashes. For each STAGE in dsmoke17 and dpilot17 and each ARM in direct and int4, copy `runs/STAGE/ARM/records.jsonl` from the greedy worker to `eagle-ref/STAGE/ARM/records.jsonl`. The reference records test smoke and pilot outputs only.

```bash
E=experiments/acl2027/eagle_transfer
python "$E/eagle.py" pilot
python "$E/eaglehier_run.py" pilot hier relaxed
```

Inspect the winning tree, output agreement, forced corrections and cache rebuilds. Keep the pilot winner fixed. The original study used the 60-node tree for every EAGLE-3 arm. After successful validation, time the methods on the same GPU. The early-check arm was an exploratory follow-up.

```bash
python "$E/eagle.py" full
python "$E/eaglehier_run.py" full hier relaxed
python "$E/eaglehier_run.py" dflash
python "$E/eaglehier_run.py" pilot early
python "$E/eaglehier_run.py" full early
```

For the exact worker, inspect `args.eagle3`, `role` and `resolved.json`. Some names identify the DFlash runner template. In the CSVs, `eagle` is direct BF16, `eagle4` uses a standalone NVFP4 verifier, `hier` is exact EAGLE-3 STEVE with cap 32, `relaxed` uses cap 64 and one nat, `early` uses cap 48 with early checks, and `exact` is the DFlash-based STEVE control. Use the base study's isolated grading harness for generated programs.
