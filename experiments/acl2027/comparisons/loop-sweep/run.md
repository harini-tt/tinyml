# Repeating the linear DLoop sweep

Use the [Qwen setup](../../eagle_transfer/README.md) with the [pinned base inputs](../../README.md), the trained DLoop reference module, and the project's three calibrated checkpoints. Before locking the package, add the calibration panel using the project manifests and the local transfer directory containing `alpaca_eval.json` and `heldout.jsonl` from [the transfer builder](../../transfer_panel.py).

```bash
python -m experiments.acl2027.loop_panel --source data/manifests \
  --transfer "$TRANSFER_DIR" --tokenizer "$TOKENIZER_DIR" --out acl-inputs
python -m experiments.acl2027.comparisons.prepare lock
```

Use the same locked package on two separate L40S cards and fresh output directories on each. After the base environment bootstrap and checkpoint staging, set CARD to a or b. Keep assertions enabled.

```bash
set -e
source experiments/acl2027/env.sh
python -m experiments.acl2027.preflight
HF_HUB_OFFLINE=0 python -m experiments.acl2027.baseline_weights --loop
python -m experiments.acl2027.loop_sweep dsmoke17 --card "$CARD"
python -m experiments.acl2027.check_loop_reference
python -m experiments.acl2027.loop_sweep dpilot17 --card "$CARD"
python -m experiments.acl2027.reference_pilot
```

Inspect the smoke tests and reference pilot before starting calibration. The next step also checks the validation files, paired token streams, verification counts and reference decisions.

```bash
python -m experiments.acl2027.loop_sweep calibration --card "$CARD"
```

Copy the two runs directories to separate locations on the analysis host. Select once using the 58 calibration prompts per card. No evaluation data enter the selection command. Use a new file for the selection.

```bash
python -m experiments.acl2027.loop_select "$RUNS_A" "$RUNS_B" --out calibration-new.csv
```

Set PICK to the printed name on both cards. The recorded choice was g100. The driver reverses execution order on B and skips duplicate thresholds.

```bash
python -m experiments.acl2027.loop_sweep evaluation --card "$CARD" --chosen "$PICK"
```

Validate and save the full output, including each arm's records and hash, before releasing the GPU. Grade the exact timed outputs with the [isolated grader](../../grade.py). Chat is ungraded. For the archived measurements, run the following command from the repository root to recompute the paired results from the numeric request table.

```bash
python -m experiments.acl2027.loop_analysis experiments/acl2027/comparisons/loop-sweep
```
