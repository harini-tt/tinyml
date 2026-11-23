# Hierarchical speculative decoding experiments

Basic code for [the proposal](tinyml_proposal.pdf). Python 3.11+; run scripts directly
from this directory.

| File | What it does |
| --- | --- |
| `study.toml` | Models, precisions, thresholds, and pilot schedules |
| `config.py` | Experiment matrix and schedule definitions |
| `models.py` | Synthetic models and the Hugging Face BF16 reference |
| `decoding.py` | Direct/hierarchical decoding, verification, and rollback |
| `data.py` | Data splits, GSM8K scoring, and HumanEval grade import/export |
| `run.py` | Run commands and record timings/results |
| `analysis.py` | Select schedules and compare speed/accuracy |
| `tests/` | Correctness checks |

## Quick start

```bash
python3 run.py smoke
python3 -m pip install pytest
python3 -m pytest -q
python3 run.py --help
```

The smoke check runs all conditions on small synthetic models. It needs no downloads
or GPU. Outputs go into `runs/`; choose a fresh `--output` path when rerunning.
Datasets, weights, outputs, caches, and `.DS_Store` are Git-ignored.

## Experiments

`study.toml` follows the proposal: two targets, four head precisions, three replica
precisions, all controls, and outer thresholds 0/0.1/0.25/0.5. Thinking is off by
default; keep it fixed throughout the study. Each dataset gets 16 calibration and
64 held-out prompts, with three timed repetitions and a 2,048-token cap.

```bash
# Local JSONL exports: GSM8K uses question/answer; HumanEval uses
# task_id/prompt/entry_point/test. Use the official test sets.
python3 run.py prepare-data --gsm8k data/raw/gsm8k.jsonl --humaneval data/raw/humaneval.jsonl

python3 run.py plan --phase profile --output runs/profile.jsonl
python3 run.py plan --phase tune --output runs/pilot.jsonl
python3 run.py run --plan runs/pilot.jsonl --manifest data/manifests/calibration.jsonl --backend toy --output runs/pilot
python3 run.py lock --records runs/pilot/records.jsonl --output runs/schedules.json
python3 run.py plan --phase evaluation --locks runs/schedules.json --output runs/evaluation.jsonl
```

Use `plan --model qwen3_8b --mode direct` to work on a subset. The full pilot is
large: 27 trials per tunable precision configuration, repeating smaller direct
grids to match trial counts. Tune only on calibration prompts; reuse the exact
schedule at relaxed thresholds. Keep schedule locks with their source run metadata.
Synthetic schedules are only for checking the code, not GPU experiments.

GSM8K scoring expects a final `#### number`. HumanEval remains unscored until its
completion is tested externally: use `export-humaneval` and `import-humaneval`
(`--help` lists their arguments). Export one configuration at a time. These scripts
never execute generated code. `analyze` takes scored records plus a matching BF16
baseline; failures and cap hits remain in the denominator.

## GPU work still needed

Install `requirements.txt` on the GPU machine. `--backend huggingface` supports
`bf16_ar` as an uncached correctness reference. DFlash heads, low-bit calibration,
efficient kernels, and optimized state restoration still need implementation in
`models.py`. Neither supplied backend is eligible for reported speedups.

Keep the target tokenizer and cache precision fixed. Calibrate each head on its
matching verifier's features, record actual precision/kernel/checkpoint metadata,
and restore recurrent/convolutional state as well as KV state after rejection.
The readable loop in `decoding.py` is the correctness reference; override
`Runtime.generate` for GPU timing without Python logit copies and per-stage syncs.
Exact modes must reproduce BF16 token IDs. `buffer_fill` overlaps other stage timers.
