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
| `quant.py` | Bit-accurate NVFP4/INT8/INT4/INT2/INT1 reference: fake-quant, packed checkpoints |
| `torch_backend.py` | Real BF16 target and emulated quantized replica with KV cache and rollback |
| `onpolicy.py` | Measure and improve how many replica tokens BF16 accepts |
| `sglang_engine/` | B200 path: quantized replica + DFlash drafter in SGLang, BF16 buffer verification |
| `study.dev.toml`, `study.sglang.toml` | Single-model studies for `--backend torch` and `--backend sglang` |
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

## Backends

| `--backend` | What runs | Speedup-eligible |
| --- | --- | --- |
| `toy` | Synthetic logits; precision names only pick a perturbation | No |
| `huggingface` | BF16 target, uncached full-prefix recompute, `bf16_ar` only | No |
| `torch` | BF16 target and fake-quantized replica with a KV cache and exact rollback; `bf16_ar`, `replica_ar`, `replica_to_target` | No (emulated kernels) |
| `sglang` | SGLang servers on packed low-bit checkpoints with a DFlash drafter; all modes | Yes, once validated on hardware |

Nothing here has run on a GPU yet. The `torch` and `sglang` paths are tested on CPU/MPS
with tiny random models and fake servers only; treat every number from them as
unvalidated until the first exact-match run passes on the B200.

Use memory-bound targets. Quantization and speculation only pay when a pass is
dominated by reading weights; an 8B NVFP4 replica at batch one may be limited by
per-step overhead instead. A larger target is one more `[models.*]` entry.

## Quantized replicas (`quant.py`, `--backend torch`)

`quant.py` is the hardware-independent reference for replica precisions. It runs no
fast kernels. Replicas are weight-only (activations stay BF16); `lm_head`, embeddings
and norms are not quantized.

| Scheme | Levels (x group scale) | Bits/weight incl. scales |
| --- | --- | --- |
| `nvfp4` | E2M1, blocks of 16, FP8 E4M3 block scale, FP32 tensor scale | 4.5 |
| `int8` | -127..127, groups of 32 | 8.5 |
| `int4` | -7..7, groups of 16 | 4.5 |
| `int2` | {-3, -1, 1, 3} | 2.5 |
| `int1` | sign x mean magnitude | 1.5 |

The NVFP4 tensor scale defaults to a power of two so every value is exact in BF16;
packed bytes match the compressed-tensors reference under its own scale rule. `int2`
and `int1` are far off-policy after plain quantization and need distillation.

```bash
# How well does BF16 accept each replica? Calibrate on BF16 greedy rollouts.
python3 run.py onpolicy --model qwen3_8b --device cuda:0 \
  --manifest data/manifests/calibration.jsonl --calibration data/manifests/calibration.jsonl \
  --precision nvfp4 --precision int4 --precision int2 --precision int1 \
  --calibrate --limit 16 --rollout-tokens 128 --output runs/onpolicy/qwen3_8b-ptq.json

# Distil the low-bit replicas on those rollouts and save packed checkpoints.
python3 run.py onpolicy --model qwen3_8b --device cuda:0 \
  --manifest data/manifests/calibration.jsonl --calibration data/manifests/calibration.jsonl \
  --precision int2 --precision int1 --calibrate --distill-steps 500 \
  --save checkpoints/replicas --output runs/onpolicy/qwen3_8b-distilled.json

python3 run.py --study study.dev.toml plan --phase tune --output runs/dev-pilot.jsonl
python3 run.py --study study.dev.toml run --plan runs/dev-pilot.jsonl \
  --manifest data/manifests/calibration.jsonl --backend torch --output runs/dev-pilot
```

`onpolicy` reports teacher-forced top-1 agreement, the BF16 logit gap of the replica's
choices, and how many of K free-run replica tokens BF16 accepts per buffer cap and
delta. One manifest passed twice is split into alternating rows. Saved checkpoints in
`[torch] replica_dir` take precedence over in-process quantization. `[replica_cache]`
sets a quantized KV cache per replica; the target's cache always stays BF16. Prepare
manifests with the same study file you run with (`study.dev.toml` uses smaller splits).

## SGLang engine (`sglang_engine/`, `--backend sglang`)

The inner engine is SGLang's native DFlash speculative decoding with the quantized
replica as its target. Each cycle asks it for up to K tokens from the committed prefix,
then one BF16 request scores the buffer (input-token logprobs; logprob gap = logit gap)
and `decoding.verify` decides. SGLang's prefix cache makes KV rollback free.

| Precision | Kernel on B200 | Notes |
| --- | --- | --- |
| `nvfp4` | FlashInfer FP4 GEMM (native Blackwell) | W4A4 by default, W4A16 optional |
| `int4`, `int8` | Marlin packed-weight GEMM (generic, not Blackwell-specific) | Activations BF16 |
| `int2`, `int1` | none | Refused; recorded as unsupported |

KV caches stay BF16: SGLang rejects an NVFP4 KV cache together with DFlash. Round-budget
schedules and relaxed `direct` (delta > 0) are not available on this backend and are
recorded as errors, so `study.sglang.toml` plans neither round budgets nor int2/int1.
Stage timings are coarser than the reference loop (the inner request is one opaque
call), and time to first token equals latency for single-request modes.

```bash
# Two environments: SGLang and llm-compressor pin different compressed-tensors versions.
python -m venv .venv-serve && .venv-serve/bin/pip install -r requirements-gpu.txt
python -m venv .venv-quant  # install llm-compressor as described in requirements-gpu.txt

# Launch plan and the list of things unverified on hardware; needs no GPU.
python3 -m sglang_engine.runtime --study study.sglang.toml --model qwen3_8b \
  --mode hierarchical --head int4 --replica nvfp4

S="--study study.sglang.toml"
# BF16 baseline on calibration prompts, then on-policy token IDs for calibration.
python3 run.py $S plan --phase tune --model qwen3_8b --mode bf16_ar --output runs/bf16_plan.jsonl
python3 run.py $S run --plan runs/bf16_plan.jsonl --manifest data/manifests/calibration.jsonl \
  --backend sglang --output runs/bf16_cal
python3 -m sglang_engine.prepare --study study.sglang.toml rollouts --model qwen3_8b \
  --records runs/bf16_cal/records.jsonl --manifest data/manifests/calibration.jsonl \
  --output runs/onpolicy/qwen3_8b.jsonl

# Checkpoints into checkpoints/sglang/ (run in .venv-quant).
python3 -m sglang_engine.prepare --study study.sglang.toml replica --model qwen3_8b \
  --precision nvfp4 --calibration runs/onpolicy/qwen3_8b.jsonl
python3 -m sglang_engine.prepare --study study.sglang.toml replica --model qwen3_8b \
  --precision int4 --calibration runs/onpolicy/qwen3_8b.jsonl
python3 -m sglang_engine.prepare --study study.sglang.toml drafter --model qwen3_8b --precision int4

# Profile pass latency against width and size the buffer, then run plans as usual.
python3 -m sglang_engine.profile --study study.sglang.toml --model qwen3_8b \
  --replica-precision nvfp4 --manifest data/manifests/calibration.jsonl \
  --output runs/sglang/profile-qwen3_8b-nvfp4.json
python3 run.py $S plan --phase tune --output runs/sglang-pilot.jsonl
python3 run.py $S run --plan runs/sglang-pilot.jsonl \
  --manifest data/manifests/calibration.jsonl --backend sglang --output runs/sglang-pilot
```

The profiler fits a fixed cost and per-token slope to each server, compares the floor
with a bandwidth roofline, and picks the buffer cap from the BF16 curve and the block
size from the replica curve: the widest pass within 10% of the cheapest one. Published
exports can replace `prepare` through `[sglang.checkpoints]`; other settings and their
defaults are in `sglang_engine/launch.py`.

## Known limits

- Exact modes may not be bit-exact in BF16: a block verify pass and token-by-token
  decoding can differ at near-ties. `[torch] dtype = "float32"` is a noise-robust reference.
- BF16 logits above 16 are spaced 0.125 apart, so delta = 0.1 can act as exact matching.
- Checkpoints built by `sglang_engine/prepare.py` (llm-compressor) choose different
  scales from `quant.py`; `onpolicy` numbers predict format-level behaviour only.
- The DFlash head exists only through SGLang; head modes are unsupported on `torch`.
- The z-lab Qwen3-8B drafter is trained for thinking off, the modal-labs Qwen3.5-9B
  drafter was benchmarked with thinking on. The study fixes thinking off.
- Qwen3.5 rollback is recompute-from-zero on `torch` and re-prefills from a tracked
  recurrent state on `sglang`.
