# Hierarchical speculative decoding experiments

Basic code for [the proposal](tinyml_proposal.pdf). Python 3.12, managed by uv; run
scripts directly from this directory.

| File | What it does |
| --- | --- |
| `study.toml` | Models, precisions, thresholds, and pilot schedules |
| `pyproject.toml`, `uv.lock` | Local dependencies and their resolved versions |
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
| `modal_b200.py` | Run existing scripts on a Modal B200 with persistent weights and results |
| `study.dev.toml`, `study.sglang.toml` | Single-model studies for `--backend torch` and `--backend sglang` |
| `tests/` | Correctness checks |

## Quick start

```bash
uv sync --locked
uv run --locked python run.py smoke
uv run --locked python -m pytest -q
uv run --locked python run.py --help
```

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) first. `uv sync`
creates the ignored `.venv` using `.python-version` and installs the versions in
`uv.lock`, including Modal and the CPU/MPS reference dependencies. Use `uv run`
for local commands so they use this environment; no shell activation is required.
Commit dependency changes with the updated lockfile.

The smoke check runs all conditions on small synthetic models. It needs no downloads
or GPU. Outputs go into `runs/`; choose a fresh `--output` path when rerunning.
Datasets, weights, outputs, caches, and `.DS_Store` are Git-ignored.

## Experiments

`study.toml` follows the proposal: two targets, four head precisions, three replica
precisions, all controls, and outer thresholds 0/0.1/0.25/0.5. Thinking is off by
default; keep it fixed throughout the study. Both `study.toml` and `study.sglang.toml`
use the following disjoint splits, with three timed repetitions and a 1,024-token
total sequence limit (`max_seq_len`, including the formatted/tokenized prompt):

| Dataset | Calibration | Held-out evaluation |
| --- | ---: | ---: |
| GSM8K | 16 | 128 |
| HumanEval | 16 | 128 |

These sample from the [1,319-example GSM8K test split](https://huggingface.co/datasets/openai/gsm8k/blob/main/README.md)
and [164-task HumanEval set](https://huggingface.co/datasets/openai/openai_humaneval),
reserving 16 from each for calibration. Report them as held-out subsets, since the
calibration examples are excluded. Generation gets at most `1024 - prompt_tokens`
new tokens. Prompts that leave no output space are recorded as errors, without silent
truncation or removal. Every configuration uses the same fixed prompt IDs;
timing repeats are averaged within each prompt before paired bootstrap analysis and
do not increase the independent accuracy sample size. More examples improve precision
but do not guarantee a statistically significant difference, especially for small
accuracy changes on HumanEval. Manifests prepared with different counts must be regenerated.

```bash
# Local JSONL exports: GSM8K uses question/answer; HumanEval uses
# task_id/prompt/entry_point/test. Use the official test sets.
uv run --locked python run.py prepare-data --gsm8k data/raw/gsm8k.jsonl --humaneval data/raw/humaneval.jsonl

uv run --locked python run.py plan --phase profile --output runs/profile.jsonl
uv run --locked python run.py plan --phase tune --output runs/pilot.jsonl
uv run --locked python run.py run --plan runs/pilot.jsonl --manifest data/manifests/calibration.jsonl --backend toy --output runs/pilot
uv run --locked python run.py lock --records runs/pilot/records.jsonl --output runs/schedules.json
uv run --locked python run.py plan --phase evaluation --locks runs/schedules.json --output runs/evaluation.jsonl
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

No model benchmark has run on a GPU yet. The `torch` and `sglang` paths are tested on CPU/MPS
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
uv run --locked python run.py onpolicy --model qwen3_8b --device cuda:0 \
  --manifest data/manifests/calibration.jsonl --calibration data/manifests/calibration.jsonl \
  --precision nvfp4 --precision int4 --precision int2 --precision int1 \
  --calibrate --limit 16 --rollout-tokens 128 --output runs/onpolicy/qwen3_8b-ptq.json

# Distil the low-bit replicas on those rollouts and save packed checkpoints.
uv run --locked python run.py onpolicy --model qwen3_8b --device cuda:0 \
  --manifest data/manifests/calibration.jsonl --calibration data/manifests/calibration.jsonl \
  --precision int2 --precision int1 --calibrate --distill-steps 500 \
  --save checkpoints/replicas --output runs/onpolicy/qwen3_8b-distilled.json

uv run --locked python run.py --study study.dev.toml plan --phase tune --output runs/dev-pilot.jsonl
uv run --locked python run.py --study study.dev.toml run --plan runs/dev-pilot.jsonl \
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

`study.sglang.toml` explicitly selects `--fp4-gemm-backend flashinfer_cutedsl`
for the replica and DFlash servers. This uses FlashInfer's native `mm_fp4` for
the NVFP4 W4A4 replica and `mm_bf16_fp4` for the NVFP4 weight-only drafter. INT4
pack-quantized checkpoints use SGLang's compressed-tensors WNA16 Marlin path;
the checkpoint loader stays `compressed-tensors`. These dispatches are verified
against the pinned source, but fastest end-to-end performance still needs B200
measurements. Launch arguments and available resolved backend fields are recorded
with each run. See [SGLang's kernel backend options](https://docs.sglang.io/docs/advanced_features/server_arguments).

KV caches stay BF16: SGLang rejects an NVFP4 KV cache together with DFlash. Round-budget
schedules and relaxed `direct` (delta > 0) are not available on this backend and are
recorded as errors, so `study.sglang.toml` plans neither round budgets nor int2/int1.
Stage timings are coarser than the reference loop (the inner request is one opaque
call), and time to first token equals latency for single-request modes.

```bash
# For a Linux GPU host; Modal creates these environments in containers instead.
# SGLang and llm-compressor need different compressed-tensors versions.
uv venv --python 3.12 .venv-serve
uv pip install --python .venv-serve/bin/python -r requirements-gpu.txt
uv venv --python 3.12 .venv-quant  # install llm-compressor as in requirements-gpu.txt

# Launch plan and the list of things unverified on hardware; needs no GPU.
.venv-serve/bin/python -m sglang_engine.runtime --study study.sglang.toml --model qwen3_8b \
  --mode hierarchical --head int4 --replica nvfp4

# BF16 baseline on calibration prompts, then on-policy token IDs for calibration.
.venv-serve/bin/python run.py --study study.sglang.toml plan --phase tune --model qwen3_8b --mode bf16_ar --output runs/bf16_plan.jsonl
.venv-serve/bin/python run.py --study study.sglang.toml run --plan runs/bf16_plan.jsonl --manifest data/manifests/calibration.jsonl \
  --backend sglang --output runs/bf16_cal
.venv-serve/bin/python -m sglang_engine.prepare --study study.sglang.toml rollouts --model qwen3_8b \
  --records runs/bf16_cal/records.jsonl --manifest data/manifests/calibration.jsonl \
  --output runs/onpolicy/qwen3_8b.jsonl

# Checkpoints into checkpoints/sglang/ (run in .venv-quant).
.venv-quant/bin/python -m sglang_engine.prepare --study study.sglang.toml replica --model qwen3_8b \
  --precision nvfp4 --calibration runs/onpolicy/qwen3_8b.jsonl
.venv-quant/bin/python -m sglang_engine.prepare --study study.sglang.toml replica --model qwen3_8b \
  --precision int4 --calibration runs/onpolicy/qwen3_8b.jsonl
.venv-quant/bin/python -m sglang_engine.prepare --study study.sglang.toml drafter --model qwen3_8b --precision int4

# Profile pass latency against width and size the buffer, then run plans as usual.
.venv-serve/bin/python -m sglang_engine.profile --study study.sglang.toml --model qwen3_8b \
  --replica-precision nvfp4 --manifest data/manifests/calibration.jsonl \
  --output runs/sglang/profile-qwen3_8b-nvfp4.json
.venv-serve/bin/python run.py --study study.sglang.toml plan --phase tune --output runs/sglang-pilot.jsonl
.venv-serve/bin/python run.py --study study.sglang.toml run --plan runs/sglang-pilot.jsonl \
  --manifest data/manifests/calibration.jsonl --backend sglang --output runs/sglang-pilot
```

The profiler fits a fixed cost and per-token slope to each server, compares the floor
with a bandwidth roofline, and picks the buffer cap from the BF16 curve and the block
size from the replica curve: the widest pass within 10% of the cheapest one. Published
exports can replace `prepare` through `[sglang.checkpoints]`; other settings and their
defaults are in `sglang_engine/launch.py`.

## Modal B200

The launcher requests **one B200 per job**, using Modal's `gpu="B200"` setting
([GPU docs](https://modal.com/docs/guide/gpu)). The client runs locally; CUDA,
SGLang, and quantization dependencies are installed in remote containers. No local
virtual environment is uploaded. Serving and checkpoint preparation use separate
images, installed with uv and the existing pins in `requirements-gpu.txt` and
`sglang_engine.SOURCES`. These GPU environments have separate dependency constraints;
the local `uv.lock` does not lock their full dependency trees. The remote image builds
and model runs still need GPU validation.

```bash
# Once on your laptop (authenticate only if needed):
uv sync --locked
uv run --locked modal token new

# Confirm your workspace profile, then request a short B200 hardware check.
uv run --locked modal profile list
uv run --locked modal run --env main modal_b200.py::check
```

`token new` opens browser authentication. Choose the workspace you intend to use;
`profile activate <name>` switches existing profiles. `--env main` selects the
environment within that workspace, not the workspace itself. The check prints GPU
name, memory, and driver version, then exits. It does not test SGLang or download
models. Each job prints its dashboard URL for logs and resource usage.

The `tinyml-experiments` [Volume](https://modal.com/docs/guide/volumes) keeps
`data/`, `checkpoints/`, `runs/`, `results/`, and the Hugging Face cache across jobs.
Upload prepared manifests and plans explicitly; code and study files are uploaded
automatically. Run jobs sequentially and use a new output directory for each run.

```bash
# Prepare datasets locally as above. Check the plain BF16 model first.
uv run --locked python run.py --study study.sglang.toml plan --phase tune \
  --mode bf16_ar --output runs/modal-bf16.jsonl

uv run --locked modal volume create --env main tinyml-experiments
uv run --locked modal volume put --env main tinyml-experiments data/manifests /data/manifests
uv run --locked modal volume put --env main tinyml-experiments runs/modal-bf16.jsonl /runs/modal-bf16.jsonl

uv run --locked modal run --env main modal_b200.py::serve --command \
  "run.py --study study.sglang.toml run --plan runs/modal-bf16.jsonl --manifest data/manifests/calibration.jsonl --backend sglang --output runs/modal-bf16"

uv run --locked modal volume get --env main tinyml-experiments /runs/modal-bf16 runs/modal-bf16
```

For quantization, use `modal_b200.py::quantize --command` with the existing
`-m sglang_engine.prepare ...` commands above. Its outputs are immediately available
to the serving job through the same Volume. Prepare the BF16 calibration rollouts
first; quantized heads/replicas are not created by the launcher. Use `--detach`
with `modal run` for jobs that should continue after the terminal disconnects.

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
