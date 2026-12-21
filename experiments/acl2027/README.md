# STEVE evaluation for the ACL draft

This directory extends the Qwen3-8B L40S study at repository commit
`f7b4d2b14ac2ee4f9d5cf44425eefca4b6d668f0`. Results from earlier runs and
new runs are kept separate. Historical comparisons use the original saved
token IDs and timings. A new speed ratio always uses its own baseline
on the same device and identical prompts.

## Measurements

* Sample the 464 fixed Standard prompts at temperature one, full vocabulary,
  no thinking, and a total budget of 1,024 tokens including the prompt.
  Preselected independent run seeds are 17, 43 and 109. All decoder arms within
  one seed run on one L40S, in a seeded random order. A fresh server warms up
  on two synthetic prompts. Run greedy and sampled measurements separately.
* Primary arms are BF16 autoregression, tuned direct DFlash on the BF16 target,
  the standalone 4-bit verifier accelerated by DFlash, and STEVE. Vary slack
  across 0, 0.5 and 1 for both direct and hierarchical verification. The
  stochastic hierarchy uses a fixed cap of 64 and no early checks. For
  direct and hierarchical exact sampling check the temperature and guard
  against kernel fallback to greedy. Prefer SGLang's native exact DFlash sampling
  kernel when available. Use an explicitly verified categorical implementation
  for a full set if the native kernel cannot run.
* Estimate forward sequence KL by forcing the same sampled BF16 histories
  through each decoder and summing the full-vocabulary conditional KL at each
  visited position. Include all three seeds if time permits. Shared BF16 prompt
  state is the paired control. Also measure the standalone replica with its
  native prompt cache. This evaluation uses separate unreported timings.
  Evaluate the same histories at 0, 0.25, 0.5, 1 and 2 nats.
* For greedy fidelity, replay the complete trajectories of the four saved
  Standard arms with the BF16 verifier, including greedy BF16 itself to
  measure numerical variation. A greedy policy has point mass on one token.
  Its excess KL relative to the best point mass is the BF16 logit gap.
  Summing or averaging these gaps on each decoder's own paths is distinct
  from the forward sequence KL in the sampling study.
* In an additional instrumented greedy pass, record each raw proposal, replica
  decision and BF16 score on aligned histories. Exclude replica-only bonus
  tokens from the comparison. The primary analysis counts positions reached
  up to and including the first BF16 rejection. Also report submitted positions
  separately. No task answers are visible to the decoder.
* Long reasoning uses Qwen3-8B with thinking enabled, greedy decoding, a cap
  of 8,192 new tokens and the public MATH-500 split at commit
  `6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be`. Use the entire 500-problem
  set when feasible. The locked order interleaves levels with a fixed shuffle
  inside each level. A smaller panel, if required by the time budget, is a
  prespecified prefix of that order, determined by runtime only. Every method
  in a shard runs on the same card. Score the final boxed answer after the
  reasoning block with Math-Verify 0.9.0. Count missing answers as incorrect.
  Report token counts and generation cap rates.
* Sample NVML memory used on the exclusive device every 50 ms, separately
  during initialization, warmup and evaluation. This includes reserved pools.
  It estimates deployment demand under this runtime configuration. The sample
  maximum is a lower bound on an instantaneous peak.
* Completion speedup divides the two sums of elapsed request times. Also report
  total tokens per second, average generated length and tokens committed per
  check. The latter excludes the first token from prefill and includes corrections.
  Use 10,000 paired prompt-level bootstrap draws stratified by task or
  difficulty and device. Keep all draws of a prompt together when resampling.
  Intervals conditional on the chosen seeds do not measure run-to-run system noise.

## Inputs and smoke gates

Run from the repository root. The locked CPU environment is independent of the
GPU environment. The calibrated weights and reference trajectories must match
the project's checksums. The public Qwen weights are fetched from Hugging Face
at a pinned revision. The transfer study uses the original 32-example
calibration of the three additional models.

```sh
export PYTHONPATH="$PWD:$PWD/sglang_plugin"
uv run --locked python -m pytest -q tests experiments/acl2027
python -m experiments.acl2027.fetch_archive RAW
python -m experiments.acl2027.survival RAW ANALYSIS
python -m experiments.acl2027.mechanism RAW ANALYSIS
python -m experiments.acl2027.archive_results RAW ANALYSIS
python -m experiments.acl2027.panels --raw RAW --standard STANDARD_JSONL \
  --math MATH500_JSONL --tokenizer TOKENIZER_DIR --out acl-inputs
```

On a clean, disposable x86-64 Ubuntu 24.04 CUDA 13 development container
with an L40S, copy this tree, the three calibrated checkpoints and locked
inputs. Record a SHA-256 source manifest identifier in build.sha256.
Do not transfer task test programs, answer keys or account credentials.
Run the system package installer only in the disposable container.

```sh
bash experiments/acl2027/bootstrap.sh
source experiments/acl2027/env.sh
python -m experiments.acl2027.preflight
ACL_TEST_DEVICE=cuda python -m pytest -q experiments/acl2027
python -m experiments.acl2027.suite smoke-sampling --root runs/smoke
python -m experiments.acl2027.suite smoke-audit --root runs/audit --teacher runs/smoke/bf16/records.jsonl
python -m experiments.acl2027.suite pilot-standard --root runs/pilot
python -m experiments.acl2027.suite smoke-long --root runs/long-smoke
python -m experiments.acl2027.suite pilot-long --root runs/long-pilot
```

Inspect the first outputs, prompt template, lengths, stopping, independent
diagnostic replay, throughput and memory. A failed arm stops the suite. Do not
combine partial runs or silently skip failed prompts. Use separate output
directories for instrumentation, pilots and final runs.

```sh
python -m experiments.acl2027.suite sample --seed 17 --root runs/s17 --gate runs/smoke runs/pilot
python -m experiments.acl2027.suite kl --seed 17 --root runs/kl17 \
  --teacher runs/s17/bf16/records.jsonl --gate runs/audit
python -m experiments.acl2027.suite screen --root runs/screen --gate runs/audit
python -m experiments.acl2027.suite greedy-replay --root runs/replay --gate runs/audit
python -m experiments.acl2027.suite long --root runs/math-0 --parts 0/4 --gate runs/long-smoke runs/long-pilot
```

Repeat sampling at the remaining seeds and long reasoning at the remaining shard
indices. Validate the copied records against their checksums before releasing
each GPU. Grade generated Python only in the isolated Docker setup in grade.py.
Use a fresh, network-disabled, unprivileged container with no host mounts
for each distinct program. Cache by program and immutable image digest.
MATH-500 uses a separate Python environment with
`math-verify[antlr4_13_2]==0.9.0`.

## Analysis

`validate.py` checks the metadata, committed sequences, acceptance decisions and
precision controls. `diagnostics.py` handles the greedy replay, actual screening
and predictive KL. `inference.py` combines paired tasks and memory by arm.
The primary tables include every measured point. Every script can print its
arguments via `--help`. Raw telemetry and generated code are kept separate
from the paper and its anonymized tables.
