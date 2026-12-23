# STEVE evaluation for the ACL draft

This directory extends the Qwen3-8B L40S study at repository commit
`f7b4d2b14ac2ee4f9d5cf44425eefca4b6d668f0`. Results from earlier runs and
new runs are kept separate. Historical comparisons use the original saved
token IDs and timings. A new speed ratio always uses its own baseline
on the same device and identical prompts.

[DLoop and EAGLE-3 results, precision controls, source and paired statistics](comparisons/README.md)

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
  set split into nine disjoint groups. The locked order interleaves levels
  with a fixed shuffle inside each level. Every method
  in a shard runs on the same card. Score the final boxed answer after the
  reasoning block with Math-Verify 0.9.0. Count missing answers as incorrect.
  Report token counts and generation cap rates.
* The long greedy pilots included traces truncated at 8,192 tokens.
  Test sensitivity to the generation policy on the first 128 questions
  of the same order, comparing the greedy subset to the Qwen3 thinking
  recommendations (temperature 0.6, top-k 20, top-p 0.95, min-p 0).
  Keep seed 17, identical caps and prompts, and all four methods. The
  controls test the distribution transform against an independent oracle
  and allow disjoint target/proposal support after truncation. Do not use
  these truncated distributions for the full-vocabulary KL measurement.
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
python -m experiments.acl2027.width_model RAW ANALYSIS
python -m experiments.acl2027.plot_mechanism ANALYSIS > ANALYSIS/mechanism.tex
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
python -m experiments.acl2027.suite long --root runs/math-0 --parts 0/9 --gate runs/long-smoke runs/long-pilot
python -m experiments.acl2027.suite smoke-reason --root runs/qsmoke
python -m experiments.acl2027.suite pilot-reason --root runs/qpilot
python -m experiments.acl2027.suite reason --root runs/reason-0 --parts 0/4 --gate runs/qsmoke runs/qpilot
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

Collect the completed shard directories under `runs`. Keep the inference
environment isolated from the grading environment. Use the same locked
tokenizer as in the benchmark. Use the matching project prompt manifest,
including test programs, only on the grading side.

```sh
python -m experiments.acl2027.diagnostics kl --runs runs/kl17 runs/kl43 runs/kl109 --out ANALYSIS/diagnostics
python -m experiments.acl2027.diagnostics screen --runs runs/screen --out ANALYSIS/diagnostics
python -m experiments.acl2027.diagnostics greedy --runs runs/replay --out ANALYSIS/diagnostics
python -m experiments.acl2027.inference decode --runs runs/math-* --tokenizer TOKENIZER_DIR --out decoded
MATH_PYTHON=path/to/math-venv/bin/python
"$MATH_PYTHON" experiments/acl2027/grade_math.py --questions MATH500_JSONL --decoded decoded/*.jsonl --out grades
python -m experiments.acl2027.inference measure --math --expected 500 --runs runs/math-* --grade grades --out ANALYSIS/math
python -m experiments.acl2027.inference measure --runs runs/s17 runs/s43 runs/s109 --grade grade17 grade43 grade109 --out ANALYSIS/sampling
```

For the 128-problem sensitivity analysis, substitute `reason-*`, use
fresh decoded and grade directories, and supply `--math --qwen-sampling
--expected 128` at measurement time. Each graded reasoning response
carries the hash of the original token sequence. The full-vocabulary
analysis verifies the KL bounds on every observed target trajectory
before pooling. Its retention increment is the gain in overlap at a
fixed BF16 history. Actual generation may visit different histories.

### Exact sampling sensitivity

The first Standard sampling seed (17) gave 25.5 committed tokens per BF16
pass for exact STEVE at cap 64. It took 644.3 s versus 565.5 s for exact
DFlash. Before running either remaining seed, we chose one shorter cap,
32, and kept the full 64-token study unchanged. Inverting the fixed-length
formula at nominal length 56 suggests an effective rejection rate of 3.3%.
With that illustrative rate and the historical phase times, the cost model
prefers 32 among 16, 32, 48 and 64 for 3.46 to 4.14 tokens per replica
round. The rate is inferred from aggregate length rather than a measured
per-token hazard. Report the paired comparison on seeds 43 and 109 only.

Run these checks on the sampling GPU with the same software and checkpoints.
The template, target, draft weights, precision, sampling parameters and cap
on generated tokens remain fixed.

```sh
python -m experiments.acl2027.suite smoke-width --root runs/wsmoke
python -m experiments.acl2027.suite pilot-width --root runs/wpilot
python -m experiments.acl2027.suite width --root runs/width43 --seed 43 --gate runs/wsmoke runs/wpilot
python -m experiments.acl2027.suite width --root runs/width109 --seed 109 --gate runs/wsmoke runs/wpilot
```

Once both pairs have been graded, use `sampling_width` to verify that the
only difference in the two STEVE server configurations is the buffer cap.
Use `reasoning` to compare the 128-problem intersection across policies.
The complete audit covers 14,576 timed generations in 78 files, including
the two extra cap settings, and verifies the replay sources independently.

```sh
python -m experiments.acl2027.sampling_width --main runs/s43 runs/s109 --width runs/width43 runs/width109 --grades grade43 grade109 --short-grades gradeW43 gradeW109 --out ANALYSIS
python -m experiments.acl2027.reasoning --panel acl-inputs/math500.jsonl --greedy grades --recommended sampled_grades --out ANALYSIS
python -m experiments.acl2027.audit_study --inputs acl-inputs --runs runs/s17 runs/s43 runs/s109 runs/kl17 runs/kl43 runs/kl109 runs/screen runs/replay runs/math-[0-8] runs/reason-[0-3] runs/width43 runs/width109 --out ANALYSIS
python -m experiments.acl2027.paper_tables ANALYSIS paper-tables
```

## Numeric evidence and independent check

After the full audit, export one numeric row per timed request. Place the
seed-specific grades under ANALYSIS/grade17, grade43, grade109, gradeW43 and
gradeW109. The two directories of math grades are GRADING/math/grades and
GRADING/reason/grades. Generated text, token IDs, test programs, model
weights, server logs and account information never enter this export.

```sh
python -m experiments.acl2027.observations --inputs acl-inputs --grading GRADING --analysis ANALYSIS \
  --runs runs/s17 runs/s43 runs/s109 runs/math-[0-8] runs/reason-[0-3] runs/width43 runs/width109
python experiments/acl2027/check_release.py ANALYSIS
```

The second command uses only the Python standard library. It independently
checks prompt and device pairing, recomputes aggregate and per-task speed,
length, accuracy and cap metrics, checks the identity of the subsets and
verifies the empirical forward KL inequality on the shared BF16 histories.
Prompt numbers are zero-based positions within the fixed Standard or MATH
manifest. Width and sample use Standard. Long and reason use MATH.
