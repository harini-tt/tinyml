# Reproducing the scaling and DDTree studies

## Published measurements

From the repository root, use Python 3.12 and NumPy. No GPU, model download or private inputs are needed for this check.

~~~sh
C=experiments/acl2027/comparisons
python "$C/verify_studies.py"
~~~

The script recomputes 120 aggregate rows, 72 paired comparisons and 30 cross-size contrasts from 9,280 timed requests. It uses one stratified prompt draw for both sides and preserves the pairing across sizes. It also checks the 14B answer-format sensitivity counts. The numeric release contains output hashes, token counts, verification counts, completion times, cap flags and original binary grades. The verifier checks the reported aggregates from these records. Peak memory comes from independent device telemetry. Regrading generated programs requires the original restricted run artifacts.

- [Scaling protocol](scaling/protocol.md) and [results](scaling/RESULTS.md)
- [DDTree protocol](ddtree/protocol.md) and [results](ddtree/RESULTS.md)
- [Separate linear threshold calibration](loop-sweep/RESULTS.md)

## Recreate a measured GPU package

Use the pinned [base inputs](../README.md) and [linear calibration manifest](loop-sweep/run.md). The original tokenized inputs and project checkpoints must be supplied separately. The staging script reads a directory of these input files, checks every source and input hash against the original worker manifest and writes a new directory. It leaves the repository's default L40S code unchanged. Use separate environments for each package.

~~~sh
python "$C/stage_study.py" scaling "$INPUT_DIR" /tmp/steve-scaling
python "$C/stage_study.py" ddtree "$INPUT_DIR" /tmp/steve-ddtree
~~~

Use the staged directory as the working directory on the corresponding GPU. The bootstrap script assumes a fresh Linux CUDA development container, root privileges and Python 3.12. Keep Python assertions enabled. The original setup used the pinned SGLang revision in requirements-gpu.txt. The scaling worker used a cached wheel from the same commit, with a digest check in scale_prepare.py. The optional env_wheel.sh requires that specific cache.

### RTX PRO 6000 Blackwell Server Edition

Stage the team's prepacked 4B and 8B checkpoints and the unmodified 32B replica shards at the relative paths in [modal.json](scaling/runner/scale-data/modal.json). Copy the corresponding metadata from scale-data/checkpoints and scale-data/raw32 alongside the weights. [Weight hashes](scaling/weights.json) give file sizes and SHA-256 for both these inputs and the prepared models. The 14B replica and both larger drafters are prepared from the pinned [public sources](scaling/runner/scale-data/sources.json). The 14B adapter aligns its seven-position block in both arms.

~~~sh
set -e
bash experiments/acl2027/bootstrap.sh
source experiments/acl2027/env.sh
HF_HUB_OFFLINE=0 python scale_fetch.py 14 4
for b in 32 8 14 4; do
  python scale_prepare.py "$b"
  python scale_study.py smk "$b"
  python scale_study.py pilot "$b"
done
~~~

Review the smoke cases, pilot timing, available memory and prepared checkpoint hashes before timing the full panel.

~~~sh
set -e
for b in 32 8 14 4; do
  python scale_study.py full "$b"
done
~~~

### L40S reference DDTree

Stage the three Qwen3-8B project checkpoints as in the [comparison setup](../eagle_transfer/README.md). The DDTree runner uses the [authors' released code](https://github.com/naver-ai/DLoop/tree/307c88088644ee48152b996a2f7da22dba1714b0) with the feature extractor imported from the pinned local reference module. See the [license](DLoop-LICENSE) and [third-party notices](DLoop-NOTICE).

~~~sh
set -e
bash experiments/acl2027/bootstrap.sh
source experiments/acl2027/env.sh
python -m experiments.acl2027.preflight
HF_HUB_OFFLINE=0 python -m experiments.acl2027.baseline_weights --loop
python ddstudy.py smoke
~~~

After checking the accepted path, cache compaction, stop handling and four-task pilot, run the full timed comparison with the same staged files.

~~~sh
python ddstudy.py full
~~~

Grade the saved records separately using the project's isolated evaluator. Loading, warmup and grading are outside the timed requests. The cross-runtime comparison includes both decoder and runtime effects.
