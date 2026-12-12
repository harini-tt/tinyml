# Reproducing STEVE experiments

Start with the [quick start](../README.md#installation-and-quick-start). `bash reproduce.sh --help` lists targets. `--dry-run` prints the cold-start plan without creating a volume, fetching inputs or reserving a GPU. It does not check credentials, quota or GPU availability.

## Offline reference results

After `bash setup.sh`, run `bash reproduce.sh figures`. It prints a fresh directory under `results/reproduction.<suffix>/`. To choose the directory, use `bash reproduce.sh figures --output results/my-report` with a path that does not exist.

- `tables/paper.md` summarizes the four-model comparisons, all 12 Qwen3-8B methods on Standard and Untouched, and historical L40S and RTX A6000 results. The six companion CSVs are checked byte-for-byte against [the references](../results/reference/).
- `figures/` contains ten PDFs: quality, baselines, slack, buffer size, batch scaling, replica precision, per-task speedups across both panels, four-model speedups overall and by task, and Gemma decode phases. The saved precision study includes FP8; the live sweep does not.

`bash reproduce.sh models` prints only the saved four-model CSV to stdout. Neither offline command runs inference. The live `all` target covers the supported Qwen3-8B suite on L40S only; it does not rerun the RTX A6000 study.

## What runs where

The client builds manifests locally. It connects to the active Modal workspace in environment `main`, creating `tinyml-experiments` if missing. Use a personal workspace and avoid concurrent first runs. The [launcher](../scripts/modal_b200.py) mounts the volume at `/storage`; `data`, `runs` and `checkpoints` in the worker directory refer to folders on that volume. Preparation and measurement jobs run sequentially. Keep the terminal connected.

The first live run includes six paid L40S jobs *in addition to* the benchmark, even for `demo`. The client runs a BF16-only arm on the calibration manifest, rebuilds complete prompt + continuation token sequences, applies GPTQ to the target, packs a separate INT8 vocabulary projection, and exports INT4 and INT8 DFlash models. The [preparation commands](../scripts/prepare_l40s.py) use separate serving and quantization images. Repeated runs verify manifests, calibration IDs and export metadata before reuse. A mismatched remote manifest or incomplete export needs inspection; the launcher does not force-overwrite it. `precision` and `all` also build two GPTQ replicas.

`run.json` records the remote run ID, manifest hashes and exact measurement commands. A local output name never selects an existing remote run. The client downloads measured `records.jsonl`, `summary.json` and batch `groups.json`, checks arm names, successful SGLang status, prompt IDs and hashes, then prints and plots the comparisons. `profiling` uses `profile.json`. Worker logs, raw trace passes and payloads stay on the volume. Avoid publishing raw prompts, generated code or job metadata.

If a download is interrupted, use the run ID printed at startup to retrieve the full remote directory into a **new** destination:

```sh
uv run --locked modal volume get --env main tinyml-experiments "/runs/$RUN_ID" "runs/$RUN_ID"
```

There is no fixed runtime estimate: cold builds, scheduling, output lengths and GPU clocks vary. The four-hour function timeout is a limit per job, not an expected duration. Separate allocations can have different performance, so each sweep block runs its own controls.

## Models, kernels and settings

- [Study](../experiments/studies/study.exp2.l40s.toml): `Qwen/Qwen3-8B` at `b968826d9c46dd6066d109eabc6255188de91218`, `z-lab/Qwen3-8B-DFlash-b16` at `9b41424b7109f9c5413454f481b09a82b85333f4`. Greedy decoding, thinking off, BF16 KV, 1,024 tokens including the formatted prompt. Batch one unless specified.
- [Serving build](../requirements-gpu.txt): SGLang `a3f0bff5babfe18d3862e134449cd8fd11fcb84a`, CUDA 13, Marlin weight-only kernels on L40S. The launcher installs the [in-tree plugin](../sglang_plugin/pyproject.toml) as an editable entry point. No manual patch to the SGLang checkout is needed for Qwen3-8B. [Quantization sources](../sglang_engine/__init__.py) pin LLM Compressor and compressed-tensors separately. `uv.lock` locks the local client, not every transitive GPU dependency.
- Stock DFlash uses the original BF16 drafter. Tuned DFlash uses an INT8 drafter with W8 draft projection and BF16 final verification. STEVE uses an INT4 drafter, NVFP4-A16 replica with W8 output projection, 16-token draft blocks and shared BF16 prefill. QuantSpec uses the separate replica with a **BF16** output head, γ = 8. The unchecked replica has no BF16 verification.
- Exact STEVE uses a 48-token buffer and early verification (margin 0.5, risk threshold 0.5, minimum 8 tokens). Lossy STEVE uses 64 tokens, no early stopping by risk, and δ = 1 nat. Relaxation compares the proposed token's logit to the maximum and protects stop tokens. Exact verifies the running target's argmax; near-ties can still differ across BF16 kernel shapes.

## Prompt selection and grading

The [input builder](../tools/engaging_data.py) checks public data hashes. [Seeded splits](../benchmarks/datasets.py) sort by prompt ID before shuffling with `42:<dataset>`. [q276](../tools/build_quantcal.py) uses 256 GSM8K and 20 HumanEval prompts after the calibration and evaluation slices, distinct from the evaluation panel. It is not `quantcal_eval128`.

- [Standard](../tools/build_standard.py): 128 each GSM8K, HumanEval and MBPP plus 80 first-turn MT-Bench prompts. The demo takes the first three IDs per task in manifest order. Inspect the generated `demo.jsonl` and `data/manifests/standard_v1.lock.json`.
- [Untouched](../tools/build_untouched.py): 128 SVAMP, 128 standard-library BigCodeBench, 32 chat and 32 translation prompts. Its 32 chat prompts also appear in Standard; do not pool these timing panels. Canonical code validation and completion grading use paid, network-isolated Modal CPU containers. Never run generated completions on the host.
- Batch panels use the first 64 per Standard task, or 64 each SVAMP and BigCodeBench plus 32 each chat and translation. Eight-prompt homogeneous blocks are interleaved across tasks and split into groups of 1, 2, 4 and 8. Exact uses three fixed inner rounds; relaxed uses four.
- After building the panels, print the actual IDs without reading completions:

```sh
uv run --locked python -c 'from steve.utils import read_jsonl; print(*(r["prompt_id"] for r in read_jsonl("data/manifests/standard_v1.jsonl")), sep="\n")'
```

## Interpreting outputs

Each arm uses a clean worker, disjoint warmup and cache flush. Timed rows exclude engine startup and the separate trace replay. Completion speedup is summed control time divided by summed candidate time on identical prompt IDs. Throughput is generated tokens divided by elapsed time; for batches count each group's latency once. [Single-request](../tools/engaging_stats.py) and [batch](../tools/plot_exp2_mlsys.py) intervals use 2,000 paired bootstrap draws stratified by dataset (seed 42), resampling prompts or homogeneous groups respectively. The demo has too few prompts for a paper claim. `comparison.csv` reports 95% bounds and trace mismatches; a missing matched DFlash comparison means that control was not timed.

`accuracy.csv` gives five equally weighted task accuracies and their mean change versus BF16 in percentage points. Chat and translation have no task grade. GSM8K and SVAMP use numeric answers; HumanEval, MBPP and BigCodeBench use pass/fail tests.

`slack` runs two blocks at fixed K = 64: δ = 0, 0.0001, 0.1, 0.25, 0.5 and δ = 0.75, 1, 1.5, 2, 3. `buffer` runs exact, risk-capped exact and δ = 1 separately at K = 16, 32, 48, 64, 96, 128. `precision` holds the output projection at BF16 to compare publicly buildable INT4, NVFP4 and INT8 bodies. It does **not** recreate the FP8-inclusive reference. `profiling` measures median scoring latency by width over five repetitions, using four q276 prompts and an assumed 864 GB/s nominal L40S bandwidth for the roofline calculation.

`all` covers the supported Qwen3-8B suite. `models` reads the saved Qwen3-4B, Qwen3-8B, Llama 3.1 8B and Gemma 4 12B comparisons. Live transfer requires the [historical checkout and patches](../experiments/four-model-l40s/reproduction.md), access to gated repositories, and rebuilding per-model pilot exports. The archived workspace and credentials are not supplied. [Hardware transfer results](../experiments/engaging/technical-report.md) used separate experiments, not this CLI.

## Local alternative

For token acceptance rather than kernel speed, run this on a BF16-capable CUDA machine with space for two model copies. It uses real Qwen3-8B rollouts and emulated low-bit weights, without Modal:

```sh
test -f data/manifests/standard_v1.jsonl || uv run --locked python -m tools.build_standard
uv run --locked python -m benchmarks.evaluate --study configs/study.dev.toml onpolicy \
  --model qwen3_8b --device cuda:0 --manifest data/manifests/standard_v1.jsonl \
  --limit 4 --rollout-tokens 64 --precision int4 --precision nvfp4 --precision int8 \
  --output runs/acceptance.json
```
