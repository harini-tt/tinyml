# Speculate Twice, Verify Once

**Bandwidth-Aware Lossy Speculative Decoding** · Massachusetts Institute of Technology

STEVE is a hierarchical speculative decoding framework that accelerates LLM inference by placing a lightweight 4-bit replica between a small draft model and the full-precision verifier. The replica checks short DFlash proposals until it fills a buffer. One BF16 pass verifies that buffer. Exact mode requires the verifier's top token; lossy mode can accept a nearby alternative.

[Additional L40S experiments](experiments/acl2027/comparisons/) include EAGLE-3 inside STEVE, [linear DLoop and standalone verifier comparisons](experiments/acl2027/comparisons/controls.md), and per-prompt measurements.

![STEVE architecture: a 4-bit replica checks DFlash drafts and fills a token buffer for one BF16 verification pass.](assets/architecture.png)

Across [464 Standard prompts](experiments/tables/exp2_mlsys/table_standard_12arms.csv) with Qwen3-8B on an NVIDIA L40S (batch size 1), STEVE at δ = 1 achieved **5.97×** speedup over greedy BF16 and **1.68×** over DFlash at the same δ.

## Installation and quick start

Install [uv](https://docs.astral.sh/uv/) and `curl`. The client uses Python 3.12. Live runs need a [Modal workspace](https://modal.com/) with L40S access and permission to create volumes and run jobs in `main`. 

```sh
git clone https://github.com/harini-tt/tinyml.git
cd tinyml
bash setup.sh
bash reproduce.sh demo --dry-run
```

**Live commands incur GPU and storage charge!** The first run builds the evaluation panel, creates your own `tinyml-experiments` volume, downloads public Qwen3-8B and DFlash weights, and runs six checkpoint-preparation jobs before timing anything. Later runs reuse verified exports. If `main` is absent, create it with `uv run --locked modal environment create main`.

```sh
uv run --locked modal token new
bash reproduce.sh demo
```

The demo times **12 real prompts** with greedy BF16, tuned exact DFlash, STEVE exact and STEVE lossy. It prints the comparison and saves a plot from that run. Use `main` for the full panel and matched lossy DFlash baseline.

## Reproducing experiments

Run from the repo root. Each live job uses one L40S; `accuracy` and `all` also use isolated Modal CPU graders. Append `--dry-run` to preview without contacting Modal, downloading data or writing results.


| Command                       | Measurement                                                                         |
| ----------------------------- | ----------------------------------------------------------------------------------- |
| `bash reproduce.sh main`      | Five headline methods, 464 Standard prompts                                         |
| `bash reproduce.sh baselines` | All 12 Standard methods including stock DFlash, QuantSpec and unchecked replica     |
| `bash reproduce.sh accuracy`  | Five methods on Standard + 320 Untouched prompts; five scored tasks                 |
| `bash reproduce.sh slack`     | Ten δ values from 0 to 3 nats at K = 64, matched DFlash controls                    |
| `bash reproduce.sh buffer`    | Six buffer caps from 16 to 128; exact, early verification and lossy                 |
| `bash reproduce.sh batch`     | 256 Standard prompts at batch sizes 1, 2, 4, 8 and δ = 0, 0.5, 1                    |
| `bash reproduce.sh precision` | INT4, NVFP4 and INT8 replica bodies with BF16 heads; no FP8                         |
| `bash reproduce.sh profiling` | Verification latency by width on four calibration prompts                           |
| `bash reproduce.sh all`       | All supported Qwen3-8B studies, including 12-method accuracy and Untouched batching |
| `bash reproduce.sh models`    | **Offline only:** four-model transfer results from saved measurements               |


## Outputs and figures

Live results go to `results/<run-id>/` and `/runs/<run-id>/` on your Modal volume. `run.json` records commands and panel hashes. For example, the demo writes `demo/comparison.csv`, `demo/comparison.png`, `demo/summary.json` and per-method `records.jsonl`. Pass `--output NEW_DIRECTORY` to choose a fresh local destination.

```sh
bash reproduce.sh figures
```

This offline target rebuilds reports from **saved** measurements in `results/reproduction.<suffix>/`. Open `tables/paper.md` for the comparisons or `figures/` for ten PDF charts. It checks all six CSVs against the [reference tables](results/reference/). No inference, credentials or GPU needed.

## Hardware and limitations

Speedups depend on GPU bandwidth, prompt mix and concurrency. [Cross-GPU experiments](experiments/engaging/technical-report.md) include RTX A6000 and L40S; the release CLI targets L40S. Exact verification can differ from a separate BF16 run near numerical ties. The four-model study requires historical patches, model access and separate exports. `all` does not reproduce that study or the original FP8 comparison.

See [reproduction details](docs/reproduction.md) for model revisions, calibration, prompt IDs, tuned baselines, confidence intervals and the local PyTorch alternative.

## Repository structure

- `steve/`, `benchmarks/` — reference decoder, datasets, evaluation and metrics.
- `sglang_engine/`, `sglang_plugin/` — GPU runners and in-process verification.
- `scripts/`, `configs/`, `experiments/studies/` — launchers, preparation and study definitions.
- `experiments/`, `analysis/`, `results/reference/` — research records and offline reports.
- `tests/` — run `uv run --locked python -m pytest -q`.

## Citation

Videet Mehta, Harini Thiagarajan, Anirudh Chari and Ben Volokh. *Speculate Twice, Verify Once: Bandwidth-Aware Lossy Speculative Decoding*. Massachusetts Institute of Technology. [Project repository](https://github.com/harini-tt/tinyml).

## Acknowledgments and license

Built with [SGLang](https://github.com/sgl-project/sglang), [DFlash](https://github.com/z-lab/dflash), [Qwen](https://huggingface.co/Qwen/Qwen3-8B) and [LLM Compressor](https://github.com/vllm-project/llm-compressor). Models and datasets retain their own terms.
