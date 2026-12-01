# RTX A6000 replication (item 6)

Owner: Ani

Status: draft — the Standard measurements are complete. Engaging is running the OOD suites.

Claim: On Standard, exact and relaxed hierarchy completed the full panel 1.35× and 1.80× faster than stock DFlash on A6000. Giving direct DFlash the same acceptance threshold narrowed those gains to 1.26× and 1.57×. At batch 8 the exact fixed-round hierarchy slowed to 0.81× stock DFlash and the relaxed estimate was 0.97× [0.92, 1.01].

Setup: Qwen3-8B BF16 target. Standard contains 128 GSM8K, 128 HumanEval, 128 MBPP and 80 first-turn MT-Bench requests. Serial comparisons use all 464. The batch sweep uses 64 from each benchmark (256 requests).

Source: Engaging jobs 31009181 (serial) and 31009182 (batch). The L40S estimates and intervals come from the team's [published Standard table](https://github.com/harini-tt/tinyml/blob/c054483ec6a420cdef30ebe9794a9cfda552215c/experiments/tables/exp2_mlsys/table_standard_12arms.csv). The table builder is [tools/plot_a6000_replica.py](../../tools/plot_a6000_replica.py).

| Figure | Shows |
|---|---|
| fig_a6000_replica_interim | A6000 speedup by benchmark, transfer from L40S at equal slack, and A6000 batch scaling on Standard. |

**Caption.** Completion-time speedup of exact and relaxed hierarchy on Qwen3-8B. (a) Each A6000 benchmark and the full Standard panel relative to stock DFlash using its released BF16 drafter and the same BF16 target. “All” divides total request times. (b) Speedup on each GPU relative to tuned W8/INT8 DFlash at the same slack as the hierarchy. (c) Speedup at each concurrent batch size relative to stock DFlash at that batch size. Exact uses a 48-token buffer and relaxed uses a 64-token buffer at δ = 1 nat. The fixed-round batch implementation, including B=1, is a separate experiment from the serial hierarchy in (a) and (b). Bars give 95% paired bootstrap intervals across prompts or homogeneous prompt batches, stratified by benchmark (2,000 draws). The line at 1× marks parity. Timings include changes in output length. The figure shows the exact and δ = 1 endpoints. The full [serial](../../experiments/engaging/a6000-replica-study/measurements/a6000-paper-standard.json) and [batch](../../experiments/engaging/a6000-replica-study/measurements/a6000-paper-batch.json) measurements include the intermediate settings.

## Data and reproduction

Each row in [the plot table](data/table_a6000_replica.csv) identifies its panel, suite, hardware, prompt count, batch size, hierarchy configuration, DFlash control, source and input digest. Speedup divides total control time by total hierarchy time. The lower and upper columns are paired 95% interval endpoints. For serial benchmark rows, `tau_outer` gives committed tokens per outer BF16 check.

```bash
python poster/a6000_replica/plot.py
```

To refresh the table from verified results, run the following from the experiment branch. Supply the paper tables from `main` via `--paper-tables` if they are in another checkout. When both OOD suites have passed verification, omit `--standard-only` to render both suites. Each suite keeps its own denominators and prompt counts. The panels share 32 chat prompts.

```bash
python -m tools.plot_a6000_replica --standard-only --paper-tables /path/to/main/experiments/tables/exp2_mlsys
```
