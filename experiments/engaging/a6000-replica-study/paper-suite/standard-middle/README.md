# Middle-model precision on Standard

This run compares INT4, NVFP4A16, INT8 and FP8 on the Standard panel with the production Qwen3-8B hierarchy on one L40S. Each format uses the same W8 output projection, INT4 learned DFlash drafter, shared BF16 prefill and independent BF16 final target. Exact verification uses the paper's early risk check and K=48. Relaxed verification uses a one-nat threshold and K=64. Each method processes all 464 prompts (128 GSM8K, 128 HumanEval, 128 MBPP, 80 MT-Bench). Controls include BF16 autoregression, stock DFlash and the paper's tuned direct DFlash at both thresholds.

The CPU assembly reuses the production vocabulary tensors byte-for-byte and verifies the output against every unchanged decoder tensor in the original weights. [Checkpoint receipts](checkpoint-receipts.json)

The native runner performs a six-prompt GPU smoke for each configuration, then times one full-length request per benchmark with BF16, stock DFlash, exact FP8 hierarchy and relaxed INT4 hierarchy. Both hierarchical pilots run a second time with instrumentation. Before releasing the full run, inspect the pilot's GPU identity, model paths, speed and token replay, along with the independent BF16 first-difference checks in `study/pilot-review.json`. To release a reviewed pilot, write its SHA-256 digest to `study/pilot-reviewed.sha256` in the same attempt. The allocation exits after 15 minutes if it has no matching review.

Every full hierarchy configuration receives a separate instrumented replay. An output-token mismatch stops the sweep. Only uninstrumented requests contribute end-to-end throughput and wall time. The saved summary contains the four benchmarks and the pooled result, paired time and token-rate intervals against stock, same-threshold direct DFlash and BF16, mean synchronized round time, proposal-weighted BF16 argmax agreement and tokens committed per final BF16 check. Task quality on code requires the separate execution grader.

## Reconstructing the measured source

Use a clean checkout of the paper at `c054483ec6a420cdef30ebe9794a9cfda552215c`. From that checkout, set `ARTIFACT` to the absolute path of this directory and run:

```bash
git apply --unidiff-zero "$ARTIFACT/paper-engine.patch"
cp "$ARTIFACT"/standard_middle{.py,_head.py,.sbatch} tools/engaging/
cp "$ARTIFACT/../offline_hub.py" tools/engaging/standard_offline_hub.py
git add config.py sglang_engine sglang_plugin tools/engaging
git write-tree
```

The tree hash for this run is `cabc040a06d7d1acfd418f15967132599f27a321`. The patch registers FP8 for the middle model and records synchronized round timings during instrumented runs. The remainder of the native paper engine is unchanged. The submitted archive includes the launcher, preparation code and offline model revision resolver.

On Engaging, preparation job `31198977` created the verified W8 combinations. L40S job `31199498` uses the locked Standard manifest (`e68e4977b32fbbe382eb0dca34c999e6138664a22a7f5b94fcb3b90b6d3b27ed`). Each Slurm allocation attempt writes to its own directory so a restart cannot mix different physical cards.

The full Standard sweep transferred to a single L40S in the team Modal workspace after its checkpoint and pilot checks passed. [Modal run, reproducibility and preserved Engaging results](modal/README.md)
