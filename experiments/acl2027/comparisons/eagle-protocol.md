# EAGLE-3 transfer study

The comparison uses the released naver-ai/EAGLE3-Qwen3-8B drafter, a BF16 Qwen3-8B final target, greedy decoding, one request at a time, and the same 464 Standard prompts. All EAGLE arms and a fresh exact DFlash-based STEVE control share one physical L40S (worker 1). The DLoop study runs separately on worker 2.

## Selection and controls

Select the configuration with the least total generation time on 32 disjoint calibration prompts (16 GSM8K, 16 HumanEval). Candidates are chains (steps, width, token budget = 3, 1, 4 and 6, 1, 7) and trees (5, 4, 16 and 8, 10, 60). Exclude a setting only for incompatibility or failed correctness checks. Run 12 edge cases and a pilot with one item per Standard task. Check weights, resolved settings, token counts, stopping, request isolation and common prefixes against independent DFlash/BF16 and replica references. Use the winning BF16 configuration unchanged for the NVFP4 and hierarchical variants. Preserve the stock overlap schedule for direct methods. The hierarchy needs synchronous scheduling to keep tentative tokens private.

## Transfer

The primary test compares the same EAGLE-3 drafter directly on BF16 and inside exact STEVE with a 32-position BF16 verification window. Also measure standalone NVFP4 verification, one-nat STEVE with a 64-position window and the existing exact DFlash-based STEVE policy. The relaxed result changes the output rule. A standalone quantized final verifier changes the target.

For STEVE, initialize the replica from BF16 prompt keys and values. Build the buffer with EAGLE-3 and the NVFP4 replica. Allow room for the final inner round. After a BF16 correction, re-extend the corrected token in EAGLE's shifted cache. In untimed tests, reconstruct every emitted token from recorded BF16 decisions, force early and later corrections on duplicate prompts, compare next-token predictions with separate prefills, and recompute draft state from an earlier prefix. Exclude these diagnostics from timed runs. Report aggregate completion time, throughput, tokens committed per final check, and task pass counts. Bootstrap paired prompts within each task.

## Follow-up after the first 500 BF16 checks

The first 500 checks in the 32-position exact arm averaged 25.0 candidates and 16.7 committed tokens. Test the paper's existing early verification rule unchanged, using the same 60-node EAGLE-3 tree. Set K to 48, accumulate max(0, 1 − gap / 0.5) on the accepted replica path, and check as soon as risk reaches 0.5 after at least eight proposals. Also check on stop, generation limit or default buffer boundary. The protocol changes both the cap and the termination rule relative to the original exact arm. Treat this as an exploratory policy comparison on the same prompts. The new pilot must validate the tree path, risk, forced corrections and fresh prefixes. No further tuning on these prompts.
