# STEVE comparisons

- [Qwen3 scaling](scaling/RESULTS.md) on one RTX PRO 6000. At one nat the completion speed relative to matched DFlash rises from 0.86× at 4B to 1.81× at 32B.
- [DLoop with DDTree](ddtree/RESULTS.md) on one L40S. The tree saves 34% of BF16 checks and improves completion speed by 2.6% in Transformers. Exact STEVE in SGLang runs 1.55× as fast as the reference tree.
- [Tuned linear DLoop](loop-sweep/RESULTS.md) on two L40S cards. Exact STEVE is 1.33× as fast as the port in SGLang.

[Verify the measurements and stage the two new GPU experiments](reproduce-studies.md)

## Does STEVE transfer to an autoregressive drafter?

**The two-stage design works with EAGLE-3. Its timing advantage depends on the workload.** At zero slack with a 32-position buffer, STEVE reduced BF16 verification calls by 68.3% and sped up all three graded tasks. Chat took 87.96 seconds longer, outweighing the 27.96 seconds saved on math and code. Applying the existing early verification rule with a cap of 48 brought the overall completion rate to 1.01× [0.98, 1.04] relative to direct EAGLE-3. The fastest exact configuration in the study used DFlash inside STEVE.

![Completion speed by task](eagle-preview.png)

[Calibrated linear DLoop](loop-sweep/RESULTS.md) · [DLoop and verifier results](controls.md) · [DLoop gate audit](controls.md#checking-the-baseline) · [GPU reproduction guide](../eagle_transfer/README.md)

## Recompute the statistics on CPU

With Python 3.12 and NumPy, run the following from this directory.

```sh
python reproduce.py analysis replication
python gate_audit.py
python fig_transfer.py .
```

The first command compares regenerated task summaries, paired intervals, EAGLE-3 time and output accounting, and the offline verifier analysis with the saved CSVs. The second shows gate counts and sensitivity on fixed histories. The last regenerates the TikZ source. All commands work without model weights. The input tables include grades, token counts, timings, and numeric equality groups. In `output_groups.csv`, methods have the same group within a prompt if and only if they produced identical token sequences. Group numbers have no meaning across prompts.

The data omit benchmark text, generated programs, decoded responses, private worker identifiers and account information. Grades and equality groups were computed before export. Verifying these from scratch requires fresh generation and grading. The [greedy and sampling protocol](protocol.md) and [EAGLE-3 design](eagle-protocol.md) describe the comparisons.

## Same-card comparison

We timed each decoder once on the same L40S with Qwen3-8B, one request at a time, greedy decoding, thinking disabled and a 1,024-token prompt-plus-response limit. The 464 Standard prompts comprise 128 each from GSM8K, HumanEval and MBPP, plus 80 ungraded chat prompts. Speedup divides total direct EAGLE-3 generation time by total method time, including prefill. The 95% intervals use 5,000 paired prompt resamples within tasks and quantify variability across prompts. Each timing comes from one run.

| Method | Time (s) | Tokens/s | Speedup vs direct BF16 EAGLE-3 | Checks | Tokens/check | Passes / 384 | Greedy matches / 464 |
|:--|--:|--:|--:|--:|--:|--:|--:|
| Direct EAGLE-3, BF16 | 538.53 | 144.48 | 1.00× | 13,621 | 5.68 | 308 | 304 |
| STEVE with EAGLE-3, exact, K = 32 | 598.53 | 128.66 | 0.90× [0.86, 0.94] | 4,315 | 17.74 | 305 | 307 |
| STEVE with EAGLE-3, exact, early, K = 48 | 533.79 | 144.26 | 1.01× [0.98, 1.04] | 4,368 | 17.52 | 305 | 307 |
| STEVE with EAGLE-3, one nat, K = 64 | 417.86 | 188.29 | 1.29× [1.24, 1.34] | 1,711 | 45.71 | 303 | 229 |
| STEVE with DFlash, exact, early, K = 48 | 389.11 | 197.90 | 1.38× [1.33, 1.45] | 4,456 | 17.18 | 305 | 307 |
| Direct EAGLE-3, NVFP4 final verifier | 318.61 | 245.78 | 1.69× [1.66, 1.73] | 13,498 | 5.77 | 314 | 151 |

Each check is a final-verifier decode pass. Tokens/check includes corrections and excludes the prefill token. The final column compares the full token sequence against an independent archived BF16 greedy run. Exact verification follows the argmax of the BF16 pass in that run. Execution shape can affect floating-point choices.

## Where the time went

| Workload | Exact, K = 32 | Exact, early, K = 48 | One nat, K = 64 |
|:--|--:|--:|--:|
| GSM8K | 1.11× [1.09, 1.14] | 1.16× [1.14, 1.19] | 1.43× [1.40, 1.47] |
| HumanEval | 1.10× [1.05, 1.15] | 1.13× [1.09, 1.18] | 1.32× [1.25, 1.39] |
| MBPP | 1.17× [1.11, 1.22] | 1.21× [1.15, 1.27] | 1.33× [1.25, 1.41] |
| All graded | 1.12× [1.10, 1.14] | 1.16× [1.14, 1.19] | 1.39× [1.36, 1.42] |
| Chat | 0.76× [0.72, 0.81] | 0.90× [0.86, 0.94] | 1.21× [1.13, 1.29] |
| All prompts | 0.90× [0.86, 0.94] | 1.01× [0.98, 1.04] | 1.29× [1.24, 1.34] |

The fixed-buffer method finished sooner on 345 of 464 prompts. The 80 chat prompts accounted for 51% of direct generation time. Chat took 276.68 seconds with direct EAGLE-3 and 364.64 seconds with fixed buffering, even though the buffered run generated 359 fewer chat tokens. This explains why counting wins or averaging task speedups gives a different impression from full-suite time.

Early checks saved 36.84 seconds on the graded prompts relative to direct EAGLE-3 and added 32.09 seconds on chat. The exploratory early policy increased the cap to 48 and triggered a check when accumulated replica uncertainty reached 0.5 after at least eight candidates. It achieved 1.12× [1.10, 1.14] relative to the fixed cap. The policy changes both the cap and when the buffer is closed. In the diagnostic pilots it reduced replica rounds from 681 to 573 while increasing BF16 checks from 123 to 137. This illustrates how a policy can save work even when it checks more often.

The exact EAGLE-3 implementation matched the exact DFlash-based STEVE output on 464/464 prompts with fixed buffering and 464/464 with early checks. Both EAGLE-3 policies generated the same 77,004 tokens, so their 64.74-second time difference reflects execution cost on identical outputs. With the same early policy, DFlash-based STEVE finished 1.37× as fast as EAGLE-3-based STEVE. The DFlash implementation pipelines work, while the EAGLE-3 adapter uses synchronous rounds. Direct EAGLE-3 retains native scheduling overlap. These timings apply to the implementations tested here.

One nat of slack and a cap of 64 improved completion speed on all four tasks relative to exact direct EAGLE-3. The difference in graded pass rate was -1.30 [-3.65, +0.78] percentage points. The comparison changes the acceptance rule. A direct EAGLE-3 variant with matched slack was outside this experiment. Standalone NVFP4 was fastest and used a quantized final verifier.

**Figure caption.** Completion speedup of STEVE with EAGLE-3 over direct EAGLE-3 with BF16 verification on Qwen3-8B. The fixed and early policies use exact verification. The third policy allows one nat of slack. Whiskers show paired 95% bootstrap intervals. The dashed line marks parity and the overall ratio uses summed generation times.

## Integration and checks

The [released EAGLE-3 drafter](https://huggingface.co/naver-ai/EAGLE3-Qwen3-8B/tree/c97616087f502097fbe7db7db5d3f3c854d350cd) runs without retraining. The replica checks its tree and supplies the features for the next draft. The adapter buffers the selected path, uses the existing BF16 verifier and repairs the last shifted EAGLE cache entry after a correction. It retains EAGLE-3's own 32,000-entry output head. This implementation covers single-request greedy decoding on the pinned Qwen3-8B checkpoint.

Four candidate configurations ran on 32 disjoint calibration prompts. The winning tree used eight steps, top-k ten and 60 nodes. It completed calibration in 23.59 seconds, ahead of the 16-node tree at 26.89 seconds and the two chains at 29.04 and 35.52 seconds. We held the winning tree fixed across EAGLE-3 arms. The first pilots exposed compatibility issues with the planning stream, packed output weights and speculative workspace. All timed EAGLE arms disable the separate planning stream. The additional internal capacity leaves the same generation budget for every method.

The three hierarchical pilots reconstructed 5,486 emitted decode tokens from BF16 decisions. All 168 independent draft-cache rebuilds agreed on hidden states, top-k indices and probabilities. Separate tests forced corrections at the first and third positions and compared the next prediction with a fresh prefill. The pilots also covered stopping, truncation, duplicate prompts and early-check thresholds. All six timed arms reproduced their four pilot outputs. The grading harness ran generated programs in isolated network-disabled containers.

## Further comparisons

The main evidence for a matched exact speedup comes from DFlash-based STEVE. Its same-card speedups were 1.38× [1.33, 1.45] over direct EAGLE-3 here and 1.33× [1.30, 1.36] over linear DLoop on a separate card. The [verifier study](controls.md) also shows why the choice of baseline matters. At temperature one, STEVE ran 1.08× as fast as standalone INT8, while INT8 achieved much lower forward KL.

[Design](eagle-protocol.md) · [Calibration](analysis/e/selection.csv) · [Pilot checks](analysis/e/pilot_audit.csv) · [Measurements](analysis/e/arms.csv) · [Paired intervals](analysis/e/paired.csv) · [Task totals](analysis/e/task_accounting.csv) · [TikZ](fig-eagle-transfer.tex) · [Figure](eagle-preview.pdf)
