# TinyML technical report · hierarchical speculative decoding

The current system runs three models in one SGLang server. DFlash proposes tokens, a 4-bit Qwen3 replica checks short blocks, and the BF16 target checks a longer buffer. Exact verification accepts the target’s local greedy choice. Relaxed verification can accept a proposal up to one nat below it, with special handling for stop tokens. The hardware comparisons use real model calls at batch one. The serving experiments also measure simultaneous and staggered requests with up to eight active lanes. The repository history and the proposal’s original experiments are described later.

**The RTX A6000 prediction held.** On the same 128 GSM8K and 128 HumanEval problems, the rebuilt q276 hierarchy achieved **1.11× exact and 1.34× relaxed token throughput** over matched direct DFlash. Times to finish the panel improved **1.13×** (95% paired interval 1.09–1.16) and **1.33×** (1.28–1.40). The corresponding L40S completion-time gains were **1.15×** (1.11–1.19) and **1.41×** (1.37–1.46). The headline uses one complete allocation per GPU. Repeats on other physical cards reproduced the outputs and the speedup. Math accounts for most of the advantage. Exact HumanEval completion speed was 0.99× on A6000 and 1.05× on L40S, with both intervals spanning parity.

**An INT8 draft-side vocabulary projection and early BF16 verification improved the L40S result.** On 256 fresh problems, it finished **1.301× faster** (paired 95% interval 1.267–1.336) than direct DFlash with its own W8 projection and scheduler selected on separate development data. The fixed-width W8 hierarchy reached 1.242× exact and 1.487× relaxed in the same allocation. Early verification reproduced all 256 fixed-width exact outputs. On another 671 disjoint tasks, fixed-width W8 reached **1.216× exact** (1.187–1.243) and **1.449× relaxed** (1.415–1.482) against matched W8 direct. On the initial 256, the exact hierarchy passed 120/128 math and 90/128 code versus 122 and 92 for optimized direct. The relaxed scores were 120 and 95 versus 118 and 94.

**Quantizing the learned DFlash body improved it further.** The fixed-buffer hierarchy with an INT4 learned drafter and W8 vocabulary projection reached 1.317× exact and 1.606× relaxed on 256 fresh L40S questions versus direct DFlash with its independently selected INT8 learned drafter and W8 projection. Both hierarchical modes produced the same 256 token sequences as their respective BF16-body controls. [Matched body experiment](#results-from-the-latest-confirmations)

**The H200 reversed the result.** On the same 256 original problems, direct DFlash finished in 50.6 seconds exact and 48.0 seconds relaxed. The hierarchy took 80.2 and 62.0 seconds. DFlash attached to the 4-bit replica took 52.9 seconds with the BF16 verifier removed. On L40S and A6000 that same path produced 2.03× and 1.88× the direct DFlash token rate. On A100 the exact hierarchy reached **0.87×** (0.85–0.90) and relaxed reached **1.03×** (1.01–1.06). Relaxed math reached 1.09× while code reached 0.88×. These two HBM GPUs locate the performance crossover.

**The proposal’s strict exactness target was missed.** On the A6000, exact hierarchy reproduced 182/256 entire BF16 token sequences. Stock exact DFlash reproduced 188/256. On the same original panel, 10 of the exact hierarchy’s 38,095 generated tokens exceeded the prespecified 0.25-nat tolerance under independent full-sequence BF16 replay. Eight of those 10 came within tolerance under another BF16 execution shape. A traced rerun showed the live BF16 verifier itself supplying one of the two persistent choices. On the other case it supplied the independent reference token. On the original L40S panel, stronger HumanEval+ tests passed 85/127 for BF16, 84 for the exact hierarchy and 81 for relaxed hierarchy. Speed gains and exact reproduction of a separately executed BF16 target are different claims.


**What the audit changed.** The upstream worker could advance past the final token budget. Its direct and hierarchical relaxed paths handled stop tokens differently. The old replay could join the wrong request or count a rejected token as surviving, and server counters could overstate inner acceptance. The Engaging runs use patched decoders, recorded request IDs, a rebuilt checkpoint with all 276 calibration IDs, separate warm-up, and isolated grading of the actual timed outputs. Historical throughput and the proposal’s latency and quality targets need separate readings. [Audit of the original repository](#audit-of-the-original-repository)

**Where to spend the next GPU hour.** Confirm shared BF16 prefill on real tasks. On 32 controlled 4,096-token cold prompts it moved the hierarchy from 0.71× to 1.09× direct DFlash. For shorter single-user tasks, compare the W8 early-check hierarchy with optimized W8 direct. The fixed-backlog experiment compares native direct concurrency 1, 2, 4 and 8 against this batch-one result. Batch-invariant kernels test whether strict sequence identity can improve. The A100 and H200 results rule out using the A6000/L40S speed ratios as a universal estimate. The full fresh trace and native W4-head tests give little reason to spend another allocation on naive suffix reuse or a narrower vocabulary projection at W4. [Open research questions](#open-research-questions) · [Validation JSON](validation.json) (the raw evidence tarball and full per-task `engaging-results.json` dump were excluded from git due to size and privacy)

## Four-model evaluation on L40S

This experiment tests whether hierarchical speculative decoding transfers across model families. We evaluated Qwen3-4B, Qwen3-8B, Llama 3.1 8B and Gemma 4 12B at batch size 1 on NVIDIA L40S. Each timed comparison used the same prompts and a single physical GPU for its DFlash and hierarchy runs.

### Original exact-verification comparison

The original experiment used a 48-token hierarchy buffer and 1,563 paired prompts per model (1,319 GSM8K, 164 HumanEval and 80 first-turn MT-Bench prompts). Overall completion-time speedups versus plain DFlash were 0.74× for Qwen3-4B, 1.05× for Qwen3-8B, 0.99× for Llama and 0.87× for Gemma. All four models accepted more draft tokens per BF16 check across all three benchmarks, and all four took longer on chat. On the common 1,255-prompt subset excluding known calibration overlap, the Qwen3-8B overall estimate was 1.03× (paired 95% CI 0.99–1.07). [Full-split table](../four-model-l40s/experiment-1-table.tex) · [Qwen3-4B](../four-model-l40s/fourmodel-full-v1-qwen3-4b-summary.json) · [Qwen3-8B](../four-model-l40s/fourmodel-full-v1-qwen3-8b-summary.json) · [Llama](../four-model-l40s/fourmodel-full-v1-llama31-8b-summary.json) · [Gemma](../four-model-l40s/fourmodel-full-v1-gemma4-12b-summary.json)

### Tuned comparison on the Standard panel

The follow-up used the paper suite’s 464-prompt Standard panel, with 128 prompts each from GSM8K, HumanEval and MBPP and 80 first-turn MT-Bench prompts. The tuned hierarchy uses an INT4 DFlash drafter, a W8 replica vocabulary projection and shared BF16 prefill. Exact hierarchy uses a 48-token buffer with early verification. Relaxed hierarchy uses a 64-token buffer and one nat of slack. Llama retains its trained 10-token DFlash block size, and Gemma uses the Triton extend path for final verification. The Qwen3-8B row uses the team’s existing q276 Standard run on the identical manifest. The three transferred models in the main table use the original 32-sequence GPTQ replicas. Their matched q276 results are reported separately below. The full-split and Standard panels have different task mixes, so cross-panel changes combine differences in data and engine settings.

Each table cell gives **completion-time speedup / acceptance length**. Speedup divides total baseline time by total method time. Acceptance length counts accepted draft tokens per BF16 verifier call and excludes correction and bonus tokens. Overall acceptance length pools counts across benchmarks. Exact uses stock DFlash with a BF16 target, and relaxed uses tuned DFlash with the same one-nat slack. [Grouped LaTeX table](../four-model-l40s/experiment-1-tuned-table.tex)

![Four-model L40S speedup and acceptance length under exact and relaxed verification](../four-model-l40s/experiment-1-tuned-table.png)

**How Overall is calculated.** Both values pool all 464 prompts.

- **Speedup** divides the sum of DFlash completion times by the sum of hierarchy completion times for the same prompts. Exact Llama took 372.78 seconds in total, compared with 499.11 seconds for stock DFlash, giving 499.11 ÷ 372.78 = **1.34×**. Benchmarks that account for more of the elapsed time have more influence on the overall ratio.
- **Acceptance length (τ)** divides the total number of accepted draft tokens by the total number of BF16 verifier checks for each method. Exact Llama accepted 65,931 draft tokens across 4,640 checks, giving 65,931 ÷ 4,640 = **14.21**. Benchmarks with more verifier checks have more influence on the overall acceptance length. [Llama run report](../four-model-l40s/fourmodel-tuned-v1-llama31-8b-summary.json)

**Exact verification**

| Model | Method | GSM8K | HumanEval | MBPP | MT-Bench | Overall |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-4B | Stock DFlash | 1.00× / 4.45 | 1.00× / 5.18 | 1.00× / 4.50 | 1.00× / 2.26 | 1.00× / 3.15 |
|  | Hierarchy | 1.24× / 23.11 | 1.09× / 22.88 | 1.10× / 20.66 | 0.88× / 10.29 | 0.98× / 14.42 |
| Qwen3-8B | Stock DFlash | 1.00× / 4.70 | 1.00× / 5.90 | 1.00× / 5.01 | 1.00× / 2.22 | 1.00× / 3.34 |
|  | Hierarchy | 1.62× / 24.16 | 1.39× / 23.62 | 1.56× / 22.82 | 1.33× / 12.00 | **1.42×** / 16.83 |
| Llama 3.1 8B | Stock DFlash | 1.00× / 3.13 | 1.00× / 2.85 | 1.00× / 2.58 | 1.00× / 2.80 | 1.00× / 2.90 |
|  | Hierarchy | 1.49× / 16.92 | 1.56× / 17.71 | 1.48× / 14.63 | 1.19× / 12.20 | **1.34×** / 14.21 |
| Gemma 4 12B | Stock DFlash | 1.00× / 4.99 | 1.00× / 5.54 | 1.00× / 5.06 | 1.00× / 2.11 | 1.00× / 3.31 |
|  | Hierarchy | 1.38× / 27.90 | 1.17× / 23.89 | 1.30× / 23.16 | 0.81× / 11.09 | 0.96× / 16.80 |

**Relaxed verification (δ=1)**

| Model | Method | GSM8K | HumanEval | MBPP | MT-Bench | Overall |
|---|---|---:|---:|---:|---:|---:|
| Qwen3-4B | Tuned DFlash | 1.00× / 4.91 | 1.00× / 5.34 | 1.00× / 4.60 | 1.00× / 2.54 | 1.00× / 3.46 |
|  | Hierarchy | 1.38× / 48.56 | 1.16× / 33.34 | 1.08× / 26.71 | 0.90× / 29.66 | 1.03× / 34.46 |
| Qwen3-8B | Tuned DFlash | 1.00× / 5.48 | 1.00× / 6.08 | 1.00× / 5.26 | 1.00× / 2.58 | 1.00× / 3.80 |
|  | Hierarchy | 1.74× / 52.43 | 1.54× / 37.22 | 1.59× / 31.39 | 1.68× / 46.64 | **1.68×** / 45.74 |
| Llama 3.1 8B | Tuned DFlash | 1.00× / 3.80 | 1.00× / 3.23 | 1.00× / 3.01 | 1.00× / 3.33 | 1.00× / 3.45 |
|  | Hierarchy | 1.96× / 49.53 | 1.85× / 35.53 | 1.87× / 28.70 | 1.66× / 47.44 | **1.80×** / 44.33 |
| Gemma 4 12B | Tuned DFlash | 1.00× / 5.41 | 1.00× / 5.80 | 1.00× / 5.20 | 1.00× / 2.30 | 1.00× / 3.55 |
|  | Hierarchy | 1.47× / 52.85 | 1.27× / 37.82 | 1.41× / 33.71 | 0.76× / 25.95 | 0.94× / 34.91 |

The clearest overall gains were on Qwen3-8B and Llama. Exact hierarchy reached 1.42× (paired 95% CI 1.38–1.46) and 1.34× (1.29–1.39) versus stock DFlash, respectively. Against tuned exact DFlash those ratios were 1.32× and 1.24×. Relaxed hierarchy reached 1.68× (1.62–1.73) and 1.80× (1.71–1.89) versus tuned relaxed DFlash. Llama improved exact chat to 1.19× stock DFlash. Qwen3-4B and Gemma improved exact GSM8K to 1.24× and 1.38× respectively, while both remained near or below parity overall. Every timed hierarchy output was reproduced by its corresponding trace pass on all 464 prompts for all four models and both policies.

![Four-model completion-time speed and hierarchy acceptance length](../../poster/exp1_four_models/fig_l40s_four_model.png)

*Overall completion-time speedup and hierarchy acceptance length on L40S at batch size 1 on the 464-prompt Standard panel. Exact hierarchy uses stock exact DFlash as its baseline. Relaxed hierarchy uses tuned relaxed DFlash at the same one-nat threshold. Error bars show paired 95% intervals.*

![Exact and relaxed hierarchy speedup by benchmark across four models](../../poster/exp1_four_models/fig_l40s_speedup_by_benchmark.png)

*Completion-time speedup on L40S at batch size 1 on the 464-prompt Standard panel, with paired 95% intervals. The exact panel uses stock exact DFlash. The relaxed panel uses tuned relaxed DFlash at the same one-nat threshold.* [Vector figures and plotting data](../../poster/exp1_four_models/) · [Qwen3-4B](../four-model-l40s/fourmodel-tuned-v1-qwen3-4b-summary.json) · [Qwen3-8B](../four-model-l40s/fourmodel-tuned-v1-qwen3-8b-main-summary.json) · [Llama](../four-model-l40s/fourmodel-tuned-v1-llama31-8b-summary.json) · [Gemma](../four-model-l40s/fourmodel-tuned-v1-gemma4-12b-summary.json)

### Matched-calibration follow-up on L40S

We measured the original 32-sequence GPTQ middle replica and an NVFP4A16 GPTQ replica calibrated on the team's 276 prompts. Each target generated its own BF16 calibration sequences. For each model, we measured both replicas and the DFlash controls on one L40S, using the 464-prompt Standard panel and batch size 1. The calibration sets differ in both size and prompt mix.

| Model | Exact vs. stock DFlash | Exact vs. tuned DFlash | Relaxed vs. tuned DFlash at δ = 1 |
|---|---:|---:|---:|
| Qwen3-4B | 0.99× → 1.07× | 0.92× → 1.00× | 1.02× → 1.15× |
| Llama 3.1 8B | 1.33× → 1.40× | 1.24× → 1.30× | 1.79× → 1.85× |
| Gemma 4 12B | 0.97× → 1.03× | 0.93× → 0.98× | 0.95× → 1.02× |

Each cell shows the 32-sequence result followed by the 276-sequence result. All four trace passes per model reproduced the corresponding timed outputs on 464 of 464 requests. The team’s original Qwen3-8B reference already used q276. All three models finished faster with q276 under both policies in the point estimates. Gemma improved by 5.8% in exact completion-time speed and 7.0% under relaxed verification versus its 32-sequence replica. Against DFlash its overall intervals still included parity, and chat remained slower at 0.87× exact and 0.84× relaxed. [Qwen3-4B](../four-model-l40s/matched-calibration-qwen3-4b-summary.json) · [Llama](../four-model-l40s/matched-calibration-llama31-8b-summary.json) · [Gemma](../four-model-l40s/matched-calibration-gemma4-12b-summary.json)

### Why Gemma speeds up math and slows down chat

We profiled 16 GSM8K and 16 first-turn MT-Bench prompts sampled from the Standard panel at batch size 1 on one L40S. With exact verification, the tuned hierarchy achieved 1.34× completion-time speedup on GSM8K (paired 95% CI 1.24–1.49) and 0.80× on MT-Bench (0.73–0.95), relative to stock DFlash. These timings came from uninstrumented runs. Each instrumented pass reproduced all 32 token sequences from its own timing pass. [Phase profile and raw artifact locations](../four-model-l40s/gemma-l40s-phase-profile-v1-summary.json)

| Benchmark | Method | Draft forward | Middle verify | BF16 verify | Other decode | Total decode |
|---|---|---:|---:|---:|---:|---:|
| GSM8K | Stock DFlash | 1.04 | — | 7.87 | 0.31 | 9.22 |
| GSM8K | Tuned hierarchy | 0.35 | 4.01 | 1.77 | 0.67 | 6.80 |
| MT-Bench | Stock DFlash | 1.71 | — | 13.04 | 0.51 | 15.25 |
| MT-Bench | Tuned hierarchy | 1.03 | 12.09 | 3.64 | 1.91 | 18.67 |

![Gemma decode phase timing on GSM8K and MT-Bench](../../poster/exp1_four_models/fig_gemma_decode_phases.png)

*Gemma 4 12B decode time in milliseconds per generated token from synchronized replays on L40S at batch size 1 (16 prompts per benchmark). The phases exclude prompt prefill and include synchronization overhead. All phase values are pooled across prompts within each benchmark.*

The hierarchy spent less time per token in final BF16 verification on both tasks. On GSM8K, the 4-bit middle verifier cost 4.01 ms per token, leaving room for a net gain. On MT-Bench, the middle verifier cost 12.09 ms per token, exceeding the 9.40 ms per token saved in final verification. The middle verifier ran about 2.9× as often per generated token on chat as on math, while its time per call was similar (19.4 vs. 18.6 ms). The hierarchy generated 2.1% more tokens on chat, and its token rate was still 0.82× stock DFlash. These measurements describe the sampled exact-verification setup.

### Llama with concurrent requests

We ran Llama 3.1 8B at batch sizes 1, 2, 4 and 8 on one L40S using the 256-prompt Standard batch subset, with 64 prompts each from GSM8K, HumanEval, MBPP and first-turn MT-Bench. Each hierarchy was paired with tuned DFlash at the same batch size and verification threshold. The fixed-round batch runner was used at all four sizes. It uses three inner rounds with a 48-token buffer in exact mode and four rounds with a 64-token buffer at one nat of slack. All eight traced hierarchy settings reached the intended concurrency and reproduced all 256 timed token sequences. [Paired batch report](../four-model-l40s/llama-l40s-batch-v1-summary.json)

| Batch size | Exact speedup (paired 95% CI) | Relaxed speedup (paired 95% CI) | Exact accepted tokens/check, DFlash → hierarchy | Relaxed accepted tokens/check, DFlash → hierarchy |
|---:|---:|---:|---:|---:|
| 1 | 1.02× (0.99–1.05) | 1.29× (1.22–1.35) | 2.87 → 9.03 | 3.46 → 14.45 |
| 2 | 1.06× (1.02–1.10) | 1.29× (1.23–1.37) | 2.81 → 9.01 | 3.40 → 14.47 |
| 4 | 0.99× (0.94–1.04) | 1.31× (1.21–1.41) | 2.85 → 9.01 | 3.40 → 14.39 |
| 8 | 0.89× (0.83–0.93) | 1.06× (0.99–1.14) | 2.82 → 9.12 | 3.40 → 14.49 |

Speedup is the ratio of total batch completion times. Relaxed hierarchy reduced completion time and increased token throughput through batch size 4. At batch size 8, the relaxed interval included parity and exact hierarchy was slower. Acceptance length stayed nearly constant across batch sizes for each policy.

![Llama batch-size scaling on L40S](../four-model-l40s/plots/fig_llama_batch_scaling.png)

*Llama batch completion-time speedup versus tuned DFlash at the same batch size and threshold, and accepted draft tokens per BF16 check. Error bars are 95% intervals from paired resampling of matched prompt batches within each dataset.* [Vector figure](../four-model-l40s/plots/fig_llama_batch_scaling.pdf)

### Llama answer quality on the Standard panel

We scored the saved outputs from the five original batch-size-1 configurations. GSM8K uses numeric exact match, and HumanEval and MBPP use the manifest’s execution tests. The code ran in isolated CPU containers. Each benchmark has 128 prompts. [Paired quality report](../four-model-l40s/llama-l40s-standard-quality-v1.json)

| Method | GSM8K correct | HumanEval passed | MBPP passed |
|---|---:|---:|---:|
| Stock DFlash, exact | 107 | 64 | 75 |
| Tuned DFlash, exact | 107 | 64 | 75 |
| Hierarchy, exact | 108 | 61 | 74 |
| Tuned DFlash, relaxed | 113 | 63 | 72 |
| Hierarchy, relaxed | 111 | 67 | 75 |

Relative to tuned relaxed DFlash, relaxed hierarchy solved two fewer GSM8K problems and passed four more HumanEval and three more MBPP tasks. All three paired 95% intervals included zero. These grades describe the serial Standard run. The batched sweep above measures timing and acceptance on its 256-prompt subset.

### Answer quality with matched q276 calibration

We graded 128 prompts each from GSM8K, HumanEval and MBPP for Qwen3-4B, Llama 3.1 8B and Gemma 4 12B. Each q276 hierarchy and its tuned DFlash control use the same verification threshold and the saved batch-size-1 outputs from the Standard timing runs. The table shows the paired accuracy difference in percentage points (hierarchy minus tuned DFlash). [Qwen3-4B](../four-model-l40s/q276-standard-quality-qwen3-4b.json) · [Llama](../four-model-l40s/q276-standard-quality-llama31-8b.json) · [Gemma](../four-model-l40s/q276-standard-quality-gemma4-12b.json)

| Model | Verification | GSM8K | HumanEval | MBPP |
|---|---|---:|---:|---:|
| Qwen3-4B | Exact | 0.0 | 0.0 | 0.0 |
| Qwen3-4B | Relaxed | −1.6 | +0.8 | −0.8 |
| Llama 3.1 8B | Exact | +0.8 | −2.3 | −0.8 |
| Llama 3.1 8B | Relaxed | −2.3 | +0.8 | −1.6 |
| Gemma 4 12B | Exact | 0.0 | 0.0 | 0.0 |
| Gemma 4 12B | Relaxed | 0.0 | −0.8 | 0.0 |

The largest observed drops were three answers out of 128, on Llama HumanEval in exact mode and Llama GSM8K in relaxed mode. The paired 95% bootstrap intervals include zero in all 18 comparisons. The sample leaves room for losses greater than one percentage point.

### Llama transfer on the Untouched panel

We ran Llama 3.1 8B with its q276 middle replica on one L40S at batch size 1. The team’s 320-prompt Untouched panel includes 128 SVAMP, 128 BigCodeBench, 32 translation and 32 first-turn chat prompts. None appear in q276 calibration. The chat prompts also appear in Standard, so the primary transfer estimate uses the 288 prompts absent from Standard. The hierarchy and tuned DFlash use the same verification threshold within each pair. Each hierarchy trace replay reproduced all 320 outputs from its own timing pass. [Verified benchmark summary](../four-model-l40s/llama-l40s-q276-ood-v1-summary.json)

| Panel | Verification | Completion-time speedup (95% CI) | Token-rate speedup (95% CI) |
|---|---|---:|---:|
| Absent from Standard (288) | Exact | 1.46× (1.42–1.49) | 1.45× (1.42–1.48) |
| Absent from Standard (288) | Relaxed | 1.95× (1.81–2.11) | 1.79× (1.68–1.90) |
| Full Untouched panel (320) | Exact | 1.38× (1.34–1.41) | 1.38× (1.35–1.41) |
| Full Untouched panel (320) | Relaxed | 1.88× (1.78–2.00) | 1.78× (1.69–1.86) |

On the 288-prompt subset, the exact hierarchy also reached 1.57× completion-time speedup versus stock DFlash. Relaxed translation illustrates why we report both metrics. It finished 2.89× sooner and generated tokens 2.01× faster, with about 30% fewer output tokens than tuned DFlash. We did not grade answers on this panel. Across the full panel, the exact and relaxed hierarchies accepted 15.62 and 45.75 draft tokens per BF16 check, respectively.

## Implementation and experimental status · November 28

The L40S SGLang BF16 server, an independent L40S Transformers run, and a real RTX A6000 Transformers run produced identical token IDs on all six smoke prompts (266 tokens). Each L40S SGLang token also matched the independent BF16 scorer at its own history. Slurm jobs `30778371`, `30778052` and `30779322` identify those runs. The rebuilt q276 checkpoint passed the six-method L40S gate in job `30784929`. All 266 exact-hierarchy tokens, including those after two rejections, had zero measured BF16 gap. One prompt chose a different tied token. The largest relaxed-hierarchy gap across 268 tokens was 0.25 nats. The traced and uninstrumented paths passed separately. The sections below audit upstream `767ec70`; the decoder and replay corrections are integrated directly in this repository (the standalone patch file was excluded from git). [Machine-readable validation](validation.json)

| Check | Outcome |
|---|---|
| Decoder and replay | Direct and hierarchical relaxed verification share stop-token protection. Final partial rounds respect the output cap. New traces carry exact token matches, stop mismatches, emitted tokens, and request IDs. Replay checks the recorded decision and refuses ambiguous legacy joins. |
| Local execution | 447 tests passed. The end-to-end synthetic decoder smoke completed 368 cases with zero errors or unsupported cases. All fixes are integrated directly in this repository. |
| Live quantization smoke | On L40S (`30779132`) and H200 (`30778336`), the pinned GPTQ toolchain calibrated a two-layer Qwen model on four sequences and exported packed NVFP4A16 weights. The initial test caught a host compiler path leaking into Apptainer. The corrected jobs select the image compiler and isolate its environment. |
| Full decoder on RTX A6000 | Job `30786825` passed the same traced and fast-path gate. Exact direct and exact hierarchy reached a maximum 0.25-nat gap under BF16 replay. Relaxed direct reached 1.25 nats, the declared 1-nat policy plus 0.25-nat cross-graph tolerance. The relaxed hierarchy reached 0.25. The exact trace continued after three rejections. Independent Transformers replay on A6000 reproduced the 1.25-nat relaxed-direct edge. Both verified hierarchy modes had zero measured gap on those smoke tokens in that replay. The full-panel replay measures how often larger differences arise. |
| Direct DFlash on L40S | Stock DFlash matched all 266 reference tokens. At δ = 1, relaxed DFlash emitted 268 tokens across the same six prompts. Its maximum per-token BF16 gap was 1.00000006 nats. The independent BF16 replay harness also rejected an injected wrong token with a 74.875-nat gap. |
| Calibration recovery | Saved all 276 BF16 generations (25,880 input tokens and 57,244 completion tokens). An export callback received a prompt dictionary where it expected formatted text. Recovering the saved rows and re-encoding the pinned prompts on both Mac and Engaging produced the same SHA-256, `0350ee95…c463a170`. |
| Rebuilt 8B replica | H200 job `30784923` exported all 36 layers. The 252 packed tensors and all 72 fused QKV and gate/up scale groups passed the serving-layout check. The BF16 tensor payload is 16.381 GB and the replica is 6.397 GB. The replica includes 3.473 GB of packed linear weights, 0.434 GB of scales and two BF16 matrices of 1.245 GB each for the input embedding and vocabulary projection. |
| Original prompts | Reconstructed all 256 historical evaluation IDs. The original 276-prompt quantization pool fits the 1,024-token context, as do both evaluation panels. No original packed checkpoint or raw L40S request timing was recovered. |
| Calibration size and domain | The original 1,044-prompt pool contains `mbpp/493`, which needs 1,788 input tokens under the pinned tokenizer. For the 1,024-token experiment, the rebuilt largest checkpoint is explicitly q1043. H200 job `30788884` packed q531-math, q531-code, q786-mixed and q1043 from verified BF16 continuations. Each passed the 36-layer, 252-tensor and 72-scale-group checks. The label of an upstream q1044 still requires its own provenance. |
| Qwen3-4B transfer | The model produced its own 276 calibration continuations (25,880 input and 45,217 generated tokens). On A100, job `30800981` packed all 36 layers and verified 72 fused scale groups. After its six-method smoke, L40S job `30800984` reached **0.975× exact** (0.936–1.011) and **1.189× relaxed** (1.134–1.253) on the original 256 tasks. Relaxed math reached 1.315× and HumanEval 0.913×. The 4B checkpoint stores one tied BF16 input/output vocabulary matrix. The W8 variant retained all 902 original tensors and expanded the checkpoint from 2.822 to 3.211 GB. In the 32-prompt L40S development run, that extra head made the 4B hierarchy 1.100× faster exact (1.075–1.126) and 1.101× faster relaxed than its dense-head parent. This qualified it for a held-out comparison against independently tuned direct DFlash. Exact hierarchy graded 116/128 math and 92/128 code, versus 117 and 91 for direct. Relaxed hierarchy graded 114 and 87 versus 117 and 88 for relaxed direct. Independent L40S 4B replay flagged 15/31,360 BF16, 19/31,339 direct, 14/31,139 exact hierarchy, 2/31,310 relaxed hierarchy. On L4, plain BF16 itself exceeded the 0.25-nat smoke tolerance on HumanEval/126 by scoring 0.75 nats below the native replay argmax. Job `30800986` stopped before timing. The recovery runs independently replay the saved tokens and try batch-invariant kernels under the same tolerance. |
| Fresh confirmation panel | Locked 128 GSM8K and 128 MBPP prompts outside calibration and prior evaluation IDs. Content matching also removed MBPP/248, whose description and solution duplicate calibration task MBPP/704. All 128 official MBPP implementations passed the two-or-more withheld assertions used by their grading wrappers. MBPP is a new code benchmark for this project. |
| Archived fidelity | Recomputed first-disagreement gaps above one nat with the existing numerical tolerance. The counts are 2 for the relaxed 32B hierarchy, 66 for replica+DFlash, and 66 for replica alone. On the archived 32B code grades, the relaxed hierarchy had two wins and two losses versus BF16. The conservative 95% accuracy-difference lower bound is −5.34 percentage points. |

### End-to-end measurements on Engaging

Each speedup compares the hierarchy with direct DFlash under the same rule. Completion-time speedup divides total DFlash time by total hierarchy time on the identical 256 problems. Token rate allows the two methods to produce different lengths. The 95% intervals resample matched prompts within dataset. Each row uses one GPU allocation.

| GPU and panel | Rule | Completion-time speedup (95%) | Token-rate speedup (95%) | Math time | Code time |
|---|---|---:|---:|---:|---:|
| L40S · original | Exact | 1.15× (1.11–1.19) | 1.15× (1.12–1.19) | 1.19× | 1.05× |
| L40S · original | Relaxed | 1.41× (1.37–1.46) | 1.41× (1.37–1.43) | 1.49× | 1.20× |
| RTX A6000 · original | Exact | 1.13× (1.09–1.16) | 1.11× (1.08–1.15) | 1.17× | 0.99× |
| RTX A6000 · original | Relaxed | 1.33× (1.28–1.40) | 1.34× (1.30–1.37) | 1.44× | 1.06× |
| H200 · original | Exact | 0.63× (0.60–0.66) | 0.62× (0.59–0.65) | 0.66× | 0.56× |
| H200 · original | Relaxed | 0.78× (0.73–0.82) | 0.77× (0.73–0.81) | 0.83× | 0.64× |
| A100 SXM4 · original | Exact | 0.87× (0.85–0.90) | 0.87× (0.85–0.90) | 0.91× | 0.77× |
| A100 SXM4 · original | Relaxed | 1.03× (1.01–1.06) | 1.05× (1.03–1.07) | 1.09× | 0.88× |
| A100 PCIe · original | Exact | 0.89× (0.86–0.91) | 0.88× (0.86–0.91) | 0.93× | 0.77× |
| A100 PCIe · original | Relaxed | 1.03× (1.01–1.06) | 1.05× (1.03–1.07) | 1.10× | 0.87× |
| B200 · original | Exact | 0.53× (0.51–0.54) | 0.52× (0.51–0.54) | 0.54× | 0.48× |
| B200 · original | Relaxed | 0.64× (0.62–0.65) | 0.64× (0.62–0.65) | 0.67× | 0.54× |
| L40S · fresh | Exact | 1.17× (1.14–1.21) | 1.16× (1.13–1.20) | 1.20× | 1.07× |
| L40S · fresh | Relaxed | 1.40× (1.35–1.44) | 1.41× (1.37–1.44) | 1.46× | 1.17× |

![Paired completion-time improvements by GPU and domain](completion-speedups.png)

The original panel contains 128 GSM8K and 128 HumanEval tasks. The fresh panel pairs 128 new GSM8K tasks with 128 MBPP tasks.

| GPU and panel | Test set | BF16 | DFlash | Relaxed DFlash | Replica + DFlash | Exact hierarchy | Relaxed hierarchy |
|---|---|---:|---:|---:|---:|---:|---:|
| L40S · original | gsm8k | 118/128 | 118/128 | 118/128 | 119/128 | 119/128 | 121/128 |
| L40S · original | humaneval | 98/128 | 97/128 | 96/128 | 96/128 | 97/128 | 94/128 |
| RTX A6000 · original | gsm8k | 117/128 | 117/128 | 118/128 | 117/128 | 118/128 | 119/128 |
| RTX A6000 · original | humaneval | 96/128 | 96/128 | 96/128 | 96/128 | 95/128 | 95/128 |
| H200 · original | gsm8k | 117/128 | 117/128 | 118/128 | 119/128 | 119/128 | 121/128 |
| H200 · original | humaneval | 98/128 | 98/128 | 95/128 | 93/128 | 98/128 | 93/128 |
| A100 SXM4 · original | gsm8k | 120/128 | 120/128 | 118/128 | 117/128 | 117/128 | 120/128 |
| A100 SXM4 · original | humaneval | 97/128 | 97/128 | 93/128 | 94/128 | 97/128 | 95/128 |
| A100 PCIe · original | gsm8k | 120/128 | 120/128 | 118/128 | 117/128 | 117/128 | 120/128 |
| A100 PCIe · original | humaneval | 97/128 | 97/128 | 93/128 | 94/128 | 97/128 | 95/128 |
| B200 · original | gsm8k | 118/128 | 119/128 | 119/128 | 119/128 | 120/128 | 120/128 |
| B200 · original | humaneval | 96/128 | 97/128 | 94/128 | 94/128 | 98/128 | 93/128 |
| L40S · fresh | gsm8k | 121/128 | 122/128 | 119/128 | 121/128 | 120/128 | 120/128 |
| L40S · fresh | mbpp | 91/128 | 92/128 | 94/128 | 90/128 | 90/128 | 95/128 |

Task grades use the exact generated text from timing. The conservative lower confidence bound for an accuracy difference is recorded in the excluded paired results JSON alongside wins and losses.

### Measured projection costs on Engaging

![FP4 speedup by GPU and projection width](projection-speedups.png)

These are on-device measurements of the two Qwen3-8B MLP projections. At each width, the benchmark alternates BF16 and Marlin, uses eight distinct weight allocations, and takes the median of six graph timings. An independent numerical check compares Marlin with an FP4 matrix decoded explicitly. Width 16 corresponds to a DFlash verification block. At widths 48 and 64, the hierarchy uses BF16 for its outer verification.

| GPU | Rows | Gate/up BF16 ÷ Marlin | Down BF16 ÷ Marlin | Both BF16 (ms) | Both Marlin (ms) |
|---|---:|---:|---:|---:|---:|
| NVIDIA L40S | 1 | 3.42× | 3.31× | 0.409 | 0.121 |
| NVIDIA L40S | 16 | 3.60× | 3.73× | 0.446 | 0.122 |
| NVIDIA L40S | 48 | 3.88× | 2.79× | 0.484 | 0.141 |
| NVIDIA L40S | 64 | 3.80× | 2.54× | 0.486 | 0.149 |
| NVIDIA RTX A6000 | 1 | 3.41× | 3.63× | 0.455 | 0.131 |
| NVIDIA RTX A6000 | 16 | 3.29× | 3.57× | 0.456 | 0.135 |
| NVIDIA RTX A6000 | 48 | 3.26× | 2.64× | 0.514 | 0.169 |
| NVIDIA RTX A6000 | 64 | 2.80× | 2.10× | 0.511 | 0.201 |
| NVIDIA H200 | 1 | 1.71× | 1.56× | 0.077 | 0.047 |
| NVIDIA H200 | 16 | 1.55× | 1.41× | 0.078 | 0.052 |
| NVIDIA H200 | 48 | 1.29× | 0.84× | 0.081 | 0.075 |
| NVIDIA H200 | 64 | 1.05× | 0.71× | 0.082 | 0.093 |
| NVIDIA A100-SXM4-80GB | 1 | 2.78× | 2.52× | 0.192 | 0.072 |
| NVIDIA A100-SXM4-80GB | 16 | 2.61× | 2.30× | 0.191 | 0.076 |
| NVIDIA A100-SXM4-80GB | 48 | 1.92× | 1.38× | 0.201 | 0.120 |
| NVIDIA A100-SXM4-80GB | 64 | 1.58× | 1.11× | 0.201 | 0.147 |
| NVIDIA A100 80GB PCIe | 1 | 2.96× | 2.57× | 0.200 | 0.071 |
| NVIDIA A100 80GB PCIe | 16 | 2.66× | 2.36× | 0.200 | 0.078 |
| NVIDIA A100 80GB PCIe | 48 | 1.90× | 1.40× | 0.211 | 0.125 |
| NVIDIA A100 80GB PCIe | 64 | 1.53× | 1.12× | 0.211 | 0.156 |

The ratio measures the potential saving in these layers. The draft head, attention, BF16 verification frequency, accepted tokens per verification, and the two prompt passes also contribute to whole-request latency.

The A6000-to-L40S ratio of the *hierarchy's completion-time speedups* was 0.976 for exact verification (95% paired prompt interval 0.950–1.003) and 0.945 for relaxed verification (0.915–0.977). These estimates pair the same problems on both cards. Stock exact DFlash itself produced identical token sequences on only 185/256 problems across the cards. The comparison includes hardware-dependent trajectory changes, and there is one allocation per card.

H200 job `30804729` also compared native dynamic-token FP8 (W8A8) against Marlin W4A16. The sum of both MLP projection times was only **1.043×** faster with FP8 at width 16, the replica’s actual inner verification width. At widths 48 and 64, FP8 was 1.38× and 1.70× faster, but those widths belong to the BF16 verifier in this architecture. At width one, Marlin was faster. The short-width result missed the prespecified 1.15× threshold for packing a full FP8 proposal model on H200.

### Shared prefill on intact documents and short tasks

On 256 fresh GSM8K/MBPP tasks, shared BF16 prefill reached **1.115 (1.089–1.141)×** ordinary hierarchy and **1.309 (1.274–1.346)×** direct DFlash in total service time. Both hierarchies produced identical tokens on 256/256 tasks. Against BF16, 184 entire sequences matched under both hierarchy variants, 0 only under ordinary prefill and 0 only under shared prefill.

Among the 256 matched-output tasks, ordinary/shared ratios were 1.469 (1.462–1.475)× before the first token and 1.096 (1.069–1.123)× afterward. The frozen fast path omitted a reliable outer-check count for this panel.

Independent grading passed 210/256 for shared hierarchy, 210/256 for ordinary hierarchy, 214/256 for direct DFlash and 212/256 for ordinary BF16.

Independent replay on the shared-prefill outputs flagged 4 of 36535 tokens beyond the frozen tolerance. It found 0 stopping errors.

On 49 intact LongBench documents with cold inputs of 2,048–4,096 tokens, the shared hierarchy reached **0.783 (0.748–0.819)×** direct DFlash and **1.181 (1.136–1.226)×** ordinary hierarchy. Its mean ROUGE-L F1 difference from direct was -0.003 (-0.008–0.003) on the 0–1 scale. Both orders count once for each document in the paired stratified bootstrap.

The shared and direct first tokens arrived in 0.234 and 0.239 seconds on average. Afterward they took 7.63 and 5.92 seconds and emitted 488 and 492 tokens per summary. This misses the 0.95× direct speed threshold for testing a combined prompt-sharing and drafter-precision implementation on long documents.

On a 16-document balanced diagnostic, holding the native context configuration fixed, shared hierarchy versus direct finished at 0.877 (0.695–1.091)× with a 96-token output cap and 0.790 (0.716–0.862)× with a 512-token cap. Every measured request verified a cold input cache.

The excluded evidence archive and results JSON retain per-task records and paired intervals, including any outstanding grading and independent replay in the queue.

### Energy used to start the engine and finish a 256-request panel

The benchmark recorded allocated-device board power about every two seconds. These estimates integrate between the first and last samples while an engine starts, warms up and serves the full workload. They include idle time within that interval. The table divides direct DFlash joules by hierarchy joules, so values above one indicate energy savings. Host power and the small unsampled endpoints fall outside the measurement. The raw traces lack timed request boundaries needed for a decode-only energy estimate.

| GPU and panel | Exact energy ratio | Relaxed energy ratio | Exact direct / hierarchy, J per request |
|---|---:|---:|---:|
| NVIDIA L40S, evaluation | 1.09× | 1.30× | 236.0 / 216.6 |
| NVIDIA RTX A6000, evaluation | 1.11× | 1.30× | 265.3 / 240.0 |
| NVIDIA H200, evaluation | 0.81× | 0.94× | 131.7 / 162.8 |
| NVIDIA A100-SXM4-80GB, evaluation | 0.93× | 1.08× | 149.8 / 161.4 |
| NVIDIA A100 80GB PCIe, evaluation | 0.92× | 1.05× | 144.0 / 156.8 |
| NVIDIA B200, evaluation | 0.83× | 0.89× | 188.2 / 226.9 |
| NVIDIA L40S, confirmation | 1.12× | 1.29× | 213.0 / 190.4 |

The excluded results JSON records sample counts, spacing, elapsed time, joules per emitted token, trace hashes and rejected telemetry for each method. Time outside the client-timed calls varies with initialization and launch order.

### Device memory and checkpoint sharing

The table gives median whole-device memory in use immediately after a native request, in GiB. SGLang preallocates its caches. The proposal’s peak-memory target still needs measurements during initialization, prefill and decoding.

| GPU, model and projection | BF16 | Direct DFlash | Unverified replica + DFlash | Exact hierarchy |
|---|---:|---:|---:|---:|
| RTX A6000 · 8B | 18.37 | 20.78 | 11.53 | 28.09 |
| L40S · 8B | 18.57 | 20.98 | 11.72 | 28.28 |
| L40S · 8B, W8 draft projection | 18.57 | 21.56 | 11.14 | 27.71 |
| L40S · 4B | 10.29 | 11.58 | 6.76 | 15.03 |

Checkpoint hashes establish that the dense 8B replica and target store byte-identical input embeddings and output projections. Sharing both could save up to 2.32 GiB. The W8 replica still shares 1.16 GiB of identical embeddings with the target. With every other allocation held at its observed A6000 median, full vocabulary sharing would leave the dense 8B hierarchy at 25.77 GiB, above the 22.04 GiB exposed on the L4. The tied 4B model can share 0.72 GiB. Both targets require 144 KiB of BF16 KV per cached token before allocator overhead. These savings are calculated from stored tensor contents.

### Sampled device memory during native serving

A dedicated L40S allocation sampled board memory roughly every 10 ms. A known 384 MiB device allocation produced a measured increase of 384 MiB and returned to the baseline. On the same GPU, three fresh native engines ran matched, verified-cold requests from two calibration prompts. The table gives the largest observed samples for startup, warm-up and 4,096-token prompts with a 96-token output limit.

| Engine | Startup, GiB | Warm-up, GiB | Cold request, GiB | After request, GiB |
|---|---:|---:|---:|---:|
| bf16 | 19.51 | 18.99 | 19.05 | 19.05 |
| dflash | 22.41 | 21.66 | 22.01 | 22.01 |
| hier-exact | 29.67 | 28.95 | 29.57 | 29.57 |

These are sampled device high-water marks. The archive includes timestamps, phase boundaries and individual sample gaps. Shorter-lived transients can be missed.

### Measured verifier costs

On the L40S development run (`30786786`), the median replica round took **14.4 ms** and an exact BF16 verification took **26.3 ms**. The relaxed values were **14.4 ms** and **26.5 ms**. An extra exact check therefore costs 1.83 median replica rounds. The exact hierarchy's two prefill phases took 28.9 ms for BF16 and 16.2 ms for replica plus drafter. These synchronized snapshots cover the first 50 outer checks, including the separate warm-up. The main request measurements run with synchronization probes disabled.

On RTX A6000, job `30790298` measured 15.7 ms per replica round and 28.1 ms per exact BF16 check, or 1.79 replica rounds per check. The relaxed values were 15.8 and 28.2 ms. A single-stream exact request also paid two prefill stages with medians of 33.1 ms and 23.2 ms.

On H200, the same instrumentation measured a 5.9 ms median replica round and a 6.1 ms exact BF16 check (6.2 ms relaxed). The L40S-to-H200 improvement was about 2.4× for the replica round and 4.3× for exact BF16 verification. The two exact runs made nearly the same number of inner calls in their first 50 checks, 415 and 416. The measurements directly show why copying the L40S bandwidth argument to H200 is risky. The two stages scale differently across the devices.

### Code and math respond differently

All five L40S HumanEval losses and the one gain for relaxed hierarchy versus BF16 occurred on completions that stopped before the cap. HumanEval/101 omitted comma-separated words. HumanEval/120 selected the right elements but returned them in descending order. These are observable differences in the answers. On fresh MBPP, all four relaxed-hierarchy changes in grade versus BF16 were gains, on tasks 166, 410, 449 and 469. Task 449 used square roots without importing the math module in the BF16 output. The relaxed output used exponentiation and passed. All four examples stopped naturally.

A policy that uses the relaxed hierarchy on math and the exact hierarchy on code would finish the original L40S panel in 138.4 s versus 188.1 s for DFlash under the same per-domain rules, a **1.36×** speedup (1.31–1.41). It scores 218/256 versus DFlash's 215. On A6000 the same calculation gives **1.31×** (1.25–1.37) and 214/256 for both. These estimates combine measured requests by known domain. The rule was chosen after seeing original L40S grades, and fixed before the fresh-panel results. On fresh L40S tasks the fixed rule gave 1.36× (1.32–1.41), with 210/256 passes versus 211/256 for routed direct DFlash. Routing overhead and changing policy within one live engine remain unmeasured.

For choosing between exact DFlash and exact hierarchy on a whole request, even clairvoyant routing has limited upside on this mix. Taking the faster of both measured requests for every problem would save a further **1.044×** versus always using the hierarchy on either GPU. HumanEval alone allows 1.10× on L40S and 1.12× on A6000, including the effects of output differences and timing noise. A routing classifier would recover only part of this gain and would need both engines available. The measured projection change has more headroom on the mixed workload.

### How much output is needed for a speedup?

On the same 32 L40S development prompts, assigning an eight-token cap gave an exact hierarchy/DFlash completion speedup of **1.01×** (paired 95% interval 0.94–1.08). All outputs had eight tokens and matched exactly. With caps of 32, 128 and 512 the ratios were **1.13×** (1.02–1.25), **1.14×** (1.04–1.25) and **1.17×** (1.08–1.27). At cap 32, both methods hit the limit on 30 prompts, with a 1.13× speedup on that common subset. At cap 512 every prompt stopped naturally. This experiment varied the allowed length on the same problems. It explains why a speed claim needs a generation-length range.

### Long inputs and shared prompt caches

At a 96-token output cap, direct DFlash finished the padded 4,096-token requests in 0.82 seconds on average versus 1.15 seconds for the exact hierarchy on L40S. Time to first token accounted for nearly the entire 0.33-second gap. Priming both engines with a separate request sharing exactly 3,072 tokens narrowed the gap to about 0.10 seconds. For 1,024-token cold inputs the hierarchy reached 0.87× direct completion speed, versus 0.71× at 4,096. Reversing engine order gave 0.87× and 0.71× again. The study used the same 32 development problems, added unrelated archival text to reach each input length and verified the 192 contextual smoke tokens at their actual histories. These are controlled latency measurements. The production-style 256-problem panels retain natural prefix reuse. On the original L40S run, direct and hierarchy reused the same number of prompt tokens on every pair, with a median of three on math and 30 on code.

![Exact completion-time comparison at different input lengths and cache conditions](context-latency.png)

The single-BF16-prefill prototype copies newly computed BF16 prompt KV into the replica’s private cache and feeds the drafter the BF16 prompt features. Its first tests check copied rows, independent storage and resumed decoding after rollback. Job `30806081` interleaved 96- and 512-token caps on the same inputs. At 4,096 tokens with a cold cache, raising the cap improved the time ratio from 0.710× to **0.773×** (0.722–0.822). At 512, the answers stopped naturally after about 120 tokens on average. The hierarchy was 1.054× faster after the first token but still slower end to end. A 75%-primed 4,096-token prefix gave 0.911× (0.853–0.978). Natural cold prompts reached 1.093× (1.032–1.158) at the same 512-token cap.

L40S job `30811772` completed the shared-prefill pilot. At 4,096 cold input tokens, ordinary hierarchy took 0.712× direct completion speed (0.676–0.753). Sharing the BF16 prefill raised that to **1.090×** (1.035–1.153), or **1.531×** the ordinary hierarchy (1.444–1.624). Both launch orders agreed. First-token latency averaged 640 ms ordinary, 322 ms shared and 321 ms direct, with equal cache hits across the paired inputs. Shared prefill also accelerated the remaining decode by 1.176× versus ordinary. At natural cold inputs both hierarchies returned all 2,641 identical output tokens across 32 prompts and used 95 versus 106 verification rounds. The new implementation changes both the replica’s initial KV and the trained drafter’s prompt features. A crossed experiment separates their contributions. A 256-task confirmation compares shared and ordinary outputs with direct DFlash and plain BF16, with grading and independent full-token replay.

A second study locks 49 intact LongBench documents whose tokenized prompts fall between 2,048 and 4,096 tokens. It includes 17 government reports and 32 multi-article news clusters, reverses engine order, flushes the cache for each request, and scores generated summaries against the released references with ROUGE-L. The single-prefill engine qualified for this comparison in both development launch orders. [Dataset revision](https://huggingface.co/datasets/zai-org/LongBench/tree/5e628be450b7e67fb7ae6e201bd6d8f7056f7672)

### Where the verifier spends its work

An exact L40S trace of 32 calibration problems recorded **924 inner draft rounds and 143 outer BF16 checks**. The replica offered 5,461 candidate positions. BF16 accepted 4,037 and supplied 50 corrections, giving **28.6 committed tokens per outer check**. All 50 corrections continued on the verified history. The remaining 32 visible tokens were the first token of each request. These worker counts supersede the misleading scheduler acceptance fields.

BF16's correction was the replica's second choice on **48/50** rejections. A speculative tree has to open a branch *before* seeing BF16's choice. A margin threshold of 0.5 would have opened 124 branches and covered 25 useful runner-up corrections. Widening the threshold to 1.0 would have opened 269 for 37. The matched two-lane experiment below measures the cost of those speculative branches. An extra bonus token on every eligible full match would have created just **45 opportunities across 4,119 emitted tokens** on these traces, before accounting for the replica state update.

The next check rejected on 21/41 occasions after a rejection and 13/40 after a full match. The 18.7-point difference has a 95% prompt-bootstrap interval from −6.7 to +41.7 points. A within-request permutation that also preserves buffer-width bands gives one-sided p = 0.063. A larger fresh-panel trace was specified before using this pattern to choose a controller.

On 16 distinct runner-up corrections, L40S job `30788039` generated 16 tokens down one or two replica paths, then separately measured verifying one or two paths with BF16. Both arms reused the same prompt prefix. The second lane added **18.0 ms** on average across case medians (95% interval 11.6–24.8), including 16.2 ms of replica work and 1.8 ms of BF16 work. At a 0.5-nat trigger, only 25 of 124 prospective branches supplied the actual correction. If the sampled lane costs apply to all 124 flags, each useful branch would need to save **6.2 replica rounds** to break even. In the six matching probe cases all 16 alternate tokens agreed with the subsequent output, yet they covered only **2.0 complete rounds** of the next accepted buffer on average. This argues against implementing the tested 16-token two-lane policy. A cheaper second lane or a more precise trigger could change the result.

### Early verification

On the 32 calibration prompts, checking early when low-margin replica tokens accumulated improved exact completion speed **1.040×** over fixed width 48 (95% interval 1.010–1.069). A single low-margin trigger gave 1.031× (0.981–1.085), and fixed width 64 gave 0.982× (0.940–1.026). All three alternatives produced the same 32 token sequences as width 48. The fresh-panel factorial below tests the same trigger with the faster INT8 output projection.

On the 256 fresh L40S prompts, cumulative early verification improved exact completion speed **1.046×** with the dense head (1.031–1.061) and **1.057×** with W8 (1.042–1.072). All four hierarchy arms generated exactly the same 36,535 tokens. W8 plus early verification finished in **145.0 seconds**, versus 153.2 for fixed W8, 166.2 for the fixed parent and 194.6 for stock DFlash. The combined gain was **1.342× over stock direct** (1.308–1.379). The early-versus-fixed gain was 1.010× larger with W8 than with the dense head (stratified paired interval 1.004–1.017). The early W8 run made **1,388 BF16 checks** versus 1,280 for fixed W8. More frequent checking lowered end-to-end time on these problems. A matched run tests the combined policy against direct DFlash with its own W8 projection and tuned scheduler.

The early rule does **not** transfer to relaxed acceptance. On the same 32 development prompts, it raised relaxed BF16 checks from 86 to 107 while the number of first rejections stayed at five. Completion speed fell to **0.960×** (0.946–0.976) of fixed-width relaxed, including 0.943× on math. All 32 traced and untraced outputs matched per arm. Keep early checks for exact mode and the fixed-width policy for the measured relaxed configuration.

The matched scheduler experiment on 256 fresh L40S problems picked the default direct setting on the 32 development prompts using the locked 1% tie rule. W8 plus cumulative-risk checks finished **1.301×** faster than that optimized direct control and **1.296×** faster than direct when overlap and reserved context were matched to the hierarchy. On this repeat, early verification gained **1.047×** (1.032–1.062) above the fixed W8 hierarchy with identical outputs on all 256 tasks. Matching the direct scheduler settings changed its exact time by only 0.36%.

A short inner DFlash round is a cheaper signal than computing the replica's top-two logit gap. Across 12 settings on the same calibration traces, early checks triggered by short rounds yielded modeled ratios of **0.959–0.996×** relative to fixed width. The simple phase-cost model estimates 1.036× for the existing cumulative-risk policy, close to its measured 1.040×. The best of 27 alternative risk settings adds only 1.3% over that policy in the model. Neither screen justified another timing run. This is a one-decision-per-original-check calculation; it charges for unnecessary checks and omits later trajectory changes.

### A smaller output projection

The rebuilt replica keeps its 151,936 × 4,096 vocabulary projection in BF16. On H200 job `30786020`, I froze 993 hidden states from 16 math and 16 code calibration prompts and changed only that matrix. Row-wise INT8 changed the greedy choice at **1/993** positions, with a 0.25-nat BF16 penalty and no EOS changes. Round-to-nearest block NVFP4 changed **11/993**, including one stop decision. Mean KL divergence from BF16 was 0.00016 and 0.00328 nats, respectively. These figures describe choices at fixed BF16 hidden states. A live quantized replica generates its own hidden states and histories.

The W8 export in job `30787397` retains all 902 other tensors byte-for-byte and shrinks the checkpoint from 6.397 to **5.775 GB**. Its 256 sampled vocabulary rows passed an independent packing check. The real L40S W8 Marlin projection ran **2.04×** faster than BF16 at 16 rows in job `30787079` and 2.05–2.19× at the other tested widths. Sampled output relative RMS error versus the independently dequantized matrix was below 0.0033 at every width. With the native checkpoint on 32 development problems, the exact hierarchy finished **1.120× faster** than its BF16-head parent (paired 95% interval 1.089–1.148). All 32 output sequences were identical. The relaxed hierarchy gained 1.118× and matched 30/32 sequences. This cleared the promotion rule fixed before timing. Job `30791617` measures the parent, W8 variant and shared controls on 256 fresh tasks in the same allocation.

On the 32 development prompts, quantizing only the direct DFlash **draft-side** vocabulary projection made stock exact decoding **1.040× faster** (1.037–1.043) with all 32 output sequences unchanged. The BF16 target still verified every block. Both direct configurations took 688 verification rounds. A simple forecast using one 0.89 ms projection saving per round predicted 1.029× before the result was read. The hierarchy uses the replica projection during both drafting and inner verification. Two such savings per observed round predict 1.093×, versus the measured 1.120×. These estimates use a width-16 proxy for the 15 draft positions. The new direct baseline passed the prespecified development gate and advanced to a same-GPU comparison against W8 hierarchy on the fresh 256 problems.

On the 256 fresh L40S problems, the W8 replica head reduced total completion time by a factor of **1.086× exact** (1.077–1.094) and **1.109× relaxed** (1.102–1.115) against the otherwise identical dense-output-head replica in the same allocation. All 256 exact sequences matched, as did 220 relaxed sequences. Both relaxed runs passed 120/128 math and 95/128 MBPP. A new group-16 NVFP4 vocabulary kernel took 0.499 ms versus 0.856 ms for W8 at 16 rows. Its packed checkpoint preserved every one of the 902 other tensors. Its end-to-end results require an independent loader and decoder gate.

On the original 256 RTX A6000 tasks, changing only the replica head to W8 sped up exact hierarchy **1.091×** (1.079–1.102) and relaxed hierarchy **1.085×** (1.072–1.098). All 256 exact outputs matched their dense-head counterpart, as did 221 relaxed outputs. The relaxed W8 run passed the same 119 math tasks by count and 94 code tasks versus 95 for its dense-head counterpart. Against the stock direct DFlash in this allocation, W8 hierarchy achieved **1.230× exact** (1.196–1.264) and **1.434× relaxed** (1.367–1.505). Across these 512 distinct prompts on two cards, the exact W8 hierarchy reproduced all 512 dense-head outputs. Relaxed W8 reproduced 441/512 outputs and changed one task grade, a HumanEval loss. This comparison isolates the replica-head change. A fresh A6000 comparison includes draft-side W8 for direct DFlash and tunes the scheduler on separate development problems.

Moving the replica vocabulary projection from W8 to W4 cut the isolated width-16 kernel from 0.856 to 0.499 ms, a 1.71× improvement. The end-to-end L40S development run reached only **0.990× exact** (0.926–1.056) and **0.987× relaxed** (0.936–1.040) versus W8. All 32 exact outputs matched, as did 17 relaxed outputs. HumanEval exact reached 1.092× while GSM8K reached 0.957×. The W4 variant missed the predeclared 3% overall threshold for a held-out run, so W8 remains the tested choice.

### How much does the tolerance buy?

On the original L40S problems, the same-allocation sweep held the outer hierarchy width at 64 for all four tolerances. The exact headline elsewhere uses the faster width 48. Both exact widths returned the same 256 outputs here. Raising δ from zero to 0.5 cut the number of outer BF16 checks from 1,104 to 858 and increased the number of tokens committed per check from 34.2 to 45.0. At δ = 1, 816 checks committed 47.3 tokens each. Direct DFlash’s tokens per check rose from 5.87 to 6.55 over the same endpoints.

| δ (nats) | DFlash seconds | Hierarchy seconds | Matched speedup (95%) | DFlash / hierarchy tasks passed (256) | DFlash / hierarchy HumanEval+ passes (127) |
|---:|---:|---:|---:|---:|---:|
| 0 | 200.0 | 181.7 | 1.10× (1.05–1.15) | 215 / 216 | 83 / 84 |
| 0.25 | 195.8 | 148.2 | 1.32× (1.28–1.37) | 217 / 215 | 83 / 82 |
| 0.5 | 193.2 | 137.1 | 1.41× (1.37–1.45) | 213 / 214 | 83 / 81 |
| 1 | 185.1 | 130.8 | 1.42× (1.37–1.46) | 214 / 215 | 83 / 81 |

Total task grades hide opposing changes. At δ = 0.5, the hierarchy passed three more math problems and two fewer original code problems than matched direct DFlash. The tighter intermediate tolerance retained 95.4% of the one-nat hierarchy’s absolute completion throughput and the same number of HumanEval+ passes. The paired one-sided accuracy bounds still cross the one-point loss budget.

A simple digit or syntax guard has little support on the fresh W8 panel. At the first divergence between the exact and relaxed hierarchy, neither of the two grade losses involved a digit, pure ASCII punctuation or whitespace-only token on either side. The same filter caught two of seven grade wins and 56 of 128 grade-neutral divergences. On original HumanEval plus GSM8K with fixed K = 64, it caught five of eight losses and three of seven wins. Later tokens can also change an answer. These counts give little reason to prioritize this guard over checkpoint or verifier changes (paired token categories were computed from the excluded raw evidence archive).

### What the one- and three-point accuracy budgets support

The proposal defines speed relative to plain BF16 autoregression and allows one- and three-percentage-point accuracy losses. These questions differ from whether the hierarchy beats direct DFlash. Giving math and code equal request weights, DFlash attached to the unchecked replica was the fastest method within both budgets by *observed grades* on the original L40S, original A6000 and fresh L40S panels. On H200 it was relaxed direct DFlash. On A100 the observed one-point winner was relaxed hierarchy, and the three-point winner was DFlash attached to the unchecked replica. The paired wins and losses leave enough uncertainty that none of the five accelerated methods on these five panels clears even the three-point budget under a conservative bound that accounts for both domains and selection among methods. This result uses the original task tests. On the larger 671-problem panel, the same analysis gives 50% weight to each domain despite the 279/392 split. The excluded results JSON also records the raw-mix estimates, per-domain flips and fixed-method intervals.

On the independently locked 671 tasks, BF16 passed 258/279 math and 248/392 code. The exact W8 hierarchy passed 256 and 249, versus direct DFlash’s 253 and 248. Relaxed hierarchy passed 253 and 252, versus relaxed direct’s 258 and 251. At an equal math/code mix, the exact hierarchy’s measured loss against BF16 was **0.23 percentage points**. Its conservative one-sided lower bound was −2.75 points for this method alone and −3.40 after allowing selection among five accelerated methods. The exact method clears the three-point target in the prespecified individual comparison. Relaxed hierarchy’s individual lower bound was −4.64 points. Counting passed tasks per hour on the panel’s actual mix, hierarchy beat matched direct by **1.225× exact and 1.438× relaxed**. Among the 497 tasks both exact systems solved, the completion-time gain was 1.270×.

A post-hoc check of math answer formatting found two recoverable scores for exact hierarchy, two for exact direct and three for relaxed hierarchy on the 671-task extension. For example, one output wrapped the correct marked answer in Markdown emphasis. Applying the same narrow formatting rules to all methods gave math scores of 258/279 for BF16, 255 for exact direct, 258 for exact hierarchy, 258 for relaxed direct and 256 for relaxed hierarchy. The preceding results and the figure use the original strict grader.

![Speed and accuracy budgets on 671 L40S tasks](quality-budget.png)

A secondary analysis combined the earlier fresh 256 with the disjoint 671, preserving same-allocation comparisons for each task. The 407 math and 520 code tasks received equal total weight by domain. On these 927, fixed W8 achieved **1.231× exact** (1.208–1.255) and **1.476× relaxed** (1.448–1.504) versus matched W8 direct. The exact hierarchy’s pass-rate difference against plain BF16 was −0.37 points, with a conservative lower bound of −2.88 points after adjustment for four planned comparisons. The relaxed difference was +0.03 points with a −4.06 lower bound. The exact hierarchy therefore clears the three-point target on this combined analysis. The one-point target remains unresolved.

A secondary similarity screen compared task descriptions and normalized MBPP reference programs before looking at grades. It removed 20 code questions, six from the first fresh cohort and 14 from the extension. Ten were linked to the larger prior q1044 candidate pool. None matched a q276 training task under this rule. Ten more were excluded when keeping one representative per within-evaluation group. Some pairs have the same task and reference algorithm, such as MBPP/362 and /658 (most frequent item). The intentionally broad numeric normalization also groups different problems such as months with 28 versus 31 days. On the resulting 407 math and 500 code tasks, W8 hierarchy reached **1.231× exact** (1.206–1.254) and **1.475× relaxed** (1.448–1.503) versus direct. The exact-versus-BF16 adjusted accuracy lower bound moved from −2.88 to **−2.92 points**, still inside the three-point target. The relaxed bound moved to −4.15.

### Full-token fidelity

Whole-sequence identity and local verification give different measurements. On the original L40S, exact hierarchy reproduced plain BF16 on 185/256 complete outputs and stock DFlash reproduced it on 189/256. On the fresh L40S panel those values were 184 and 188. On H200 they were 179 and 175. On A100 they were 181 and 179. These studies use greedy generation, so a single differing token can change the rest of an answer.

For L40S, RTX A6000, H200 and A100 SXM, keeping plain BF16 autoregression fixed gave **172–182 identical complete answers out of 256** across their six device pairs. L40S and A6000 agreed on 176. The same L40S-to-A6000 comparison gave 185/256 for direct DFlash and 179/256 for exact hierarchy. Within A6000, at the first disagreement among the three exact systems, hierarchy alone differed on 34 problems, direct alone on 28, and both chose the same alternative to plain BF16 on 29. The other devices’ plain BF16 runs independently reached the identical preceding history and chose that shared alternative in 26 of those 29 cases. On the separate 671-task panel the corresponding counts were 71, 70 and 70, with all three agreeing throughout on the other 460. These comparisons measure how much exact sequence identity depends on the execution environment.

The independent Transformers BF16 scorer teacher-forced every completion at its actual preceding tokens. A flag means the chosen token trailed the reference argmax by more than 0.25 nats in exact mode or 1.25 nats at δ = 1. Any disagreement involving a stop token uses the tighter 0.25-nat threshold. All 256 prompts on each original GPU panel had legal termination. The table counts flagged **tokens**. Different methods can produce different numbers of tokens even on identical prompts.

| Original panel | Plain BF16 | Stock DFlash | Exact hierarchy | Relaxed DFlash | Relaxed hierarchy |
|---|---:|---:|---:|---:|---:|
| L40S | 10 / 38,946 | 6 / 38,053 | 11 / 38,008 | 1 / 39,044 | 2 / 38,825 |
| RTX A6000 | 6 / 38,272 | 4 / 38,546 | 10 / 38,095 | 2 / 39,494 | 1 / 39,551 |
| H200 | 5 / 38,332 | 8 / 38,805 | 8 / 38,290 | 3 / 39,215 | 2 / 39,099 |

An independent A100 PCIe 80 GB scored the original A100 SXM4 outputs. It flagged 4/38,165 BF16 tokens, 3/38,251 exact direct tokens, 9/38,199 exact hierarchy tokens, 5/38,497 relaxed direct tokens and 2/39,117 relaxed hierarchy tokens. All stops and token budgets were legal. The A6000 W8 replay flagged 10/38,095 exact hierarchy tokens and 1/39,686 relaxed hierarchy tokens.

On A6000, the exact hierarchy generated a blank-line token at position 233 on one math problem where full-sequence BF16 preferred end-of-turn by 0.5 nats. The generation then repeated the correct answer, 21, and stopped. Both the hierarchy and BF16 passed that problem. On the fresh L40S panel, plain BF16 had 5 flags in 36,807 tokens, stock DFlash 4 in 36,915, and the exact hierarchy 4 in 36,535. Each of these three methods had one above-tolerance stop disagreement. The relaxed hierarchy had 1 flag in 36,939 tokens and relaxed DFlash 2 in 36,645, with legal termination throughout. The strict reference tolerance fails on the full panels. Native BF16 greedy, cold and primed native log-probability queries, and cached-width-16 Transformers scoring all favored the chosen blank line at that history. All 11 original L40S exact-hierarchy events fell within tolerance in at least one of the eight independent scoring shapes. Two other A6000 exact-hierarchy events exceeded tolerance in every shape. At generated token 33 on HumanEval/40, the hierarchy emitted an equals sign after the same history where BF16 and stock DFlash emitted a comma. At token 142 on a GSM8K problem, the hierarchy chose “ total” where the independent scorer preferred “ earnings”. Plain BF16 also disagrees with the reference under this test.

A targeted traced run revisited all ten original A6000 exact flags at identical preceding token IDs. In five it reproduced the original token. On the math case it reproduced the entire original answer and showed the replica proposing “ earnings”. The live BF16 graph **rejected** that proposal and supplied “ total,” with a 0.25-nat local margin. On HumanEval/40 the rerun instead rejected the equals sign and emitted the reference comma. Original and rerun had 30 cached prompt tokens in that case. The original blank line was reproduced as a local argmax match. The one relaxed flag diverged before the target position in the rerun. A crossed experiment varies tracing and prior request order separately.

An independent FP32 rerun of the same checkpoint on L40S disabled TF32 and evaluated every flagged history twice, once as a full prefix and once with a cached final token. On the two persistent A6000 cases both FP32 shapes preferred “ earnings” by 1.21 nats and the comma by 0.40 nats. On the blank-line case both preferred end-of-turn by 0.29 nats. Across the original exact flags, both FP32 shapes stayed above the 0.25-nat tolerance for 8/10 A6000 hierarchy events and 5/11 L40S hierarchy events. The corresponding plain-BF16 counts were 3/6 and 4/10. These are targeted rechecks of flagged tokens. They cannot estimate a full-panel FP32 flag rate.

The live BF16 verifier’s own top-two margin identified many sensitive decisions, but a cold BF16 recomputation was a poor correction rule. On the 256 fresh W8 early-check problems, the traced hierarchy exactly reproduced all 256 fast outputs and had 72 first differences from ordinary BF16. A 0.25-nat cutoff flagged 67 of 72 at a cost of checking 839/36,535 output positions. The cold recomputation recovered the ordinary BF16 choice on 30/67 and changed 17/102 controls on which the two original methods agreed. The extrapolated extra time was 21%. No tested cutoff met the locked recovery, collateral-change and overhead criteria, so the cold fallback was dropped.

On the A6000, independently changing future tokens in the live BF16 verification buffer changed earlier logits by exactly zero across 65 exact and nine relaxed probes. Altering the currently scored token changed the expected later logits, and restoring the input reproduced the original result in all 74. This covers 28 positions after rollbacks and includes the persistent math correction. The tested buffers respected causal masking. Prefix construction and numerical differences across kernels remain possible explanations for the replay gaps.

### A native QuantSpec-style baseline

With the rebuilt replica drafting autoregressively and BF16 verifying, γ = 8 was fastest on the 32 development prompts. On the 256 original L40S problems this baseline took 466.9 s, compared with 838.8 s for plain BF16, 200.1 s for stock DFlash and 175.3 s for the exact hierarchy. The hierarchy therefore finished **2.66× faster than the tuned QuantSpec-style baseline** (2.53–2.80) and 1.14× faster than stock DFlash on this launch. The respective task grades were 215/256 for QuantSpec-style, 216 for BF16, 215 for DFlash and 216 for hierarchy. All four γ settings passed the six-prompt BF16 token replay before calibration. These comparisons use the same single-stream native serving path, a 1,024-token context and BF16 KV.

On the RTX A6000, the same development search selected γ = 8. QuantSpec-style verification took **507.0 s**, versus 915.4 s for plain BF16, 214.6 s for direct DFlash and 190.1 s for exact hierarchy. That is **1.81×** (1.77–1.84) over BF16 for the QuantSpec-style decoder and **2.67×** (2.56–2.77) over that decoder for the hierarchy. This third exact launch also reproduced the A6000 hierarchy/direct result at 1.128× (1.097–1.160). QuantSpec-style passed 214/256 tasks. BF16, DFlash and the hierarchy each passed 213/256.

A separate four-way experiment crosses target precision with the presence of the learned drafter. On H200, autoregressive W4A16 reduced completion time from 193.0 to 148.4 seconds. Adding DFlash accelerated BF16 by 4.170× (3.945–4.352) and the quantized model by 3.207× (3.111–3.305). With DFlash attached, the two targets both took 46.28 seconds. The quantized model produced identical answers with and without DFlash on all 256 problems, scoring 119/128 math and 93/128 code. The BF16 arms each scored 117 and 98. On L40S, switching from BF16 to 4-bit autoregression cut 838.7 seconds to 326.9 (2.566×). With DFlash attached the same switch cut 200.4 seconds to 101.1 (1.982×). The cross-device ratio of quantization gains was **1.973** (1.921–2.040) without DFlash and **1.982** (1.917–2.047) with it. The additional interaction between quantization and having a drafter was 1.004 (0.948–1.053) across devices. The raw cost of running the quantized versus BF16 model accounts for most of this measured hardware difference.

### What changed in the four fresh exact losses

With W8 draft heads on both methods, two GSM8K answers changed to different valid numbers and two MBPP programs compiled but failed their tests. In the butter discount problem, direct DFlash returned the official $18 and the hierarchy returned $16. On the hurdles question, the reference applies a 10% reduction to time and expects 36 seconds. The hierarchy interpreted a 10% speed increase literally and returned 40/1.1 ≈ 36.36 seconds. That example exposes ambiguity in the benchmark wording. For MBPP/166, even XOR requires the two operands to have the same parity. The hierarchy counted opposite-parity pairs. For MBPP/582, it inverted the empty-dictionary predicate. Neither code loss depended on markdown, indentation, parsing or a generation cap. These paired outputs explain the measured score difference. The initial divergent token and the later reasoning mistake can occur at different positions.

### Expanded code tests

The paired grades below require each saved program to pass both its original tests and its expanded suite. HumanEval+ covered 127/128 tasks whose expanded canonical solution passed the isolated runner. HumanEval/32 failed the canonical control even with the release evaluator’s polynomial-root oracle. Fresh MBPP+ covered 51/128 tasks with matching original entry points and passing expanded canonical controls. Of the other 77 tasks, 75 lack a released test set and two use an incompatible entry point. All scores use the same programs that supplied timing.

| GPU and expanded test set | BF16 | DFlash | Relaxed DFlash | Exact hierarchy | Relaxed hierarchy |
|---|---:|---:|---:|---:|---:|
| L40S · HumanEval+ (127) | 85 | 83 | 83 | 84 | 81 |
| RTX A6000 · HumanEval+ (127) | 82 | 82 | 84 | 82 | 81 |
| L40S · MBPP+ (51) | 35 | 34 | 34 | 34 | 35 |

On L40S HumanEval+, exact hierarchy gained one task and lost two versus BF16. Relaxed hierarchy lost four and gained none. On the comparable MBPP+ subset BF16 and relaxed hierarchy passed the same 35 tasks. The optimized W8 engines passed 34/51 each under exact acceptance and 35/51 hierarchy versus 34/51 direct under relaxed acceptance. One CPU run dropped MBPP/271 because its canonical fifth-power implementation hit the resource limit. Repeating the audit with all 108 released inputs in groups of four produced matching 51-task coverage across both optimized engines and their parents. The 392-code-task extension broadens the original-test comparison. [HumanEval+ release](https://github.com/evalplus/humanevalplus_release/releases/tag/v0.1.10) · [MBPP+ release](https://github.com/evalplus/mbppplus_release/releases/tag/v0.2.0)

On the 671-task extension, MBPP+ had independently validated expanded tests for **160 of 392** code problems. Under both the original and expanded suites together, BF16, exact direct and exact hierarchy each passed 86/160. Relaxed direct passed 85, relaxed hierarchy 86, and the unchecked replica with DFlash 84. These counts apply to the covered subset.

### Results from the latest confirmations

**Independent replay of the 671-task W8 panel.** Exact hierarchy exceeded the 0.25-nat tolerance on 12 of 82,761 tokens. Ordinary BF16 itself exceeded it on 17 of 81,869. Relaxed hierarchy exceeded its policy plus numerical tolerance on 9 of 83,829. The largest relaxed discrepancy was **4.00 nats**, on a math digit at output position 84 (zero-based). The complete exact and relaxed hierarchies had zero invalid stops. The original worker's local check does not by itself establish the same one-nat limit in independent BF16 execution.

On the 4.0-nat math example the unverified 4-bit replica with DFlash reached exactly the same preceding 84 output tokens and then emitted the independent BF16 scorer’s preferred digit. That arm finished with 320,000 and was graded wrong. Relaxed hierarchy finished with the correct 240,000. The direct BF16 baseline reached a different token history earlier. These are observed trajectories; the paired answers do not establish a causal effect for the digit.

On repeated same-history Transformers and native SGLang shapes, 0 of 9 relaxed flagged events remained beyond tolerance under every tested shape. Per-event scores and the native correction/acceptance trace are retained where available.

For the largest event, the same BF16 weights gave a 4.00-nat gap on the full sequence, 0.00 on the prefix alone, and 1.75 with a 64-token cached suffix. Other cached widths of 1, 16 and 48 preferred the emitted digit. SGLang's independent scoring call measured 4.00 nats with 0 cached tokens and 15.37 with 170 cached. These observations distinguish execution paths. Changing both the operator shape and the available suffix at once cannot identify which caused the difference.

Full-order native relaxation tracing located 8 affected proposals accepted by the worker and 1 actual BF16 corrections. Earlier trajectory divergences prevented attribution in 0 cases.

**The native verifier’s decision on the four-nat event.** A preempted L40S allocation completed all 671 exact requests and the first 139 relaxed requests in the original order. The disputed math problem was request 129. Its entire relaxed output matched the original. At token position 84, native BF16 rejected proposed token 23 with a 7.0-nat gap and emitted its own correction, token 16. The four-nat offline discrepancy therefore occurred on a BF16 correction. This interrupted trace covered 2/9 relaxed flags and contributes no throughput estimate.

**B200 native FP4.** On the allocated B200, with activation conversion included, the two 16-row Qwen3 MLP projections took 24.31 µs with FP4 activations and 40.91 µs with BF16 activations. Both individual projections improved. This cleared the 15% gate for a separate q276-calibrated W4A4 checkpoint comparison.

The activation-calibrated 8B checkpoint passed its miniature Qwen3 export and full layout checks. The full checkpoint contains 252 packed weights and 252 validated activation scales across 36 layers.

Before timing the 256-request B200 panel, the unchanged three-GPU projection-cost model predicted 0.568× exact and 0.699× relaxed against direct DFlash. The B200 W4A16/BF16 projection time ratio was 0.765, outside the training range of 0.274–0.669. The B200 uses CuTe-DSL, while the training GPUs used Marlin. Observed minus forecast was -0.043 exact and -0.064 relaxed. The locked tolerance was 0.10 in either direction.

On 32 B200 development tasks, the calibrated W4A4 replica with DFlash and no outer check reached 1.174× versus W4A16. With BF16 verification, the same activation change gave 0.881× exact and 0.893× relaxed. The preregistered promotion gate closed the experiment.

**Causal suffix and output-projection controls.** The same recorded history was followed by its real suffix and a wholly replaced suffix of identical length. The last history token was separately perturbed as a positive control. The table reports the largest selected relaxed event, plus the maximum effect of changing only future token values across all selected events.

| Arithmetic and attention | Full sequence gap | Prefix, single-row head gap | Same full-sequence hidden row, single-row head gap | Largest suffix-only logit change |
|---|---:|---:|---:|---:|
| bfloat16-sdpa | 4.0000 | 0.0000 | 4.0000 | 0 |
| bfloat16-eager | 0.0000 | 0.0000 | 0.0000 | 0 |
| float32-eager | 0.0000 | 0.0000 | 0.0000 | 0 |
All gaps are in nats. The raw records include deterministic repeats, the last-hidden-state differences, the alternate full-width projection on a truncated prefix, and ordinary BF16 and direct-DFlash events.

On 128 held-out A6000-transfer cohort tasks, L40S job `30833660` confirmed the selected h4-seeded-early configuration against direct DFlash with trained INT8 layers and the W8 output projection. The measured exact gain was **1.461×** (1.411–1.515). Both ordinary-prefill controls and both seeded policies ran in the same allocation. The results file contains every paired timing comparison.

Holding learned precision and verification policy fixed, the shared prompt pass gave 1.090× (1.058–1.124) and matched 128/128 complete outputs from ordinary prefill.

The selected hierarchy passed 101/128 versus 104 for the matched direct control.

The mixed q786 calibration had won on the 32 development questions at 1.066× exact over q276. On the 256 separate GSM8K/MBPP tasks, q786 finished at **0.990× (0.964–1.018)** exact and **1.027× (0.995–1.063)** relaxed relative to q276. The same-allocation BF16 and direct DFlash controls were shared by both replicas. Exact q786 and q276 produced identical full sequences on 256/256 tasks. Relaxed matched on 131/256. The larger calibration set did not establish a held-out decoding-speed gain at either setting. Retain q276 for subsequent tests unless a different checkpoint demonstrates an independent improvement.

**Calibration domain versus completion length on L40S.** All three variants added 151 trajectories to q276. Math and code matched on both input and completion token totals. Under exact decoding, matched math ran at 0.933× the speed of matched code (0.868–1.000). Its accepted proposal fraction changed by -4.88 percentage points. Restoring the full math continuations increased total calibration output from 64,315 to 92,713 tokens and reached 0.991× the truncated version (0.932–1.053). On the 32 development tasks no q427 variant passed the overall 3% promotion rule. This supplies no reason to replace q276.

**Compressing the learned DFlash layers.** Job `30803097` used all 20 packed linear matrices in the trained drafter. Its checkpoint shrank from 2.097 GB to 1.272 GB at INT8 and 0.852 GB at INT4. Development selected INT8 for direct and INT4 for hierarchy. Both used W8 draft vocabulary projections, with fixed-buffer hierarchical verification. On 256 fresh L40S tasks this gave **1.317× exact and 1.606× relaxed** against the separately selected direct baseline. The hierarchy gained 1.109× exact and 1.134× relaxed over its own BF16-body parent. Direct gained 1.048× and 1.027×. Exact math reached 1.356× and code 1.165× against optimized direct. Relaxed math reached 1.698× and code 1.308×.

| Selected engine | Identical to the independently scored W8 panel | BF16 flags / scored tokens in those identical outputs | Math and code pass counts (each /128) |
|---|---:|---:|---:|
| hier-exact-int4 | 256/256 | 4/36,535 | 120 and 90 |
| dflash-int8 | 256/256 | 4/36,915 | 122 and 92 |
| hier-relaxed-int4 | 256/256 | 1/36,936 | 120 and 95 |
| dflash-relaxed-int8 | 218/256 | 2/26,528 | 118 and 93 |

All 256 exact hierarchy outputs, all 256 relaxed hierarchy outputs and all 256 exact direct outputs also reproduced their own BF16-body parent within this launch. Relaxed direct reproduced 226 of its 256 BF16-body parent outputs. The prior independent replay and this launch used different physical L40S cards.

| Matched-output drafter comparison | Identical tasks | BF16 checks, old → new | Post-first-token ms/check, old → new | Post-first-token throughput gain |
|---|---:|---:|---:|---:|
| hier-exact | 256/256 | 1,280 → 1,279 | 110.0 → 98.4 | 1.119× |
| hier-relaxed | 256/256 | 800 → 800 | 132.4 → 115.5 | 1.146× |
| dflash | 256/256 | 6,273 → 6,262 | 27.9 → 26.6 | 1.050× |
| dflash-relaxed | 226/256 | 4,353 → 4,359 | 27.9 → 27.0 | 1.030× |

The elapsed time per check includes all intervening drafting, replica verification and client overhead. Check counts come from the native worker. The denominator removes the first emitted token from each request. The relaxed-direct subset selects requests whose two continuations happened to agree.

Completing the independent replay of all 256 relaxed INT8 direct outputs yielded 2 above-tolerance tokens among 36,420 and 0 invalid stops.

**Scheduler-controlled stock on NVIDIA RTX A6000.** Job `30803341` selected the `default` direct scheduler on 32 separate development tasks. The 256-question evaluation comparison gave fixed exact 1.131× (1.100–1.163), fixed relaxed 1.321× (1.263–1.385).

**Scheduler-controlled W8 on NVIDIA RTX A6000.** Job `30808958` selected the `default` direct scheduler on 32 separate development tasks. The 256-question confirmation comparison gave fixed exact 1.154× (1.121–1.189), fixed relaxed 1.441× (1.404–1.477), early exact 1.210× (1.181–1.239).

**Scheduler-controlled W8 on NVIDIA A100-SXM4-80GB.** Job `30812755` selected the `default` direct scheduler on 32 separate development tasks. The 256-question evaluation comparison gave fixed exact 0.912× (0.885–0.938), fixed relaxed 1.067× (1.032–1.105), early exact 0.941× (0.919–0.965).

**Trained drafter transfer on RTX A6000.** The 32-question pilot selected h4-early and d8. On the prespecified 64 GSM8K and 64 MBPP questions, the hierarchy reached 1.296× exact (1.229–1.375) and 1.443× relaxed (1.360–1.518) against the independently chosen direct baseline. These questions were previously used in the 671-question W8-body-control extension.

With early verification held fixed, moving the learned hierarchy layers from BF16 to INT4 gave 1.085× (1.079–1.091). With INT4 fixed, early verification added 1.021× (1.007–1.035). Moving the direct drafter from BF16 to INT8 gave 1.037× (1.034–1.039). All arms used the same W8 vocabulary projection.

The compressed and BF16 learned hierarchy layers produced identical exact completions on 128/128 questions at the same early verification setting. Against direct DFlash, exact hierarchy reached 1.37× on math (1.30–1.46) and 1.06× on code (0.92–1.21).

Exact hierarchy passed 106/128 versus 102 for direct. It gained 4 previously failed questions and lost 0 previously passed questions.

Relaxed hierarchy passed 102/128 versus 106 for direct. It gained 1 previously failed questions and lost 5 previously passed questions.

**Predicting when to verify.** A margin-to-disagreement table trained on the 32 calibration prompts achieved a Brier score of 0.165 across 7,234 round boundaries on the 256-question trace. The constant development event rate scored 0.214. The selected early-check rule modeled 1.002× on leave-one-prompt-out development predictions and 1.002× on the 256 questions relative to the existing cumulative-risk rule. The cost model credits whole avoided replica rounds and charges an extra BF16 check for false triggers. It missed the 3% promotion rule.

**Tracing versus request order on RTX A6000.** Tracing and fast execution agreed on 256/256 full-panel outputs and 10/10 subset outputs. Running just the flagged requests changed 5/10 complete continuations. All ten still reached the original history at the flagged position. With the full order, 7 flagged emissions were BF16 corrections and 3 were accepted by the native exact verifier. In 2 cases, running the subset changed the flagged token even with the same count of reused input tokens. Reproducing a flagged decision requires recording the preceding request workload.

**A100 PCIe and SXM4.** Two 80 GB A100s produced a direct/hierarchy completion-time ratio of 0.886× exact and 1.035× relaxed on PCIe, compared with 0.874× and 1.033× on SXM4 (values above one favor hierarchy). The PCIe/SXM4 ratio of these speedups was 1.014 for exact and 1.002 for relaxed. The minimum agreement across the four policies was 256/256 complete token sequences. Each SKU used a single allocation.

**Why 4B timing on L4 was paused.** An independent L4 scorer reused the recorded prompt and first 19 output tokens from HumanEval/126. The plain BF16 worker had emitted token 481. Transformers selected 12 at BF16 and 12 at FP32, with gaps of 0.250 and 0.827 nats. The original native replay measured 0.75 nats. The recovery experiment retains the original 0.25-nat tolerance.

**Recovered 4B panel on L4.** FlashInfer with batch-invariant kernels and the radix cache disabled passed the original six-method smoke. On the 256 original math and code questions, exact hierarchy reached 1.212× and relaxed hierarchy 1.450× versus direct DFlash at the same acceptance policy. Exact hierarchy passed 206 versus 208 for direct. Relaxed hierarchy passed 203 versus 206 for direct. On independent token replay, exact hierarchy exceeded tolerance on 16 of 31,568 tokens and plain BF16 on 13 of 31,622.

Changing only the length of a previous priming request produced reproducibly different complete outputs on 5/10 flagged questions and 5/10 matched controls, with the target input and count of reused tokens held fixed. Allocation `30830483` produced 152 measured target responses across both orders.

**Cold versus segmented replay for hier-exact on A6000.** The native worker rescored 47 positions in the original speculative windows with cold histories. The largest logit change was 0.500 on first-cycle controls and 1.750 on later cycles. Among 10 original flagged positions still reached on the same emitted history, native cold and segmented Transformers replay chose the same top token in 7. These are selected replay windows on this card.

**Cold versus segmented replay for hier-relaxed on A6000.** The native worker rescored 5 positions in the original speculative windows with cold histories. The largest logit change was 0.250 on first-cycle controls and 0.250 on later cycles. Among 0 original flagged positions still reached on the same emitted history, native cold and segmented Transformers replay chose the same top token in 0. These are selected replay windows on this card.

**Packed 1- and 2-bit learned projections.** On L40S, the summed 16-row fused gate/up and down times were 112.3 µs for deployed INT4 Marlin, 183.0 µs for packed INT2 and 151.4 µs for packed INT1. The 15% improvement criterion selected neither format. Timings include sub-byte decoding and any split-K reduction; each format first passed a separate numerical smoke.

**Planning a one-point accuracy study.** At the observed domain-specific win and loss rates, a new balanced study testing only fixed-W8 exact hierarchy against BF16 first reached an estimated 80% chance of clearing the one-point bound at 16,384 total tasks on the doubling grid. At zero true accuracy difference and the same rate of discordant grades, the corresponding grid point was 8,192. The model uses 10,000 simulated paired panels per size and the same conservative bound as the measured analysis. These are conditional planning estimates for independent tasks; the frozen GSM8K/MBPP sources have already been exhausted under the exclusion policy.

**Forcing the first disagreement on NVIDIA L40S.** For each original question where hierarchy and BF16 differed in grade, both observed first tokens were forced at their common preceding history. Plain BF16 finished each branch. Both original grades were recovered in 4/4 hier-exact cases from generation job `30786824`, 12/13 hier-relaxed cases from generation job `30786824`, 2/4 hier-exact cases from generation job `30786828`, 8/9 hier-relaxed cases from generation job `30786828`. All 193 checked scoring and generation requests reported zero cached tokens. The sample selects questions with discordant original grades and cannot estimate a population accuracy effect.

**Forcing the first disagreement on NVIDIA RTX A6000.** For each original question where hierarchy and BF16 differed in grade, both observed first tokens were forced at their common preceding history. Plain BF16 finished each branch. Both original grades were recovered in 5/6 hier-exact cases from generation job `30786825`, 9/13 hier-relaxed cases from generation job `30786825`. All 121 checked scoring and generation requests reported zero cached tokens. The sample selects questions with discordant original grades and cannot estimate a population accuracy effect.

**How many independent tasks support the optimizations?** The stock, W8 early, compressed-drafter and shared-prompt exact comparisons all reused the same 256 questions. Both 64-request serving panels were drawn from those 256; the two serving panels have disjoint IDs. The 128-task trained-drafter transfer is a subset of the 671-task extension. The 32 development questions and 276 calibration trajectories share zero IDs with the three evaluation panels. Holding one choice fixed within each experiment avoids tuning it on the timed tasks. Repeated use of these panels still makes a new corpus important before selecting a paper headline from many variants.

A joint bootstrap using the same resampled math and code tasks for all four comparisons gives the following simultaneous 95% intervals for exact completion-time speedup against each variant’s own direct DFlash control. The intervals cover these four named comparisons and condition on their allocations and method choices.

| Configuration | Speedup | Simultaneous interval |
|---|---:|---:|
| Stock | 1.174× | 1.131–1.220 |
| W8 early | 1.301× | 1.261–1.342 |
| INT4 trained drafter | 1.317× | 1.269–1.367 |
| Shared prompt pass | 1.309× | 1.266–1.354 |

### How much the math and code mix changes the result

These scenarios give each math or code request its observed domain-specific mean service time. They preserve the length distribution within GSM8K and HumanEval. The table gives the share of math requests needed for the hierarchy to reach the indicated speedup on a one-percentage-point grid. The supported range combines two paired-bootstrap lower bounds on direct time minus the target multiple of hierarchy time, one per domain, with a Bonferroni adjustment across the two domains. It is simultaneous across mixture shares for each specified GPU and target.

| GPU | Policy and target | Estimated math share | Supported math share |
|---|---|---:|---:|
| NVIDIA RTX A6000 | exact, 1.00× | 3–100% | 14–100% |
| NVIDIA RTX A6000 | exact, 1.10× | 35–100% | 64–100% |
| NVIDIA RTX A6000 | relaxed, 1.00× | all | all |
| NVIDIA RTX A6000 | relaxed, 1.30× | 40–100% | 66–100% |
| NVIDIA L40S | exact, 1.00× | all | 2–100% |
| NVIDIA L40S | exact, 1.10× | 16–100% | 48–100% |
| NVIDIA L40S | relaxed, 1.00× | all | all |
| NVIDIA L40S | relaxed, 1.30× | 17–100% | 30–100% |
| NVIDIA A100-SXM4-80GB | exact, 1.00× | none | none |
| NVIDIA A100-SXM4-80GB | exact, 1.10× | none | none |
| NVIDIA A100-SXM4-80GB | relaxed, 1.00× | 34–100% | 53–100% |
| NVIDIA A100-SXM4-80GB | relaxed, 1.30× | none | none |
| NVIDIA A100 80GB PCIe | exact, 1.00× | none | none |
| NVIDIA A100 80GB PCIe | exact, 1.10× | none | none |
| NVIDIA A100 80GB PCIe | relaxed, 1.00× | 34–100% | 51–100% |
| NVIDIA A100 80GB PCIe | relaxed, 1.30× | none | none |
| NVIDIA H200 | exact, 1.00× | none | none |
| NVIDIA H200 | exact, 1.10× | none | none |
| NVIDIA H200 | relaxed, 1.00× | none | none |
| NVIDIA H200 | relaxed, 1.30× | none | none |
| NVIDIA B200 | exact, 1.00× | none | none |
| NVIDIA B200 | exact, 1.10× | none | none |
| NVIDIA B200 | relaxed, 1.00× | none | none |
| NVIDIA B200 | relaxed, 1.30× | none | none |

Across 3 A6000 allocations, the estimated minimum math share for 1.1× exact ranged from 33% to 35%.

Across 2 A6000 allocations, the estimated minimum math share for 1.3× relaxed ranged from 40% to 44%.

Across 4 L40S allocations, the estimated minimum math share for 1.1× exact ranged from 16% to 26%.

Across 3 L40S allocations, the estimated minimum math share for 1.3× relaxed ranged from 16% to 23%.

The 50% scenario reconstructs each published equal-count completion-time ratio. These are batch-one service times on the two measured workloads. Per-launch results and all five mixture points were recorded in the excluded machine-readable results JSON.

### Choosing an engine for incoming requests

A6000 job `30793454` ran 32 waiting development requests through native direct DFlash at four batch sizes. Serial hierarchy used the same 4-bit replica with a dense or W8 draft vocabulary projection. Each engine order ran all 32 requests. Before timing, the eight-request smoke exercised native concurrency and included short generation limits, exact BF16 replay and request-ID checks.

| Engine | Requests in each submission | Forward order, s | Reverse order, s |
|---|---:|---:|---:|
| Exact hierarchy | 1 | 20.84 | 20.86 |
| W8 exact hierarchy | 1 | 19.22 | 19.11 |
| Stock direct DFlash | 1 | 22.62 | 22.64 |
| Stock direct DFlash | 2 | 17.83 | 17.90 |
| Stock direct DFlash | 4 | 11.58 | 11.54 |
| Stock direct DFlash | 8 | 7.05 | 7.05 |

Four was the smallest direct batch that drained the backlog at least 10% faster than W8 hierarchy in both orders. Two gave 1.07× averaged over orders, four gave 1.66× and eight gave 2.72×. Fixed submitted groups measure queue throughput. Job `30827448` tests latency for staggered arrivals with W8 direct at concurrency one or four against W8 early hierarchy.

On L40S, the matched W8 study advanced direct concurrency 4 to a separate 64-task confirmation in both orders. Its average request-throughput gain over serial W8 early hierarchy was **1.479×** (1.411–1.567, resampling 8 groups of eight).

RTX A6000 job `30827448` replayed identical 64-request arrival traces at 50% and 110% of the serial fixed-W8 pilot capacity (1.670 requests/s). The measured latency starts at the scheduled arrival and includes queueing. The ranges below span the two engine orders.

| Offered requests/s | Engine | Median latency, s | 95th percentile, s |
|---:|---|---:|---:|
| 0.835 | w8-early-hier | 0.84–0.84 | 3.15–3.15 |
| 0.835 | w8-direct-1 | 1.04–1.04 | 4.11–4.12 |
| 0.835 | w8-direct-4 | 0.66–0.66 | 2.29–2.30 |
| 1.837 | w8-early-hier | 7.04–7.10 | 9.67–9.74 |
| 1.837 | w8-direct-1 | 12.06–12.10 | 17.14–17.17 |
| 1.837 | w8-direct-4 | 0.79–0.79 | 2.47–2.52 |

The same requests and exponential gap sequence recur at both offered loads. Two engine orders measure reproducibility on this arrival trace. Production tail latency would require independent arrival traces and workload mixes.

Among the 38 light-load requests that arrived while both engines were idle in both orders, serial hierarchy was 1.20× faster than four-slot direct DFlash in the forward order and 1.20× in reverse. On the other 26, hierarchy/direct was 0.48× and 0.49×. A one-server first-come-first-served simulation, using the same tasks' service times from a different allocation, predicted median and p95 latency within 8.1% for both serial engines at both offered loads. The subset depends on this trace and the engines that were run.

A separate 64-task experiment then let each two-request group finish before starting the next. Gaps of 0, 0.5 and 1.5 times the first request’s previously measured isolated hierarchy time control how much work can overlap. The table compares the hierarchy with four-slot direct DFlash. It averages across engine orders and resamples whole request pairs.

| Relative gap | First request speedup | Second request speedup | Both requests, mean response speedup |
|---:|---:|---:|---:|
| 0.0 | 1.210× | 0.675× | 0.844× |
| 0.5 | 1.249× | 0.906× | 1.035× |
| 1.5 | 1.181× | 1.188× | 1.185× |

RTX A6000 job `30828097` enabled native grouped hierarchy with three draft rounds. The guard replayed each lane separately, including unequal token limits, rollback, and continued decoding.

| Workload | Group size | Baseline | Throughput gain over baseline | Matched four-request block interval |
|---|---:|---|---:|---:|
| 32 development | 2 | w8-direct-2 | 1.058× | 1.041–1.076 |
| 32 development | 2 | w8-early-hier | 1.109× | 1.025–1.217 |
| 32 development | 4 | w8-direct-4 | 0.968× | 0.861–1.053 |
| 32 development | 4 | w8-early-hier | 1.561× | 1.452–1.695 |
| 64 held-out | 2 | w8-direct-2 | 1.067× | 1.027–1.108 |
| 64 held-out | 2 | w8-early-hier | 1.049× | 0.989–1.115 |

The predeclared three-percent gain over both baselines qualified group size 2 in both orders.

On the same 32 two-request groups, the native two-lane hierarchy drained the group 1.049× faster than its own serial W8 control. Four-slot asynchronous direct drained a simultaneous pair 1.004× faster than its own serial W8 control. The ratio of those gains was 1.044 (paired interval 0.988–1.108, conditional on these allocations). The asynchronous run flushed the cache before each pair and reversed the request order within half the pairs. The native grouped run retained the cache between submissions. Thus this comparison also includes cache and API differences.

A separate CPU analysis asked whether prompt length and a known math/code workload could pick the faster single-request engine. On 256 original L40S tasks, a rule allowed one length split per domain and favored simpler rules within 1% of the fastest. It chose hierarchy for every request in exact and relaxed mode. Applying that rule to 256 disjoint tasks and repeating on a second L40S yielded zero improvement over the faster fixed engine both times. Even picking the fastest engine with hindsight on each of the 671 W8 tasks added only **4.4% exact and 2.8% relaxed** above always choosing hierarchy. This optimistic calculation ignores switching cost and extra device residency. The 3% rule for building a dispatcher was missed.

**The dynamic two-lane retry stopped before benchmarking.** Both runs exercised partner changes and continued decoding after rollbacks on the same physical A6000. The corrected-clock run failed its exact BF16 replay on HumanEval/10 at 0.50 nats against a 0.25 limit. Its error log recorded the method and prompt. At token position 18 (zero-based), two-slot direct and two-lane hierarchy switched which of two tokens they chose at the same history. The new two-lane completion matched the earlier direct completion for its first 36 tokens. Four-slot direct and serial hierarchy repeated their original sequences. All four arms passed the first run’s BF16 guard. These traces do not isolate the cause of the score change. The partial timings from the first attempt cannot establish a serving speedup.


### Where the runs live

Under the study's cluster scratch directory (`$state`), `runs/<job-id>` holds the smoke proofs, GPU identity, telemetry and per-prompt records. `q276-rebuild/qwen3_8b-replica-nvfp4-a16-q276-rebuilt` contains the parent replica, and `variants/q276-lmhead-w8` contains the smaller output-head variant. Their safetensors SHA-256 values begin `7bbfe3656360` and `dbd42cd3368e`. This repository preserves the reports, validation metadata, and figures (the raw evidence archive, full per-task `engaging-results.json` dump, and standalone patch were excluded from git due to size and privacy). The large model weights live on cluster scratch storage. The main six-method panels ran on the frozen source represented by commit `fb3f3f6`; each run records individual file hashes. New mechanism studies use isolated checkouts where needed.

### What can run on Engaging

The patch contains the Slurm jobs and their runbook in `tools/engaging/`. CPU jobs prepare the pinned serving and quantization environments and download weights. If the old q276 export is unavailable, the rebuild validates BF16 rollouts and a miniature GPTQ export before generating a separately labeled checkpoint from all 276 sequences.

The GPU gate runs BF16 AR, stock and relaxed DFlash, replica+DFlash, and exact and relaxed hierarchy. It repeats both hierarchy modes without trace instrumentation. Six calibration prompts cover ordinary decoding and one- and two-token limits. Trace commits must reproduce every visible token after prefill, including continuations after rejection. An independently launched BF16 scorer checks each token of the verified methods against its actual preceding sequence. A successful marker is bound to the Slurm job, GPU UUID, versions, code, checkpoint and manifests.

The main comparison measures paired generation time, token rate, length, cap hits and coverage. Separate jobs handle code grading, phase timing, early verification and the cost of drawing two continuations from a shared prefix. The panel and one-percentage-point quality criterion were fixed before any new model outputs. On 128 tasks, even zero observed discordances leaves that criterion unresolved with the conservative interval.

## How the upstream project evolved

DFlash already gets roughly five or six output tokens per expensive BF16 verification round on the L40S. The project inserts a weight-quantized copy of the target between DFlash and BF16. DFlash proposes a block, the replica keeps its own greedy prefix and supplies fresh features, and several such rounds fill a private buffer. BF16 checks the buffer in one causal pass. A rejection commits the surviving prefix and BF16's correction. Exact mode uses the verifier's argmax. Relaxed mode also accepts a candidate within a specified logit gap. The project’s intended rule preserves BF16's stop decision. [Reference decoder][ref] · [One-server implementation][worker]

- **From proposal to implementation.** The proposal centered on jointly varying head and replica precision on Qwen3.5-9B and Qwen3-8B. The code grew a reference decoder, packed-weight and on-policy calibration/distillation tools, a two-engine SGLang implementation, then a one-server plugin with all three models and separate KV storage. The reported GPU study centers on Qwen3-4B, 8B and 32B, BF16 or NVFP4 heads, and W4A16 or W4A4 replicas. The native drafter export is data-free. The 1-/2-bit reference code, proposed replica-conditioned head calibration, and Qwen3.5-9B do not have a corresponding full accelerated factorial result. The present contribution is the measured hardware/workload dependence of buffering. [Experiment ledger][log] · [Checkpoint preparation][prepare] · [Kernel support][support]
- **The engine mattered as much as the algorithm.** On L40S/8B the exact two-engine run reached 0.90× direct DFlash on 245 matched held-out prompts. The one-server version crossed 1×. A later optimization changed verify width, fill target, host/device synchronization and pipelining. Its reported 1.21× result used 31 calibration prompts. The held-out rows below come from the earlier implementation. [Held-out results][held] · [Optimization history][opt]
- **Replica fidelity mattered more than shrinking the drafter.** On-policy GPTQ beat data-free rounding in the tested setup. Enlarging the replica calibration set moved exact throughput from 1.09× to 1.14× to 1.16×. The first increase was predominantly on math. More GPTQ dampening, the tested mixed-activation configurations, a quantized drafter and prefill graph capture gave little or no additional gain. A larger fixed buffer often made the rejected suffix more expensive. A self-sizing buffer helped difficult natural-language prompts, and relaxing the outer check helped more than relaxing direct DFlash. [Experiment ledger][log]
- **The bottleneck has a measurable cost.** In the one-server L40S diagnostic a replica round took a median 14.6 ms, and a BF16 buffer check took 26.6 ms. Checking early must save nearly two replica rounds to pay for an additional check. A high per-token agreement rate still leaves substantial suffix waste. On HBM GPUs the replica round itself consumes much more of DFlash's time budget. The B200 kernel study points to the tall MLP down projection as a W4A16 bottleneck. Its repeated-matrix bandwidth is an effective rate for that microbenchmark. Validate whole-model savings before investing in a replacement kernel. [Trace and timing studies][upstream] · [Kernel measurements][gemm]

### Results recorded upstream

Values are hierarchy throughput divided by the comparison method's throughput. Intervals are the repository's paired prompt-bootstrap intervals. All L40S rows below used batch one, Qwen3-8B, a BF16 head, 255 matched prompts and a same-job DFlash comparison. One job per row does not measure variation across machines or launches. [Held-out table][held] · [Table builder][summary]

| L40S one-server setting | Tokens/s, hierarchy / DFlash | Ratio (95% interval) | GSM8K | HumanEval |
|---|---:|---:|---:|---:|
| Exact, original replica | 205.9 / 189.5 | 1.09× (1.05–1.12) | 1.11× | 1.02× |
| Exact, q276 | 214.7 / 188.9 | 1.14× (1.11–1.16) | 1.18× | 1.01× |
| Exact, q1k | 219.2 / 188.9 | 1.16× (1.13–1.19) | 1.20× | 1.04× |
| Relaxed, q276, δ = 1 | 281.2 / 209.5 | 1.34× (1.31–1.38) | 1.40× | 1.17× |

For B200/32B, exact reached 0.78× with the one-server engine. Relaxed two-engine decoding reached 1.02× (0.96–1.08) against relaxed DFlash across jobs. A10G/4B reached 0.94× exact. H100, H200 and A100 exact calibration results were also losses in the tested setups. On natural language, chat and translation show relaxed throughput gains on L40S, while QA, retrieval and summarization remain at or below parity. Those sets are ungraded. The adaptive translation result in the handoff is 1.18×. The paper table selects a different, partial fixed-buffer comparison at 1.25× on 36 prompts. [Held-out results][held] · [Natural-language table][nl] · [Experiment ledger][log]

There is also a strong simpler baseline for anyone willing to accept changed outputs. On 32B, **DFlash on the 4-bit replica with no BF16 check** ran at 585 tokens/s and passed 111/128 HumanEval problems in the repo’s accuracy study. The relaxed hierarchy ran at 422 tokens/s and passed 106/128. The former reproduced BF16 far less often. For a fidelity claim, measure the clear token disagreements avoided. For a task-quality claim, include this baseline on the same L40S prompts. [Accuracy and speed][accuracy]

The committed QuantSpec-style table contains **ten** model/GPU combinations, ranging from 1.91× to 2.93× in favor of the hierarchy. This compares against autoregressive drafting by a quantized replica, on calibration prompts. The project uses BF16 KV in these runs. The published QuantSpec method also uses a hierarchical quantized KV cache for long-context inference. Keep the qualifier “QuantSpec-style” and identify the cache and context length when reporting the result. [Project comparison][qs] · [QuantSpec paper][qspaper]

## Audit of the original repository

### The single-stream baseline has two different server settings

The recorded server arguments show that direct DFlash enables overlap scheduling and reserves a context of 1,088 tokens. The hierarchy disables overlap scheduling and reserves 1,280. Both expose the same 1,024-token application budget. On the fresh optimized L40S launch, exact direct DFlash spent 32.3 ms per request in server prefill versus 43.7 ms for hierarchy, yet its mean first-token latency was 56.3 ms versus 44.5 ms. Even after removing first-token time from each request, the hierarchy retained a 1.24× speedup overall and 1.07× on MBPP. Across the 189 requests with byte-identical output token sequences, it finished 1.26× faster. The latter subset was selected after generation.

These timings answer how the shipped configurations perform. A controlled experiment varies direct scheduler overlap and reserved context independently, picks on development prompts and then measures both the matching configuration and the tuned baseline on A6000 and L40S. The size of the algorithmic gain depends on that result.

### SGLang request counters mislabel hierarchy acceptance

The Engaging L40S exact smoke exposes an impossible native counter ratio. Across six requests the exported rows report 250 accepted and 150 proposed “replica” draft tokens. The request-matched worker trace shows what happened inside the plugin. It ran 46 inner rounds, sent 298 tokens to BF16 across ten outer checks, and BF16 accepted 258. The relaxed trace records 47 inner rounds, 289 tokens checked and 261 accepted. SGLang's native block accounting assumes a fixed-width DFlash step while the plugin returns a whole outer buffer. Use the request-matched trace for either verifier's acceptance or round count. Elapsed time, visible output IDs and task grades are measured independently. The portable `tools.engaging.trace_metrics` analyzer reconstructs the per-request and per-dataset counts and checks every visible token against its trace. The uninstrumented historical rows cannot reconstruct these internal counts.

### 1. Relaxed EOS differs by code path

I reproduced both directions on CPU. If EOS scores 5 and an ordinary candidate 4.5, relaxed DFlash can continue at δ = 1. Reversing their scores can make it stop early. The current hierarchy masks both cases. The pre-optimization one-server code underlying the headline allowed both paths to relax EOS. The historical 1.34× remains evidence for their common, more permissive implementation. The Engaging patch uses one stop-aware rule for both methods. The frequency and effect in the measured outputs are unknown. [Direct rule][directrule] · [Current hierarchy][outerrule] · [Earlier hierarchy][oldrule]

**Engaging change.** Both methods use the same stop-aware predicate and stop-ID set, with tests for both mismatch directions and multiple stop IDs. The matched runs record stop decisions and cap hits. For a fair optimized baseline, profile the relaxed direct path's separate vocabulary-wide argmax and max reductions.

### 2. The headline answers a different latency question from the proposal

The paper tables compute total tokens divided by total seconds on successful, nonempty, intersecting prompt IDs. For paired runs, latency speedup equals throughput ratio multiplied by direct output tokens divided by hierarchy output tokens. A 1.34× token-rate gain can coexist with unchanged completion time if answers grow 34%. An actual length effect has to be measured. The runner also generates the *same answer* as a warm-up immediately before timing each prompt. This permits prefix-cache reuse, particularly across repeated two-engine requests. The L40S studies used one timed repeat and a 1,024-token total context budget. The generic analysis already implements a paired latency ratio. [Table selection][selection] · [Warm-up loop][warmup] · [Paired latency analysis][latency] · [L40S study][study]

**Engaging change.** Each method warms on a separate prompt. The reports validate all scheduled IDs and record paired completion time, throughput, lengths, accuracy, cap hits and the source of the first-token measurement. A second full L40S launch rotated method order and reproduced all 256 outputs of each of the four direct/hierarchy arms. It measured 1.131× exact and 1.381× relaxed, versus 1.153× and 1.413× on the first card. Measurements of deliberate repeated-request caching would answer a separate deployment question.

### 3. Fidelity and accuracy evidence comes from different experiments

I recounted 165/256 exact token-identical outputs in the B200/32B two-engine run. Of 91 first differences, 68 scored at a tie on BF16 replay and the rest within about 0.25 nats. The repo reports 169/256 for a second BF16 run. That supports a near-tie explanation on 32B. It does not establish token identity or validate the current L40S plugin. On the L40S q276 exact pair, DFlash and hierarchy emitted identical sequences on only 51.2% of GSM8K and 90.6% of HumanEval prompts. For the relaxed L40S run the reported GSM8K scores are 118/127 hierarchy, 116/127 DFlash and 117/127 BF16. The committed per-task code grades cover 32B. There, δ = 1 and BF16 both passed 106/128, with two wins and two losses. My paired task bootstrap gave a difference interval of roughly −3.1 to +3.1 percentage points. Even equal totals leave the proposed one-point quality budget unresolved. [Divergence records][divdata] · [Grades][grades] · [Prompt comparisons][upstream]

**Engaging change.** The one-point quality budget and fresh panel were frozen before decoding. Code grading uses the timed completions. Independent BF16 replay scores every verified token at its actual history and includes a wrong-token control.

### 4. Replay can overstate buffer survival and mislocate a rejection

The decoder rejects a different token ID tied at the top at δ = 0. Replay treats every zero gap as accepted, even in rows it labels “measured.” A one-token CPU example produced actual accepted length 0 and replayed length 1. Several rejection, runner-up and branching studies use that recomputed location. Trace deduplication also uses (prompt length, completion length), which can merge distinct requests or retain two warm/timed versions if lengths differ. Counterfactual gaps describe the recorded histories only. [Replay and request mapping][replay] · [Study construction][studies]

**Engaging change.** New traces record argmax matches, stop flags and emitted IDs. The analyzer validates the measured acceptance decision and joins each trace to its request. Historical traces with ambiguous joins remain unsuitable for exact branching estimates. The new clustering analysis conditions on each request and buffer width.

### 5. The worker can commit past the remaining budget

The fill target respects the remaining budget, but the last round is clipped to graph width. Using the repo's CPU worker fixture, one token remaining and four accepted proposals advanced the worker by four. The client trims the completion to the requested limit. Extra work, KV advance and trace counts can therefore outlive the visible answer, particularly on cap hits. [Worker clipping][clipping] · [Client truncation][clientcut]

**Engaging change.** Every round clips to the remaining output budget. CPU and native-GPU checks cover short final rounds, rejection and the client-visible trace.

### 6. Checkpoint and method labels need provenance

The relaxed one-server plan records δ = 0, cap 32 and mode `head_to_replica`. The study environment actually selects δ = 1 and width 64. A different environment turns that same mode into an unverified replica. Similarly, q276 and q1k denote the size of the intended prompt pools. Checkpoint preparation defaults to the first 256 samples and the builder places math before code. Without the larger sample override, the default could omit all code from either pool. Git lacks the actual checkpoint provenance, so the actual training counts remain an open verification item. [Run plan][plan] · [Effective study][study] · [Sample order][quantcal] · [Preparation][prepare]

**Engaging change.** The rebuilt checkpoint records the actual 276 training IDs, token corpus, revision, and content hashes. Each timed configuration checks plugin activation, parameters and allocation identity against its smoke proof. The original checkpoint’s actual sample exposure remains unknown.

Two reporting corrections are inexpensive. The fidelity table tests whether a difference of float log-probabilities is strictly greater than 1.0. Applying the same 0.0001 tolerance already used for near-ties changes the δ = 1 count from **6 to 2**, and replica-only from **73 to 66**. The qualitative fidelity difference survives. Also, the paper-table script explicitly selects winning settings and some analyses maximize over partially observed rows. Repeated decisions informed by the 255-prompt panel make it a development panel for future comparisons. Preserve it for historical continuity and lock a fresh confirmation set. [Counting code][count] · [Raw differences][divdata] · [Paper-table selection][paper]

### Which low-margin tokens are worth branching on?

The historical exact L40S/q276 trace summaries let us estimate how often an extra branch would actually supply the BF16 correction. For each replica confidence range, I multiplied the observed rejection fraction by the fraction of rejected tokens for which BF16 chose the replica’s runner-up. The estimates below combine rounded published bins, weighted by how many positions were judged. [Archived trace aggregates](../../experiments/tables/analysis.json)

| Branch when the replica’s top-two gap is below | Share of judged positions flagged | Flagged positions where the runner-up supplies the correction | Share of all first rejections covered by the runner-up |
|---|---:|---:|---:|
| 0.25 nat | 1.0% | 30.5% | 28.6% |
| 0.50 nat | 2.6% | 22.5% | 55.3% |
| 1.00 nat | 5.7% | 13.4% | 72.3% |

Widening the threshold from 0.5 to 1.0 would more than double the flag rate for another 17 percentage points of rejection coverage. These historical counts stop at the first mismatch. A real implementation could also pay to branch in a suffix that BF16 later discards. The Engaging calibration experiment counts flags in those suffixes, records useful corrections per prospective flag, and tests rejection clustering by shuffling within each prompt and buffer-width group. Its request-level traces can be joined to actual outputs.

## Open research questions

1. **Can the verifier reproduce the reference decision at flagged histories?** The full-sequence checks below found discrepancies in plain BF16 and the exact hierarchy. Compare each flagged history across execution shapes and trace the worker’s own choice, including the A6000 stop-token case. A batch-invariant L40S experiment compares whole-sequence agreement and elapsed time for BF16, direct DFlash and hierarchy with identical FlashInfer settings and the radix cache disabled. It advances to the 256-problem panel if the hierarchy gains three exact matches on 32 development problems or improves to 32/32. The material distinction is whether the worker enforced its local rule, whether another BF16 graph agrees with that decision, and whether the resulting answer passes the task. [Pinned SGLang deterministic inference documentation](https://github.com/sgl-project/sglang/blob/a3f0bff5babfe18d3862e134449cd8fd11fcb84a/docs/docs/advanced_features/deterministic_inference.mdx)
2. **How much further can drafting cost fall?** The faster head retained an exact and relaxed completion-time advantage against direct DFlash with draft-only W8 on 256 fresh L40S tasks. Compare the next body-precision candidate against this optimized baseline, keeping the verifier in BF16. The native W4-head run missed its development threshold. A static 16,384-token draft vocabulary constructed from q276 covered only 92.9% of held-out HumanEval tokens and 96.3% of GSM8K tokens. Using all 1,043 verified calibration rollouts raised coverage to 95.8% on HumanEval, 97.6% on GSM8K and 98.0% on MBPP. HumanEval fell below the 97.5% minimum in both screens, so there was no static-shortlist GPU benchmark.
3. **Which deployment workloads benefit?** The same Qwen3-8B workload crossed from a win on A6000/L40S to a loss on H200. A three-device fit to the width-16 MLP projection costs predicts 0.92× exact and 1.11× relaxed on A100. On the locked 256-problem A100 panel, observed minus forecast was −0.043 exact and −0.081 relaxed. The learned drafter attached to q276 reached 1.43× stock direct by tokens/s, yet exact outer verification brought total time to 114.8 s versus 100.3 s for direct. The ensuing W8 scheduler comparison on those same problems tests whether a faster projection and early checks can reverse this result. The H200 FP8 kernel screen missed the promotion threshold. Compare single-stream completion time with actual batched direct DFlash when multiple requests are waiting. Separate first-token latency, accepted tokens per round, total completion time and tokens/s.
4. **How much quality can relaxation cost?** Read the paired task wins and losses from intermediate thresholds and both code benchmarks. The initial 128-problem panels have insufficient power to certify a one-point noninferiority margin. A separately locked 671-problem panel adds 279 GSM8K and 392 MBPP cases with disjoint IDs. Its first launch stopped after smoke because the configuration expected the original 128 tasks per domain. The replacement completed all six methods under the corrected gates. On the 671 tasks the W8 hierarchy finished **1.216× exact** (1.187–1.243) and **1.449× relaxed** (1.415–1.482) versus matched W8 direct DFlash. Exact math reached 1.275× and code 1.070×. Relaxed math reached 1.558× and code 1.222×. Distinguish a local one-nat logit tolerance from a guarantee about an entire answer.
5. **Can calibration buy longer accepted prefixes?** All five packed checkpoints passed native smoke. On 32 development problems, q531-math, q531-code, q786-mixed and q1043 had exact hierarchy speedups over q276 of 1.005×, 1.047×, 1.066× and 1.015×. The selection rule advances q786-mixed to 256 fresh tasks. Its relaxed hierarchy was slower at 0.951× on development. The q531-code exact trace accepted 78.9% of drafted tokens versus 75.2% for q531-math. The code-minus-math difference was 3.7 percentage points with a paired 95% interval from −1.7 to +9.1. The extra 255 math rollouts contain 57,585 generated tokens, versus 11,666 for the extra 255 code rollouts. This triggered the locked length-matched follow-up with 151 additions per domain and the same 64,315 total completion tokens. A third checkpoint retains the full math completions from precisely those 151 prompts.
6. **Which speculative branches repay their cost?** The measured 16-token second lane falls short of break-even at all three examined triggers. Examine whether already-generated, discarded suffixes can be reused at substantially lower cost. At the observed L40S medians, an unnecessary early BF16 check costs nearly two replica rounds. Require a measurable net gain before building a custom KV tree or implementing a more complex controller. [Upstream branch model][traces]

On the full fresh exact trace, a check rejected 211/412 times after a rejection and 145/405 after a full match. The difference was **15.4 percentage points** (8.3–23.1), with a one-sided within-request, width-banded permutation p = 0.0015. All 256 traced outputs reproduced the uninstrumented outputs. Lowering the cumulative-risk cap after a rejection was the fastest of six history-conditioned alternatives on development traces. Its modeled gain above the existing controller was only 1.010× on development and 1.005× on the complete fresh trace. This missed the 3% threshold for a live trial. Only 982 of 36,535 output positions matched a previously discarded exact suffix after correction (2.69%). Relaxed reuse covered 131 of 36,939 positions (0.35%). That fell below the locked 10% coverage criterion for implementing suffix reuse.

The upstream handoff also listed L4/4B held-out and B200/32B W4A4 relaxed runs, including K = 128. These address different model sizes. Recover the original raw files and checkpoint metadata where possible to reconcile the old paper tables. [Upstream remaining runs][pending]

### Overnight experiment queue

Scheduler snapshot from 2026-11-28 22:06 UTC. The state is Slurm’s account record. Scientific results above use completed artifacts and independent checks. CPU grade and replay job receipts are in the evidence archive.

| Experiment | Allocation and state | Decision |
|---|---|---|
| Direct DFlash scheduler on RTX A6000 | stock `30803341` completed, W8 `30808958` completed | Compare exact and relaxed hierarchy with the fastest development-selected same-precision direct baseline. |
| Trained drafter precision on RTX A6000 | development and conditional panel `30832127` completed, grades `30832128` completed | Select fixed or early verification with INT4 or BF16 learned layers and independently select direct precision. Confirm only when the compressed hierarchy wins on development. |
| Waiting requests | A6000 `30793454` completed, L40S W8 `30823073` completed | Time the full backlog at native direct batch sizes 1, 2, 4 and 8. On L40S, confirm the smallest batch winning by 10% in both orders. |
| Staggered requests on A6000 | open-loop panel `30827448` completed | Compare W8 direct at concurrency one and four with serial W8 early hierarchy at 50% and 110% of the serial calibration service rate. |
| Batched hierarchical verification | fixed-round pilot `30828097` completed | Verify individual request IDs, budgets, stops and rollbacks at concurrent two and four before timing; confirm only a 3% win versus both W8 controls in both orders. |
| Shared prompt computation | padded pilot `30811772` completed, documents `30811776` completed, short tasks `30823555` completed, state sources `30823927` completed, pinned ROUGE CPU grade `30835174` completed | Check natural document ROUGE-L, short-task grades and full-token replay. Cross replica KV and drafter hidden features with both production endpoints. |
| Quantized DFlash layers and draft width | precision `30803097` completed, width `30809119` completed, independent replay `30828261` completed | Select each engine’s fastest eligible precision and width on development data, then report matched held-out speed and grades. |
| Packed 1-bit and 2-bit learned MLPs | kernel screen `30830843` completed | Gate the repository’s 1-bit and 2-bit codebooks on independent numerical controls and actual L40S INT4 Marlin timings. |
| Calibration | q786 confirmation `30818690` completed, q427 pack `30818752` completed, q427 timing `30818754` completed | Separate calibration-domain composition from token exposure. Compare q786 with q276 on the fresh tasks. |
| 4B transfer | L40S `30800984` completed, W8 pilot `30816304` completed, W8 confirmation `30826506` completed | On tied embeddings the extra W8 head costs memory. Advance if it wins by 3% on development with neither domain below 0.95×. |
| 4B on L4 | original gate `30800986` failed, independent oracle `30831229` completed, kernel recovery `30825010` failed, corrected counter source `30845025` completed | The original gate stopped at a plain-BF16 discrepancy. Require the same tolerance under the new kernel configuration before timing. |
| A100 and B200 | SXM W8 `30812755` completed, PCIe panel `30820199` completed, SXM replay `30820198` completed, B200 native `30835214` completed | Test the hardware crossover using reported device SKUs. Verify that the B200 model and layer benchmarks actually use the same native FP4 kernel. |
| Whole-sequence identity | low-margin fallback `30813597` completed, batch-invariant kernels `30818449` completed, 671-task replay `30829600` completed | Retain all frozen first-difference and full-sequence controls. Promote invariant kernels only on the locked development rule. |
| Cache and numerical effects on A6000 | future-token controls `30801842` completed, native prefix replay and interrupted HF replay `30831144` failed, corrected segmented KV replay `30837905` completed, order and tracing `30810479` completed, cache priming `30830483` completed | Separate effects of future tokens, prefix construction, launch order and instrumentation using the recorded histories. |
| Task-level first-token interventions | A6000 `30809615` completed, L40S `30816875` completed | Force each first disagreement, finish under ordinary BF16, verify zero cache hits, and grade both continuations. |
| Dynamic two-lane serving | A6000 pilot and timing `30841980` failed, grades `30841982` cancelled | Replay rollback and changing lane partners before measuring two-lane hierarchy against direct at both two and four slots under staggered arrivals. |
| Independent 671-task W8 discrepancy | BF16 shapes `30836685` completed, full-order worker attribution `30836687` completed | Recheck the relaxed 4-nat math event and other flagged tokens on their actual histories, with original full-order native tracing. |
| Causal masking and replay shape | same-shape suffix interventions `30840647` completed | Hold input length fixed while replacing the complete future suffix, then separate hidden-state and vocabulary-projection effects across BF16 and FP32. |
| B200 calibrated FP4 activations | q276 calibrated W4A4 pack `30842106` completed, matched B200 pilot and conditional panel `30842107` completed, grades `30842108` completed | Gate the calibration on a tiny export, then time and grade both checkpoint formats under the same CuTe-DSL backend. |
| Output horizon on intact documents | L40S matched caps `30835358` completed | Hold document and engine context fixed, reverse launch order, and compare short/long caps with native token replay. |
| Two-request spacing on A6000 | controlled pairs `30834889` completed, grades `30834993` completed | Drain each pair, then vary the second request timing at zero, half and 1.5 times the first request’s isolated service. |
| Shared prefill with trained INT4 drafting | short pilot and conditional panel `30833660` completed, grades `30833661` completed | Cross fixed/early verification with ordinary/seeded prompt state; grade the 128-task confirmation if the seeded arm clears its development gate. |
| Peak device residency | L40S native profile `30832566` failed, sampler lifecycle retry `30846343` completed | Validate continuous memory sampling with a known CUDA allocation and report startup, warmup, cold request and post-request memory. |

## Engaging hardware and audit scope

Engaging provides the actual RTX A6000. Live Slurm inventory listed it as `gpu:rtx_a6000` on a preemptable GPU partition. The allocation returned the NVIDIA RTX A6000 device name. Engaging also advertises L40S, A100, H100, H200, L4 and B200. Device type, driver compatibility and allocation availability all matter. The A6000 has 48 GB GDDR6 and 768 GB/s rated bandwidth. The L40S has 48 GB GDDR6 and 864 GB/s. Both accelerated the 16-row W4A16 MLP and the matched benchmark. [MIT inventory][inventory] · [MIT scheduler][scheduler] · [NVIDIA RTX A6000][a6000] · [NVIDIA L40S][l40]

The original audit covered revision `767ec7026af68ab4486ce3e667c89aab17864dd4`, ten commits beyond `main`, across the reference decoder, quantization, native workers, tests, benchmark, analysis, 75 plans and 95 study variants. Its 383 tests passed before changes. Archived 32B fidelity and grading results were checked from committed per-task records. The original L40S latency records and packed replica were unavailable in accessible storage. The Engaging measurements use a separately rebuilt, hashed checkpoint and save all timed requests. The integrated changes in this repository and the committed summary artifacts allow independent inspection (the raw evidence tarball, full per-task `engaging-results.json` dump, and standalone patch were excluded from git due to size and privacy). [Repository root][repo] · [Validation JSON](validation.json)

[accuracy]: ../../experiments/tables/accuracy.json
[held]: ../../experiments/tables/heldout.json
[upstream]: ../../HANDOFF.md
[ref]: ../../decoding.py#L26-L50
[worker]: ../../sglang_plugin/tinyml_sglang/worker.py
[log]: ../../experiments/LOG.md
[prepare]: ../../sglang_engine/prepare.py
[support]: ../../sglang_engine/support.py
[gemm]: ../../experiments/tables/gemm_bench_b200.json
[summary]: ../../tools/summarize.py#L555-L594
[nl]: ../../experiments/tables/nl40.json
[qs]: ../../experiments/tables/p_quantspec.json
[directrule]: ../../sglang_plugin/tinyml_sglang/worker.py#L204-L220
[outerrule]: ../../sglang_plugin/tinyml_sglang/worker.py#L1051-L1118
[selection]: ../../tools/summarize.py#L51-L76
[warmup]: ../../run.py#L117-L251
[latency]: ../../analysis.py#L53-L111
[study]: ../../experiments/studies/study.hc.l40s-hier-k64-q276-d1.toml
[divdata]: ../../experiments/tables/divergence_heldout_32b.json
[grades]: ../../experiments/tables/humaneval_grades.jsonl
[replay]: ../../tools/analyze.py#L212-L330
[studies]: ../../tools/analyze.py#L345-L437
[clipping]: ../../sglang_plugin/tinyml_sglang/worker.py#L1013-L1038
[clientcut]: ../../sglang_engine/cycle.py#L250-L317
[plan]: ../../experiments/plans/evalL_relaxed_pair_plan.jsonl
[quantcal]: ../../tools/build_quantcal.py#L49-L85
[count]: ../../tools/summarize.py#L434-L464
[paper]: ../../tools/paper.py#L35-L73
[onpolicy]: ../../onpolicy.py#L115-L159
[traces]: ../../experiments/tables/analysis.json
[pending]: ../../HANDOFF.md#L671-L690
[launch]: ../../sglang_engine/launch.py#L171-L189
[pins]: ../../requirements-gpu.txt
[repo]: ../../
[opt]: ../../experiments/LOG.md
[oldrule]: ../../sglang_plugin/tinyml_sglang/worker.py#L662-L684
[qspaper]: https://proceedings.mlr.press/v267/tiwari25b.html
[capability]: https://developer.nvidia.com/cuda/gpus
[inventory]: https://orcd-docs.mit.edu/running-jobs/available-resources/
[scheduler]: https://orcd-docs.mit.edu/running-jobs/overview/
[a40]: https://www.nvidia.com/en-us/data-center/a40/
[a6000]: https://www.nvidia.com/content/dam/en-zz/Solutions/products/workstations/nvidia-rtx-a6000-datasheet.pdf
[l40]: https://www.nvidia.com/en-gb/data-center/l40s/
[dispatch]: https://github.com/sgl-project/sglang/blob/a3f0bff5babfe18d3862e134449cd8fd11fcb84a/python/sglang/srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a16_nvfp4.py#L65-L89
[procure]: https://orcd.mit.edu/news/orcd-newsletter-january-2026
