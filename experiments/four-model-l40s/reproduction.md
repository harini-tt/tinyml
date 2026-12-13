# Four-model L40S measurement methods

From the repository root, `bash reproduce.sh models` prints the tuned Standard comparison from saved measurements. `bash reproduce.sh figures` generates the tables and plots offline. See the [results guide](README.md#read-the-results) for the baselines and [experiment summary](experiment-1-summary.md) for per-model estimates and confidence intervals.

The four-model measurements used model-specific checkpoints and serving changes. The [pilot patch](retest.patch) records the one-server studies against `575f88aa7ab124ec11ad7af42f19e35721824d3b`. The tuned comparison used the paper runner at `2c6db57` with the [transfer changes](tuned-transfer.patch). These sources document the measurements; the release CLI runs live inference only for Qwen3-8B.

## Paired pilot results

Each model ran eight shared prompts per benchmark at batch size 1 with a 256-token generation cap. STEVE used an in-process BF16 verifier and a 48-token buffer. The pilot speedup is STEVE generation throughput divided by DFlash throughput. GSM8K used numeric exact match and HumanEval used the original execution tests on an isolated CPU. First-turn chat has no task grade.

| Model | GSM8K speedup | GSM8K correct DFlash → hierarchy | HumanEval speedup | HumanEval passed DFlash → hierarchy | Chat speedup |
|---|---:|---:|---:|---:|---:|
| Qwen3-8B | 2.08× | 5/8 → 6/8 | 1.03× | 8/8 → 8/8 | 0.65× |
| Qwen3-4B | 2.01× | 5/8 → 6/8 | 0.79× | 5/8 → 5/8 | 0.37× |
| Llama 3.1 8B | 1.60× | 7/8 → 6/8 | 0.99× | 3/8 → 3/8 | 0.58× |
| Gemma 4 12B | 1.00× | 2/8 → 2/8 | 1.36× | 8/8 → 8/8 | 0.50× |

The [pilot metrics](pilot-results.json) also include elapsed-time ratios, exact output agreement and generated tokens per BF16 check. The [output audit](audit_outputs.py) distinguishes pairs where neither method hit the cap. Generated tokens include corrections and bonuses, so this measure differs from accepted candidate tokens per check.

## Locked panel and full splits

The [locked panel](locked-panel-results.md) contains 128 GSM8K, 128 HumanEval and 40 first-turn MT-Bench prompts. The [panel builder](prepare_locked_panel.py) checks the math/code and chat manifest hashes. The [split map](full-split-map.json) records pinned sources, prompt IDs and calibration overlaps.

The full evaluation reused those 296 pairs and added 1,267 prompts in two disjoint shards. Each model completed 1,319 GSM8K, 164 HumanEval and 80 first-turn MT-Bench pairs. Excluding known calibration overlaps across all checkpoint builds leaves a common 1,255-prompt subset. Each shard paired both methods on the same L40S at batch size 1 with a 4,096-token context, a 2,048-token generation cap and exact verification at buffer size 48.

Completion-time speedup divides total DFlash time by total STEVE time on the same prompts. Throughput speedup divides STEVE tokens per second by DFlash tokens per second. A separate trace pass measured accepted candidates per BF16 call, excluding correction and bonus tokens. The [panel](summarize_locked_panel.py) and [full-split](summarize_full_extension.py) analyses check pairing and replay agreement. Every traced sequence matched its timed STEVE output.

For comparison, a separate Qwen3-4B L40S study used the 256 math and code prompts with q276 calibration instead of the pilot’s 32 sequences. Its exact completion-time speedup at buffer size 48 was 0.98× (paired 95% interval 0.94–1.02). This estimate is separate from the four-model results.

## Tuned batch-size-1 follow-up

The Standard panel comprises 128 prompts each from GSM8K, HumanEval and MBPP plus 80 first-turn MT-Bench prompts. The five configurations were stock DFlash, tuned exact DFlash, exact STEVE, tuned relaxed DFlash and relaxed STEVE. Both relaxed methods used one nat of slack. The [tuned table](experiment-1-tuned-table.tex) compares exact STEVE with stock DFlash and relaxed STEVE with tuned relaxed DFlash.

STEVE used an INT4 drafter, a W8 replica vocabulary projection and shared BF16 prefill. Exact verification used a 48-token buffer with early verification; relaxed verification used a 64-token buffer. Llama retained its trained 10-token draft block. Gemma kept its tied input embedding, a separate packed replica projection and independent translations for the two sliding-window KV allocations. Checks verified the shared prefill and copied cache rows before timing.

## Serving diagnostics

For Qwen3-4B, the paired pilot disabled scheduler overlap only on the hierarchical server. Separate diagnostics tested eager drafting, Triton attention and cache write bounds. The bounds checks synchronized the GPU, so their timings do not enter the comparisons. Gemma used restored processor and configuration metadata and Triton extend attention for the verifier.

Initial context checks generated 83 tokens on Qwen3-8B, 73 on Llama and 85 on Gemma. They exercised both methods but did not reach the generation cap or context boundary. The panel configuration reserves at least 4,160 cache slots for a 4,096-token context plus 64 slots of server headroom.
