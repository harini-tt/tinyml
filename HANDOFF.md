# Handoff: hierarchical speculative decoding

The [Engaging experiment handoff](experiments/engaging/handoff.md) summarizes the replicated GPU benchmarks, correctness fixes, and remaining experiments. The [technical report](experiments/engaging/technical-report.md) documents the detailed measurements and links the [validation metadata](experiments/engaging/validation.json) (the raw evidence tarball and full per-task `engaging-results.json` dump were excluded from git due to size and privacy).

## 0. Two lines of work, merged on 2026-11-28

This branch holds two sets of experiments on the same idea. **This file** covers the
runs on Modal (the Modal hillclimb branch): L40S, A10G, L4, A100, H100, H200 and B200,
Qwen3-4B, 8B and 32B, and the trace studies. **The Engaging handoff** linked above
covers the cluster experiments branch on the MIT Engaging cluster: RTX A6000, L40S,
A100, H200, B200 and L4, with a patched worker, quantized DFlash layers and a shared
prompt pass. Numbers quoted here from the Engaging work are copied from its handoff and
report; they were not re-run on Modal.

**Where both measured the same thing, they agree.**

| Quantity | Modal (this file) | Engaging |
| --- | --- | --- |
| L40S, Qwen3-8B, exact, hierarchy vs DFlash | 1.14x to 1.16x on 255 held-out prompts | 1.15x (1.11x to 1.19x) on 256 |
| L40S, relaxed at 1.0 | 1.34x (1.31x to 1.38x) | 1.41x (1.37x to 1.46x), stop tokens protected |
| 4-bit replica alone vs BF16 on the L40S | 2.57x | 2.57x |
| B200, Qwen3-8B, exact | 0.52x (calibration prompts) | 0.53x (0.51x to 0.54x) |
| Against the QuantSpec-style scheme | 1.9x to 3.0x on nine GPU and model pairs | 2.67x on the A6000 |
| Checking earlier when the replica is unsure | +5% modelled from traces (Study 12) | +4.6% to +5.7% measured on 256 L40S prompts |
| More quantization data for the replica | 1.16x with 1,044 prompts against 1.14x with 276 | 0.99x with 786 against 276 |
| Share of two-way forks that would be used | 19% to 26% (Study 13) | 14% to 20% |
| The replay counted BF16 ties as accepted | found and fixed (LOG 70) | found and fixed (its report, audit item 4) |

**What the Engaging work adds, and what it supersedes here.**

- *The A6000 prediction held:* 1.13x exact and 1.33x relaxed. Section 5 of this file
  only predicted it.
- *The best measured configuration is theirs.* On the L40S an 8-bit draft-side output
  projection with early checks gives 1.30x exact; 4-bit learned DFlash layers in the
  hierarchy against 8-bit ones in tuned DFlash give **1.32x exact and 1.61x relaxed**;
  sharing BF16's prompt pass adds another 1.09x to 1.12x. The headline numbers in
  sections 1 and 3 of this file (1.16x and 1.34x) are the plain configuration.
- *Qwen3-4B wins on the L4:* 1.21x exact and 1.45x relaxed with batch-invariant
  FlashInfer and the radix cache off. This file's 4B rows (0.94x on the A10G, 0.97x on
  the L4) used the stock settings and a replica quantized on 32 sequences.
- *Worker fixes.* The step could commit past the remaining token budget, and the two
  relaxed paths treated stop tokens differently. Both are fixed in the merged plugin.
- *Early checks do not help the relaxed rule* (0.96x there). Section 10's planned
  `risk` runs are therefore only worth running with the exact rule, and the exact
  ones are already answered by the row in the table above.
- *A caution that applies to both sets:* DFlash on the 4-bit replica with no BF16
  check is the fastest method within one point of BF16's accuracy. The hierarchy's
  claim is BF16's own output, not accuracy.

**What this file adds to the Engaging work.**

- *Ties as a lever, not only a correctness detail.* A fifth of the exact check's
  rejections are tokens level with BF16's best logit. Keeping them
  (`TINYML_HIER_DELTA=0.0001`) models at +5% (section 6). Not yet run on any GPU.
- *Why the gain is what it is:* the cost model that reproduces measured runs within 3%
  (Study 12), the price of a branch (Study 13), how far a better replica can go
  (Study 15), and why code and math differ (Study 11).
- *Qwen3-32B on the B200 and H200,* including the relaxed runs that reach parity.

Read this first if you are picking the project up. It is organised so that you can stop
after any section:

1. [Summary](#1-summary): the idea and the verdict in one screen.
2. [The algorithm](#2-the-algorithm): what runs, and the words used below.
3. [Results today](#3-results-today): the numbers to quote.
4. [What has been tried](#4-what-has-been-tried): every direction, with its outcome.
5. [How the algorithm behaves](#5-how-the-algorithm-behaves): studies of buffers,
   rejections and time, with tables that `tools/analyze.py` rebuilds.
6. [Where more speedup over DFlash can come from](#6-where-more-speedup-over-dflash-can-come-from):
   ranked, with the evidence and the expected size of each.
7. [How to read a number](#7-how-to-read-a-number), [where everything is](#8-where-everything-is),
   [how to run](#9-how-to-run-an-experiment), [jobs in flight](#10-jobs-in-flight),
   [pitfalls](#11-pitfalls).

The one-line-per-experiment record, including everything that did not work, is
`experiments/LOG.md` (73 entries; "LOG 34" below means entry 34).

## 1. Summary

**Idea.** DFlash, a small block drafter, already makes BF16 decoding about 4 times
faster. We put a 4-bit copy of the target model (the *replica*) between the drafter and
BF16: the replica checks the drafter's proposals cheaply and fills a buffer, and BF16
verifies the whole buffer in one pass.

**Verdict so far.** Measured against DFlash under the same acceptance rule, on prompts
the replica was not quantized on:

- It wins in one regime: a GPU with slow memory (L40S) on math and code prompts.
  Exact check **1.09x to 1.16x** depending on how the replica was quantized, relaxed
  check **1.34x**, with BF16's accuracy.
- With a relaxed check it is also ahead on chat (1.15x) and translation (1.18x) on the
  L40S, and level on the B200 with Qwen3-32B (1.02x).
- With an exact check it loses everywhere else: fast-memory GPUs (0.52x to 0.84x), small
  models (0.91x to 0.97x) and natural-language prompts (0.59x to 0.72x).
- It is 1.9x to 3.0x faster than the other way of using a 4-bit copy (a QuantSpec-style
  scheme, where the replica drafts token by token) on every GPU tried.

**Why the gain is small.** Three facts, each measured in section 5:

1. DFlash leaves little to remove. BF16 already runs only once per 5 to 6 tokens.
2. The replica is not cheap enough. A draft round checked by the replica costs about
   half of one checked by BF16 on the L40S and about three quarters on the B200,
   because the drafter and per-round overhead do not shrink with 4-bit weights. That
   caps the gain at about 1.4x to 1.6x on the L40S and 1.0x to 1.1x on the B200 even if
   BF16 never rejected a token (Studies 1 and 12).
3. One rejection discards the rest of the buffer. BF16 agrees with about 98.6% of
   replica tokens on held-out prompts, yet keeps only 65% of each 52-token buffer and
   keeps fewer than half of all buffers whole (Study 3). That takes the L40S from its
   ceiling to 1.1x. A fifth of those rejections are ties inside BF16 itself: the
   replica's token has exactly BF16's best logit (Study 6).

**Biggest levers** (section 6): stop rejecting BF16's own ties and check earlier when
the replica is unsure (together modelled to take the L40S from 1.14x to about 1.25x,
with output that is exact up to ties; ready to run, not yet measured), make the replica
agree with BF16 more often, above all on code, and make the replica's round cheaper.

## 2. The algorithm

Three models decode one request together:

1. **Drafter** (DFlash, about 1 GB): proposes a block of 16 tokens in one pass.
2. **Replica** (the target model with 4-bit NVFP4 weights): checks the block in one
   pass, keeps the longest prefix that matches its own greedy choice and adds one token
   of its own. That is one *round*; it yields 5 to 6 tokens. Rounds repeat until the
   *buffer* holds K tokens (K is 32 to 96) or the answer ends.
3. **Target** (BF16): scores the whole buffer in one pass (a *check*) and keeps the
   longest prefix it accepts, plus its own token at the first position it rejects.
   Everything after a rejection is discarded and drafted again.

Plain DFlash is the same loop without the replica: every round is checked by BF16.

Acceptance rules:

- **Exact:** BF16 keeps a token only if it is BF16's own top choice. The output is then
  BF16's greedy output, up to ties in BF16's own logits.
- **Relaxed (delta):** BF16 also keeps a token it scores within `delta` logits of its
  top choice. Results use delta 1.0. DFlash can be given the same rule, and every
  relaxed comparison here does that.

Buffer size and acceptance rule are separate settings. A large buffer does not relax
anything; it only makes a rejection more expensive, which is why relaxing helps the
hierarchy more than it helps DFlash.

Two replicas exist: *weight-only* (4-bit weights, BF16 activations; BF16 agrees with it
more) and *4-bit activations* (also quantizes activations; faster on the B200 only).

Two engines run the algorithm:

- **Two-server** (`sglang_engine/`): one SGLang server holds the drafter and replica,
  another holds BF16, and a Python loop passes buffers between them over HTTP.
- **One-server** (`sglang_plugin/`): an SGLang plugin loads BF16 as a third model inside
  the drafter-and-replica server and runs the whole cycle in one scheduler step. It is
  the faster engine and the one to use.

Words used below: *calibration prompts* are the 32 prompts the first replica was
quantized on; *held-out prompts* are 256 others (128 GSM8K, 128 HumanEval);
*agreement* is the share of replica tokens BF16 accepts, counted up to the first
rejection in each buffer.

## 3. Results today

All speeds are batch size 1, greedy decoding, on math and code prompts (GSM8K and
HumanEval) unless a row says otherwise. "vs DFlash" compares speedups over the plain
BF16 run measured in the same job. **Unless a row says "held-out", it was measured on
the 31 calibration prompts, which favours the hierarchy (section 7, rule 4); treat
those as upper bounds.**

| Setup | Rule | Hierarchy vs DFlash | Status |
| --- | --- | --- | --- |
| L40S, Qwen3-8B, one server | exact | **1.09x** on 255 held-out prompts (95% interval 1.05x to 1.12x) | solid: both methods in one job (`evalL_pair`). On the 31 calibration prompts the same comparison gives 1.31x. |
| L40S, Qwen3-8B, one server, replica quantized on 276 other prompts | exact | **1.14x** on 255 held-out prompts (1.11x to 1.16x) | solid: both methods in one job (`evalL_pair_q276`). GSM8K 1.18x, HumanEval 1.01x. The replica is `qwen3_8b-replica-nvfp4-a16-q276`. |
| L40S, Qwen3-8B, one server, optimized plugin (commit `e30ffb4`) | exact | 1.21x on the 31 calibration prompts (223.1 against 183.7 tokens/s; GSM8K 1.27x, HumanEval 1.08x) | reported by the plugin's author on one machine; calibration prompts only, not yet run on held-out prompts |
| The same, replica quantized on 1,044 other prompts (256 of them code) | exact | **1.16x** on 255 held-out prompts (1.13x to 1.19x) | solid: one job (`evalL_pair_q1k`). GSM8K 1.20x, HumanEval 1.04x. The replica is `qwen3_8b-replica-nvfp4-a16-q1k`. |
| The same with GPTQ dampening 0.05 | exact | 1.15x on 255 held-out prompts (1.12x to 1.18x) | no real change from the row above (`evalL_pair_q276d5`) |
| L40S, Qwen3-8B, two servers | exact | 0.90x on 245 held-out prompts (0.86x to 0.94x) | a loss (`evalL_main2`, cut short); it was 1.10x on the calibration prompts. Only the one-server engine wins held-out. |
| L40S, Qwen3-8B, one server, 276-prompt replica | relaxed | **1.34x** relaxed DFlash on 255 held-out prompts (1.31x to 1.38x) | solid: both methods in one job (`evalL_relaxed_pair`). GSM8K 1.40x, HumanEval 1.17x. GSM8K correct: hierarchy 118, relaxed DFlash 116, BF16 117 of 127. Separate jobs with the older replica gave 1.32x. |
| B200, Qwen3-32B, two servers | relaxed | 1.02x relaxed DFlash on 255 held-out prompts (0.96x to 1.08x) | parity. GSM8K 1.15x, HumanEval 0.79x. Accuracy 118 of 127 (= BF16) against 115 for relaxed DFlash. |
| B200, Qwen3-32B | exact | 0.78x (one server), 0.53x to 0.62x (two servers), held-out | a loss |
| H200 32B; H100, A100, H200, B200 8B | exact | 0.52x to 0.84x, calibration prompts only | losses |
| A10G, Qwen3-4B, one server | exact | 0.94x on 254 held-out prompts (0.89x to 0.98x) | a loss (`eval4_a10`); BF16 keeps 23 of every 33.5 replica tokens |
| A10G and L40S, Qwen3-4B, two servers | exact | 0.92x, 0.91x, calibration prompts only | losses |
| L4, Qwen3-4B, two servers | exact | 0.97x, calibration prompts only | level; relaxed is 4.58x BF16 against 3.74x for exact DFlash (relaxed DFlash was not run there) |
| Chat, summarization, QA, retrieval | exact | 0.59x to 0.72x on the L40S with 40 prompts per set (translation 0.97x); about 0.5x at 32B | losses |
| Natural-language sets, L40S | relaxed | chat 1.15x (1.03x to 1.31x), translation 1.18x (1.10x to 1.27x); summarization 0.97x, QA 0.90x, retrieval 0.88x | 40 prompts per set (`r40L_*`), two servers, self-sizing buffer; no accuracy score for these sets |

What holds everywhere:

- **Against a QuantSpec-style scheme** the hierarchy is 1.9x to 3.0x faster on all nine
  GPU and model combinations.
- **The exact hierarchy keeps BF16's output.** On 256 held-out prompts (Qwen3-32B) it
  matches BF16 token for token on 165. Two BF16 runs match each other on 169, because
  BF16 logits tie at the top. The 4-bit replica alone matches on 50. Where the exact
  hierarchy differs, BF16 scored the two tokens within 0.25 nats (one logit step); the
  replica alone picks a token BF16 scored more than 1 nat lower in 73 outputs.
- **Benchmark accuracy does not separate the methods.** BF16, the hierarchy and the bare
  replica all score within a few prompts of each other on GSM8K and HumanEval.

The results page (a private Claude artifact owned by the repository owner; ask them for
the link) shows only the favourable results, as a paper would. Its source is
`tools/page/index.html` and its data is `experiments/tables/p_*.json`.

## 4. What has been tried

Each row is one direction, its outcome, and where the detail is.

**Acceptance rule**

| Tried | Outcome | Detail |
| --- | --- | --- |
| Exact check | Wins only on the L40S with Qwen3-8B on math and code | section 3 |
| Relaxed check, delta 0.25 to 1.0 | The hierarchy gains 33% to 45%, DFlash 6% to 23%; this is the hierarchy's best setting | LOG 4, 25, 26, 32, 50 |
| Cost of relaxing | GSM8K and HumanEval accuracy unchanged. Outputs drift: 123, 104, 91 of 256 identical to BF16 at delta 0.25, 0.5, 1.0 (165 exact). The first differing token is up to 1.25 nats below BF16's choice at delta 1.0 | LOG 5, 29, 31 |
| Relaxed DFlash as the baseline | Needed for a fair comparison. At delta 1.0 it once ran an answer to the length limit and crashed its server | LOG 25, 46 |

**Replica**

| Tried | Outcome | Detail |
| --- | --- | --- |
| Weight-only against 4-bit activations | Weight-only is better with an exact check (agreement 99.2% against 97.9%), slower per round on the B200 | LOG 8, 24 |
| Mixed replicas: BF16 activations into some layers only | No sweet spot. Agreement and speed both land between the two pure replicas | LOG 18, 48 |
| Quantizing on 276 prompts outside both test sets, not 32 | Helps: 1.09x to 1.14x held-out. GSM8K gains, HumanEval does not (only 20 code prompts were in the set) | LOG 51 |
| Data-free rounding (RTN) for the weight-only replica, not on-policy GPTQ | Worse: agreement about 98.3% to 98.6% and 0.97x DFlash on the L40S; on-policy GPTQ gives about 99.35% and 29% fewer BF16 checks | commit `8c48f90` |
| Stronger GPTQ dampening (0.05, default 0.01) | No measurable change: 1.15x against 1.14x | LOG 61 |
| Quantizing on 1,044 prompts, 256 of them code (MBPP) | A little more: 1.16x, and HumanEval moves for the first time (1.01x to 1.04x). Returns are shrinking: 1.09x, 1.14x, 1.16x for 32, 276, 1,044 | LOG 64 |
| Marlin weight-only kernel on the B200 | Slower than the default kernel there (9.6 against 8.0 ms a step) | LOG 12 |

**Buffer policy**

| Tried | Outcome | Detail |
| --- | --- | --- |
| Buffer sizes 16 to 160 | Best is 48 to 64 on the L40S and 64 to 96 on the B200; longer buffers lose more to rejections | LOG 22 |
| Self-sizing buffer (grows after acceptances, shrinks after a rejection) | Doubles the exact speed on natural-language prompts (still behind DFlash); costs nothing on math and code with an exact check, 7% with a relaxed one | LOG 37, 38 |
| Verifying early when the replica is unsure (top-two gap under 0.5) | Helps the 4-bit-activation replica on the B200 (317 against 270 tokens/s); no gain on the L40S (1.07x against 1.09x), because every extra BF16 pass costs about two BF16 steps | LOG 34, 41 |
| Verifying early on accumulated risk (`TINYML_HIER_RISK_CAP`): each token adds `1 - gap / margin`, check when the sum passes a cap | Built and CPU-tested in commit `e30ffb4`; not yet measured on a GPU. Study 12's replay is the cheap way to pick the cap first | section 9 |
| Re-using the rest of a buffer after BF16 corrects a token | Ruled out without building it: the continuation changes after a correction (Study 8) | LOG 59 |
| Branching at unsure tokens, so BF16 can switch branch | Not built, and not worth building first. A free branch at every unsure token models at 1.30x to 1.40x on the L40S (0.86x to 0.94x on the B200, Study 12), but a branch an engine can run, one fork per buffer at its real cost, models at 1.06x to 1.20x: no better than a check schedule that needs no branch (1.20x, Study 13) | LOG 58, 60, 68 |
| Keeping a token that ties with BF16's best logit (`TINYML_HIER_DELTA=0.0001`) | Found in the traces, not yet run: 21% to 24% of the exact check's rejections are such ties. Modelled at +5% on the L40S and the B200 (Study 12). Studies `l40s-ties-k48-q1k` and `l40s-ties-k48-q1k-risk` are ready | LOG 71 |

**Engine**

| Tried | Outcome | Detail |
| --- | --- | --- |
| Two servers and a Python loop | Works everywhere, but each buffer costs a separate BF16 request (23 ms at 32B against 13 to 14 ms in-graph) | LOG 9, 13 |
| Synchronous inner server | +6% at a 32-token buffer, nothing at 64 | LOG 10 |
| All three models in one SGLang server (plugin) | +33% at 8B on the B200; turns the L40S from 0.90x into 1.09x on held-out prompts. Does not slow stock DFlash | LOG 14, 15, 20, 21, 30 |
| Prefill graph for BF16 in the one-server engine | No effect; now off by default | LOG 11, 33 |
| Optimized one-server step: verify width K (not K + 1), buffer target K - 8 (not K - 16), commit kept on the GPU with one scalar sync, each round's summary copied back while the next round is prepared (`TINYML_HIER_PIPELINE`) | 1.21x DFlash on the L40S calibration prompts (1.20x without the pipelining), reported by its author. Not yet on held-out prompts; every number elsewhere in this document is from the engine before it | commit `e30ffb4` |
| NVFP4 drafter | No measurable change | LOG 22, 23 |

**Hardware, models and prompts**

| Tried | Outcome | Detail |
| --- | --- | --- |
| L4, A10G, L40S, A100, H100, H200, B200 with Qwen3-4B, 8B, 32B | The dividing line is memory type: run alone, the replica is 2.3x to 2.6x faster than BF16 on GDDR cards and 1.0x to 2.0x on HBM cards. Only the L40S with 8B wins | LOG 17, 36, 43, 53, 55 |
| Qwen3-4B through the one-server engine on the A10G | Still a loss on held-out prompts (0.94x): the 4B replica loses a third of every buffer | LOG 62 |
| Chat, translation, summarization, question answering, retrieval, long-form | Agreement is 89% to 97% (99% on math and code); exact loses, relaxed wins on chat and translation on the L40S | LOG 16, 37, 39 |
| Kernel benchmark on the B200 | The weight-only kernel reads the tall MLP down projection at 1.7 TB/s against 5.9 for BF16 (1.3 TB/s at 8B shapes); that one shape is the whole gap to the faster replica | LOG 42 |
| Re-laying that weight out as a wide one | 1.9x at 1 row, only 1.25x at the 16 rows used; not wired in | LOG 45 |

**Baselines and measurement**

| Tried | Outcome | Detail |
| --- | --- | --- |
| QuantSpec-style scheme through our harness and inside SGLang | About the same; tables use the faster | LOG 19 |
| Does the BF16 check buy accuracy? | No on GSM8K and HumanEval; it buys the same output as BF16 | LOG 6, 7, 29 |
| Measuring on the calibration prompts | Favours the hierarchy: 1.31x there, 1.09x held-out | LOG 47 |
| First prompt of a run | Pays a cold start on some GPUs even after a warm-up; dropped everywhere | LOG 40 |
| Fitting "fixed cost plus cost per token" across benchmarks | Withdrawn; it mixes prompts with different acceptance | LOG 28 |

## 5. How the algorithm behaves

What the studies below say, in order of how much each matters:

- **The ceiling is low (Studies 1 and 12).** If BF16 never rejected a token, the exact
  hierarchy would be 1.4x to 1.6x DFlash on the GDDR cards (L4, A10G, L40S), 1.0x to
  1.2x at Qwen3-32B on the H200 and B200, and 1.0x with Qwen3-8B on the A100 and H100. On
  those last four nothing done to the replica or the buffer can produce an exact-check
  win; only a cheaper replica round can.
- **Most of each buffer is lost, even at high agreement (Studies 2, 3, 11).** Held-out
  on the L40S, BF16 keeps 65% of a full 52-token buffer and keeps 44% of buffers whole.
  At Qwen3-32B on the B200 it keeps 61%. On natural-language prompts it rejects one
  token in 14.
- **Relaxing recovers the buffer, and how much is known before running it (Study 3).**
  Each check records BF16's gap at every position, so any threshold can be replayed on
  an exact run. On the L40S: 65% kept exact, 71% when ties are kept, 81% at 0.25, 88% at
  0.5, 92% at 1.0, 95% at 2.0. A real run at 1.0 kept 92.3%, the same as the replay.
- **Rejections are small disagreements, and a fifth are not disagreements at all
  (Study 6).** BF16's logits are coarse: at their usual size they move in steps of
  0.125 to 0.25, so two tokens often share its best logit. In 21% of rejections on the
  L40S (24% on the B200) the replica's token is one of those two and BF16's argmax
  simply returned the other. In 54% BF16's choice is at most 0.25 ahead, in 84% at
  most 1.0. That is why a threshold of 0.25 already recovers half of the loss, and why
  keeping ties is free accuracy-wise: every token still has BF16's highest logit.
- **The replica knows where it will be rejected (Study 5).** Tokens whose replica
  top-two gap is under 0.5 are 2.6% of tokens and 58% of rejections on the L40S; under
  1.0, 5.7% of tokens and 80%. When BF16 rejects, its token is the replica's second
  choice 86% to 94% of the time.
- **Rejections come in bursts (Study 4).** The chance that a token is the first one
  rejected falls from 2.5% in positions 1 to 8 of a buffer to 0.6% in positions 49 to 64
  (3.1% to 1.1% at 32B). A buffer that starts right after a rejection is in a hard
  stretch, which is why a buffer that shrinks after a rejection helps on hard prompts.
- **A corrected buffer cannot be salvaged (Study 8).** After the first token where BF16
  and the replica differ, the next token is still the same in only 12% to 24% of cases.
  So the tail must be redrafted, or the alternative must already exist (branching).
- **What a better schedule, kept ties or a branch could give (Study 12).** Replayed on
  the L40S trace with a cost model: the 48-token buffer of the headline run is 1.15x
  (measured 1.14x; the model is within 3% of every run it can be checked against);
  checking right after an unsure token once the buffer holds 16 is 1.20x; keeping ties
  1.17x to 1.20x; both together 1.25x; a two-way branch at unsure tokens, if it were
  free to draft, 1.30x to 1.40x; no rejections 1.56x. At 32B on the B200 the same rows
  are 0.75x (measured 0.78x), 0.78x, 0.75x to 0.79x, 0.82x, 0.86x to 0.94x and 1.02x.
  Early checks were measured here only on calibration prompts (+3% to +17% on the
  B200, LOG 34 and 41). The Engaging runs measured them on 256 fresh L40S prompts:
  +4.6% to +5.7% with the exact rule, which is what this replay predicts, and a loss
  (0.96x) with the relaxed rule (section 0).
- **A branch that has to be paid for is worth much less (Study 13).** The free-branch
  rows above fork at every unsure token. An engine can hold one fork per buffer, and the
  first unsure token of a buffer is the one BF16 rejects only about one time in four. On
  the L40S that models at 1.19x if the second sequence is free and 1.06x to 1.12x if a
  round with two sequences costs 1.2 to 1.4 times a round with one; with a check at a
  second unsure token, 1.15x to 1.20x. The early-check schedule alone models at 1.20x
  to 1.21x.
- **The drafter's disagreement marks risky tokens but adds nothing to the schedule
  (Study 14).** The replica's own tokens, where the drafter had proposed something
  else, are 15% of tokens and 61% of rejections. The replica's top-two gap already says
  most of this: a rule built from measured rejection rates by gap and by who chose the
  token, fitted on half the prompts and replayed on the rest, models at 1.21x, the same
  as the simple rule. The check schedule tops out near 1.2x on the L40S whatever the
  rule. The drafter is also no tie-breaker: at a near-tie BF16 sides with the replica's
  first choice about three times in five whether or not the drafter did, so letting the
  replica keep the drafter's token there would add rejections.
- **How far a better replica can go (Study 15).** A replica that never lost a token
  BF16 prefers by more than 1.0 logit would remove 16% of rejections and add about
  0.05x; never by more than 0.5, 28% and 0.10x. The other half of the rejections are
  BF16 preferences of 0.25 or less, ties included, which no 4-bit copy can be expected
  to reproduce. For those the choice is between keeping ties, a small relaxed
  threshold, and living with them.
- **A BF16 check costs 1.8 replica rounds on the L40S (LOG 65).** Median times in the
  one-server engine: a round 14.6 ms, a check 26.6 ms, BF16's prompt pass 27.1 ms.
- **The win is on long answers (Studies 9 and 10).** Held-out on the L40S the hierarchy
  is faster on 90% of GSM8K prompts (234-token answers, 1.18x) but 60% of HumanEval
  prompts (67 tokens, 1.01x). Its median HumanEval prompt is 1.14x faster; a minority of
  short, rejected answers pulls the total down to 1.01x.
- **A larger quantization set helped GSM8K only (Study 9).** Going from 32 sequences to
  276 prompts moved GSM8K from 1.11x to 1.18x and left HumanEval where it was; the 276
  held 20 code prompts.
- **A round keeps 5 to 6 of 16 drafted tokens (Study 7).** On the L40S 14% of rounds keep
  no draft at all and 7% keep all 16.

Rebuild the tables with `python tools/analyze.py` after `tools/sync.sh RUN` (section 9).
The traces behind Studies 3 to 7, 11 and 12 were recorded before commit `e30ffb4`, when a
64-token buffer was checked once it held 49 tokens; it is now checked at 56.

<!-- analysis:start (generated by tools/analyze.py; edit the script, not this block) -->

### Study 1. Time per token, and the most the hierarchy could gain

Exact check, two-server engine, calibration prompts, so every row is measured the same way. DFlash pays one BF16-checked round per few tokens. The hierarchy pays a cheaper replica-checked round, plus one BF16 pass per buffer. *Ceiling* is DFlash's time per token divided by the hierarchy's if BF16 never rejected a token; *measured* includes rejections. Where the ceiling is near 1 no engine work or better replica can make the exact hierarchy win.

| Setup | BF16 step | Round checked by BF16 | tokens kept | Round checked by replica | tokens kept | BF16 buffer check | tokens sent | Ceiling | Measured |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L4 · Qwen3-4B | 33.3 ms | 48.8 ms | 5.5 | 27.4 ms | 5.4 | 62.8 ms | 49.2 | 1.4x | 0.97x |
| A10G · Qwen3-4B | 19.1 ms | 28.5 ms | 5.5 | 15.6 ms | 5.3 | 38.5 ms | 50.5 | 1.4x | 0.93x |
| L40S · Qwen3-8B | 19.1 ms | 27.9 ms | 5.9 | 14.8 ms | 5.6 | 34.8 ms | 52.1 | 1.43x | 1.09x |
| A100 · Qwen3-8B | 11.3 ms | 16.6 ms | 5.9 | 12.8 ms | 5.6 | 26.3 ms | 52.2 | 1.01x | 0.73x |
| H100 · Qwen3-8B | 6.5 ms | 9.1 ms | 5.9 | 6.8 ms | 5.7 | 15.1 ms | 52.1 | 1.04x | 0.77x |
| H200 · Qwen3-32B | 17.7 ms | 21.7 ms | 5.0 | 15.2 ms | 4.9 | 39.0 ms | 69.5 | 1.18x | 0.81x |
| B200 · Qwen3-32B | 10.7 ms | 13.8 ms | 5.1 | 10.3 ms | 5.1 | 27.0 ms | 73.1 | 1.13x | 0.78x |

Runs: `a100_8b`, `a10_4b_direct`, `a10_4b_hier`, `direct_32b_cal`, `h100_8b`, `h200_direct`, `h200_hier`, `hc4_a16_32b`, `l40s_8b`, `l4_4b_direct`, `l4_4b_hier2`.

### Study 2. How much of a buffer BF16 keeps

Two-server engine. *Sent* is the replica-approved tokens in one BF16 check; *kept* is the prefix BF16 accepts. One rejection discards everything after it, so a per-token agreement near 99% still loses a large share of each buffer.

| Setup | Check | Prompts | Buffer | Sent per check | Kept per check | Kept | Checks with a rejection | Tokens per rejection |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L40S · Qwen3-8B | Exact | 31 calibration | 64 | 52.1 | 38.8 | 74.5% | 34.3% | 113 |
| L40S · Qwen3-8B | Exact | 245 held-out | 64 | 55.0 | 33.4 | 60.7% | 53.1% | 63 |
| L40S · Qwen3-8B, natural language | Exact | 199 unseen | 64 | 17.6 | 9.6 | 54.2% | 67.8% | 14 |
| L40S · Qwen3-8B, natural language | Relaxed, delta 1.0 | 199 unseen | 64 | 33.6 | 24.5 | 73.0% | 40.7% | 60 |
| B200 · Qwen3-32B, weight-only replica | Exact | 255 held-out | 96 | 73.6 | 37.1 | 50.4% | 61.7% | 60 |
| B200 · Qwen3-32B, 4-bit-activation replica | Exact | 255 held-out | 64 | 54.0 | 25.2 | 46.7% | 67.0% | 38 |

Runs: `eval32_a16`, `eval32_hier`, `evalL_main2`, `l40s_8b`, `r40L_adapt`.

### Study 3. The same buffers under other acceptance thresholds

One-server engine, full buffers only. Each BF16 check records, for every buffer position, how far BF16's best logit is above its logit for the replica's token. The prefix kept under a threshold is everything before the first gap above it, so one run answers all thresholds for the buffers it sent. Rows marked *measured* are the threshold the run actually used; the others are replays. *0, ties kept* is the exact check that also keeps a token whose logit equals BF16's best (a gap of 0, which the exact engine rejects when BF16's argmax returned the other token of the tie).

| Run | Threshold (delta) | Buffer | Full buffers | Tokens kept | Kept | Buffers kept whole | Measured |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L40S · Qwen3-8B, math and code, exact | 0 (exact) | 51.9 | 928 | 33.4 | 64.4% | 44.3% | yes |
| L40S · Qwen3-8B, math and code, exact | 0, ties kept | 51.9 | 928 | 36.6 | 70.6% | 52.7% | replay |
| L40S · Qwen3-8B, math and code, exact | 0.25 | 51.9 | 928 | 42.0 | 80.9% | 69.4% | replay |
| L40S · Qwen3-8B, math and code, exact | 0.5 | 51.9 | 928 | 45.4 | 87.5% | 80.2% | replay |
| L40S · Qwen3-8B, math and code, exact | 1.0 | 51.9 | 928 | 47.8 | 92.1% | 87.5% | replay |
| L40S · Qwen3-8B, math and code, exact | 2.0 | 51.9 | 928 | 49.3 | 95.0% | 92.1% | replay |
| L40S · Qwen3-8B, math and code, relaxed delta 1.0 | 1.0 | 52.7 | 670 | 48.6 | 92.2% | 87.5% | yes |
| L40S · Qwen3-8B, math and code, relaxed delta 1.0 | 2.0 | 52.7 | 670 | 49.7 | 94.3% | 91.0% | replay |
| B200 · Qwen3-32B, math and code, exact | 0 (exact) | 51.5 | 938 | 31.5 | 61.1% | 40.1% | yes |
| B200 · Qwen3-32B, math and code, exact | 0, ties kept | 51.5 | 938 | 35.1 | 68.1% | 50.2% | replay |
| B200 · Qwen3-32B, math and code, exact | 0.25 | 51.5 | 938 | 43.2 | 83.8% | 73.6% | replay |
| B200 · Qwen3-32B, math and code, exact | 0.5 | 51.5 | 938 | 46.5 | 90.2% | 84.4% | replay |
| B200 · Qwen3-32B, math and code, exact | 1.0 | 51.5 | 938 | 48.7 | 94.5% | 90.7% | replay |
| B200 · Qwen3-32B, math and code, exact | 2.0 | 51.5 | 938 | 50.1 | 97.2% | 95.5% | replay |

Runs: `trace32b`, `traceL2_q276`, `traceL_q276_d1`.

### Study 4. Where in the buffer the first rejection falls

Exact check, full buffers. *Share* is of all first rejections; *per token* is the chance that a token in that range is the first one rejected, among buffers that reached it. A flat per-token rate means the replica does not drift as the buffer grows: a longer buffer is riskier only because it is longer.

| Run | Buffer positions | First rejections | Share | Per token |
| --- | --- | --- | --- | --- |
| L40S · Qwen3-8B, math and code, exact | 1 to 8 | 172 | 33.3% | 2.56% |
| L40S · Qwen3-8B, math and code, exact | 9 to 16 | 102 | 19.7% | 1.8% |
| L40S · Qwen3-8B, math and code, exact | 17 to 32 | 144 | 27.9% | 1.55% |
| L40S · Qwen3-8B, math and code, exact | 33 to 48 | 85 | 16.4% | 1.14% |
| L40S · Qwen3-8B, math and code, exact | 49 to 64 | 14 | 2.7% | 0.58% |
| B200 · Qwen3-32B, math and code, exact | 1 to 8 | 203 | 36.1% | 3.06% |
| B200 · Qwen3-32B, math and code, exact | 9 to 16 | 112 | 19.9% | 2.05% |
| B200 · Qwen3-32B, math and code, exact | 17 to 32 | 138 | 24.6% | 1.57% |
| B200 · Qwen3-32B, math and code, exact | 33 to 48 | 85 | 15.1% | 1.2% |
| B200 · Qwen3-32B, math and code, exact | 49 to 64 | 24 | 4.3% | 1.12% |

Runs: `trace32b`, `traceL2_q276`.

### Study 5. Which tokens BF16 rejects, and whether it takes the replica's second choice

Exact check. Tokens are grouped by the replica's own top-two logit gap (how sure it was). *Second choice* is the share of rejections where BF16's token was the one the replica ranked second: those are the rejections a two-way branch at that token would survive. *Discarded* is the replica-approved tokens thrown away after each rejection.

| Run | Replica top-two gap | Share of tokens | Rejected by BF16 | Share of rejections | BF16 took the second choice | Discarded per rejection |
| --- | --- | --- | --- | --- | --- | --- |
| L40S · Qwen3-8B, math and code, exact | under 0.25 | 1.0% | 36.6% | 26.3% | 93.4% | 32.7 |
| L40S · Qwen3-8B, math and code, exact | 0.25 to 0.5 | 1.6% | 27.1% | 31.5% | 93.3% | 30.6 |
| L40S · Qwen3-8B, math and code, exact | 0.5 to 1 | 3.1% | 9.9% | 22.3% | 90.5% | 30.4 |
| L40S · Qwen3-8B, math and code, exact | 1 to 2 | 5.7% | 2.7% | 11.1% | 86.2% | 36.8 |
| L40S · Qwen3-8B, math and code, exact | 2 to 4 | 8.5% | 1.0% | 6.3% | 90.9% | 31.8 |
| L40S · Qwen3-8B, math and code, exact | 4 or more | 80.2% | 0.0% | 2.5% | 76.9% | 32.2 |
| B200 · Qwen3-32B, math and code, exact | under 0.25 | 1.3% | 34.9% | 29.9% | 95.2% | 32.4 |
| B200 · Qwen3-32B, math and code, exact | 0.25 to 0.5 | 2.2% | 24.5% | 34.5% | 92.3% | 32.0 |
| B200 · Qwen3-32B, math and code, exact | 0.5 to 1 | 4.1% | 8.4% | 22.6% | 92.1% | 33.8 |
| B200 · Qwen3-32B, math and code, exact | 1 to 2 | 6.9% | 2.0% | 8.9% | 84.0% | 31.7 |
| B200 · Qwen3-32B, math and code, exact | 2 to 4 | 9.7% | 0.4% | 2.8% | 93.8% | 33.1 |
| B200 · Qwen3-32B, math and code, exact | 4 or more | 75.8% | 0.0% | 1.2% | 57.1% | 28.7 |

Runs: `trace32b`, `traceL2_q276`.

### Study 6. How far off the replica's token was when BF16 rejected it

Exact check. The gap is BF16's best logit minus its logit for the replica's token. BF16 logits move in steps of 0.125 to 0.25 at these magnitudes. In the first row the gap is 0: the replica's token has exactly BF16's best logit and BF16's argmax returned another token with the same one. The second row is a difference of one or two steps. This is what a relaxed threshold forgives.

| Run | BF16 gap at the rejection | Share of rejections |
| --- | --- | --- |
| L40S · Qwen3-8B, math and code, exact | 0: the two tokens tie | 20.7% |
| L40S · Qwen3-8B, math and code, exact | up to 0.25 | 33.2% |
| L40S · Qwen3-8B, math and code, exact | 0.25 to 0.5 | 17.7% |
| L40S · Qwen3-8B, math and code, exact | 0.5 to 1 | 12.7% |
| L40S · Qwen3-8B, math and code, exact | 1 to 2 | 6.7% |
| L40S · Qwen3-8B, math and code, exact | 2 to 4 | 6.1% |
| L40S · Qwen3-8B, math and code, exact | 4 or more | 2.9% |
| B200 · Qwen3-32B, math and code, exact | 0: the two tokens tie | 24.2% |
| B200 · Qwen3-32B, math and code, exact | up to 0.25 | 40.9% |
| B200 · Qwen3-32B, math and code, exact | 0.25 to 0.5 | 13.9% |
| B200 · Qwen3-32B, math and code, exact | 0.5 to 1 | 8.5% |
| B200 · Qwen3-32B, math and code, exact | 1 to 2 | 6.4% |
| B200 · Qwen3-32B, math and code, exact | 2 to 4 | 3.9% |
| B200 · Qwen3-32B, math and code, exact | 4 or more | 2.1% |

Runs: `trace32b`, `traceL2_q276`.

### Study 7. What one BF16 check is made of

One-server engine, all checks including the short last one of each request. A round drafts 16 tokens; the replica keeps a prefix and adds one of its own.

| Run | Replica rounds per check | Tokens per round | Rounds that kept no draft | Rounds that kept all 16 | Sent per check | Committed per check |
| --- | --- | --- | --- | --- | --- | --- |
| L40S · Qwen3-8B, math and code, exact | 8.1 | 5.8 | 14.3% | 7.1% | 46.3 | 32.2 |
| L40S · Qwen3-8B, math and code, relaxed delta 1.0 | 7.6 | 5.9 | 13.5% | 7.7% | 45.1 | 42.2 |
| B200 · Qwen3-32B, math and code, exact | 9.4 | 4.9 | 17.8% | 2.8% | 45.9 | 30.7 |

Runs: `trace32b`, `traceL2_q276`, `traceL_q276_d1`.

### Study 8. After BF16 corrects a token, the rest of the old buffer is useless

For each prompt where BF16 alone and the replica alone first differ, the tokens after that point are compared position by position. If they often matched, a rejected buffer's tail could be re-checked instead of redrafted. They do not: once one token differs the continuation differs.

| Model and prompts | Prompts that diverge | Next token still equal | Next 5 equal | Mean tokens reusable |
| --- | --- | --- | --- | --- |
| Qwen3-8B, math and code | 17 | 23.5% | 17.6% | 4 |
| Qwen3-8B, natural language | 79 | 15.2% | 8.9% | 1.0 |
| Qwen3-32B, math and code | 23 | 13.0% | 13.0% | 1.7 |
| Qwen3-32B, natural language | 82 | 12.2% | 7.3% | 1.1 |

Runs: `mix8_a16`, `regime32_replica`, `regimeL_replica`, `replica_baselines_32b_cal`.

### Study 9. Per prompt: how often the hierarchy is the faster one

One-server engine, exact check, DFlash and the hierarchy in the same job on the same held-out prompts. *Ratio* is total tokens over total time; *faster on* counts prompts.

| Setup | Benchmark | Prompts | Mean answer tokens | Hierarchy vs DFlash | Faster on | Median prompt | Same output as DFlash |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L40S · Qwen3-8B, replica quantized on 32 sequences | GSM8K | 127 | 234 | 1.11x | 80.3% of prompts | 1.14x | 51.2% |
| L40S · Qwen3-8B, replica quantized on 32 sequences | HumanEval | 128 | 67 | 1.02x | 64.1% of prompts | 1.16x | 90.6% |
| L40S · Qwen3-8B, replica quantized on 276 prompts | GSM8K | 127 | 234 | 1.18x | 89.8% of prompts | 1.19x | 51.2% |
| L40S · Qwen3-8B, replica quantized on 276 prompts | HumanEval | 128 | 67 | 1.01x | 60.2% of prompts | 1.14x | 90.6% |

Runs: `evalL_pair`, `evalL_pair_q276`.

### Study 10. Speed against answer length

Same runs as Study 9, prompts grouped by the length of DFlash's answer.

| Setup | Answer tokens | Prompts | Hierarchy vs DFlash |
| --- | --- | --- | --- |
| L40S · Qwen3-8B, replica quantized on 32 sequences | 0 to 63 | 86 | 1.07x |
| L40S · Qwen3-8B, replica quantized on 32 sequences | 64 to 127 | 51 | 1.06x |
| L40S · Qwen3-8B, replica quantized on 32 sequences | 128 to 255 | 70 | 1.12x |
| L40S · Qwen3-8B, replica quantized on 32 sequences | 256 or more | 48 | 1.07x |
| L40S · Qwen3-8B, replica quantized on 276 prompts | 0 to 63 | 86 | 1.06x |
| L40S · Qwen3-8B, replica quantized on 276 prompts | 64 to 127 | 51 | 1.08x |
| L40S · Qwen3-8B, replica quantized on 276 prompts | 128 to 255 | 70 | 1.18x |
| L40S · Qwen3-8B, replica quantized on 276 prompts | 256 or more | 48 | 1.14x |

Runs: `evalL_pair`, `evalL_pair_q276`.

### Study 11. Buffers by prompt set

One-server engine, exact check, every BF16 check of the traced run. The last two columns split the rejections by how much BF16 preferred its own token: not at all (a tie, Study 6) and by at most 0.25. On GSM8K most rejections are of that kind; on HumanEval most are real disagreements, so code is where a more faithful replica has the most to give and where keeping ties gives the least.

| Run | Prompt set | Checks | Sent per check | Kept | Checks with a rejection | Tokens per rejection | Rejections that are ties | Rejections with a BF16 gap of 0.25 or less |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L40S · Qwen3-8B, math and code, exact | GSM8K | 850 | 48.3 | 71.4% | 44.2% | 78 | 26.3% | 66.2% |
| L40S · Qwen3-8B, math and code, exact | HumanEval | 334 | 41.1 | 60.8% | 43.4% | 57 | 6.2% | 22.1% |
| B200 · Qwen3-32B, math and code, exact | GSM8K | 883 | 48.9 | 66.0% | 49.4% | 65 | 29.6% | 78.4% |
| B200 · Qwen3-32B, math and code, exact | HumanEval | 311 | 37.7 | 64.6% | 40.5% | 60 | 5.6% | 19.0% |

Runs: `trace32b`, `traceL2_q276`.

### Study 12. Other check schedules and branching, replayed on the same token streams

Exact check. A trace fixes what the replica drafts and where BF16 rejects, so any rule for *when* to check can be replayed on it (`simulate` in `tools/analyze.py`). Time is modelled as rounds times the measured time of a replica round plus checks times the measured time of a BF16 check (`COSTS`), and plus each request's two prompt passes, and compared with DFlash's measured time per token on the same prompts. The first row replays the schedule that was traced, a 64-token buffer; *buffer target 33* is the 48-token buffer of the headline L40S run and *buffer target 17* the 32-token buffer of the B200 run. Checked against measured speeds, the model is within 3%: L40S traced run 4.83 ms a token modelled and 4.81 measured, 48-token buffer 1.15x modelled and 1.14x measured; B200 traced run 3.87 ms and 3.95, 32-token buffer 0.75x and 0.78x. The branch rows assume the second branch costs nothing to draft: they are the most a two-way branch could give, not a forecast (Study 13 charges for it). *Ties kept* keeps a token whose logit equals BF16's best (`TINYML_HIER_DELTA=0.0001`).

| Run | Schedule | Sent per check | Committed per check | Discarded | Modelled time per token | Modelled vs DFlash |
| --- | --- | --- | --- | --- | --- | --- |
| L40S · Qwen3-8B, math and code, exact | As run: check at the buffer target | 47.5 | 32.2 | 32.1% | 4.83 ms | 1.1x |
| L40S · Qwen3-8B, math and code, exact | Buffer target 17 | 20.4 | 17.5 | 14.2% | 4.75 ms | 1.11x |
| L40S · Qwen3-8B, math and code, exact | Buffer target 33 | 33.8 | 25.9 | 23.5% | 4.61 ms | 1.15x |
| L40S · Qwen3-8B, math and code, exact | Buffer target 97 | 83.6 | 42.5 | 49.1% | 5.88 ms | 0.9x |
| L40S · Qwen3-8B, math and code, exact | Also check after a token with replica gap under 0.5 | 26.6 | 22.9 | 14.1% | 4.39 ms | 1.21x |
| L40S · Qwen3-8B, math and code, exact | The same, once the buffer holds 16 | 31.5 | 25.8 | 18.0% | 4.39 ms | 1.2x |
| L40S · Qwen3-8B, math and code, exact | The same with gap under 0.25, once the buffer holds 16 | 39.0 | 29.1 | 25.4% | 4.58 ms | 1.16x |
| L40S · Qwen3-8B, math and code, exact | Two-way branch at gap under 0.5, branch drafted for free | 46.5 | 38.1 | 18.1% | 4.06 ms | 1.3x |
| L40S · Qwen3-8B, math and code, exact | Two-way branch at gap under 1.0, branch drafted for free | 45.8 | 40.8 | 10.9% | 3.77 ms | 1.4x |
| L40S · Qwen3-8B, math and code, exact | Keep a token level with BF16's best (ties kept) | 47.1 | 34.5 | 26.9% | 4.51 ms | 1.17x |
| L40S · Qwen3-8B, math and code, exact | Ties kept, and check after a gap under 0.5 once the buffer holds 16 | 31.5 | 26.9 | 14.8% | 4.24 ms | 1.25x |
| L40S · Qwen3-8B, math and code, exact | No rejections at all (the ceiling) | 45.5 | 45.5 | 0.0% | 3.39 ms | 1.56x |
| B200 · Qwen3-32B, math and code, exact | As run: check at the buffer target | 47.0 | 30.7 | 34.7% | 3.87 ms | 0.69x |
| B200 · Qwen3-32B, math and code, exact | Buffer target 17 | 19.7 | 16.7 | 15.1% | 3.53 ms | 0.75x |
| B200 · Qwen3-32B, math and code, exact | Buffer target 33 | 33.3 | 24.7 | 25.8% | 3.6 ms | 0.74x |
| B200 · Qwen3-32B, math and code, exact | Buffer target 97 | 83.9 | 39.3 | 53.2% | 5.02 ms | 0.53x |
| B200 · Qwen3-32B, math and code, exact | Also check after a token with replica gap under 0.5 | 22.8 | 19.8 | 13.1% | 3.34 ms | 0.8x |
| B200 · Qwen3-32B, math and code, exact | The same, once the buffer holds 16 | 28.8 | 23.3 | 19.0% | 3.4 ms | 0.78x |
| B200 · Qwen3-32B, math and code, exact | The same with gap under 0.25, once the buffer holds 16 | 36.4 | 27.2 | 25.1% | 3.52 ms | 0.76x |
| B200 · Qwen3-32B, math and code, exact | Two-way branch at gap under 0.5, branch drafted for free | 45.6 | 37.7 | 17.4% | 3.11 ms | 0.86x |
| B200 · Qwen3-32B, math and code, exact | Two-way branch at gap under 1.0, branch drafted for free | 45.2 | 40.9 | 9.4% | 2.85 ms | 0.94x |
| B200 · Qwen3-32B, math and code, exact | Keep a token level with BF16's best (ties kept) | 46.4 | 33.3 | 28.4% | 3.55 ms | 0.75x |
| B200 · Qwen3-32B, math and code, exact | Ties kept, and check after a gap under 0.5 once the buffer holds 16 | 28.8 | 24.3 | 15.5% | 3.26 ms | 0.82x |
| B200 · Qwen3-32B, math and code, exact | No rejections at all (the ceiling) | 44.7 | 44.7 | 0.0% | 2.6 ms | 1.02x |

Runs: `trace32b`, `traceL2_q276`.

### Study 13. A two-way branch that has to be paid for

Exact check, same replay and cost model as Study 12, but for a branch an engine could run: one fork per buffer (`simulate_fork`). The first unsure token of a buffer starts a second sequence from the replica's second choice, drafted in the same rounds as the first; BF16 scores both, and the fork is *used* when BF16 rejects exactly that token and takes the second choice. Columns on the right are the modelled speed over DFlash when a round with two sequences costs 1.0, 1.2, 1.4 and 2.0 times a round with one (1.0 is free, 2.0 is drafting the branch in rounds of its own). Each extra position in the BF16 check is charged its measured cost. Compare with the same trace with no branch, and with the best check schedule of Study 12 that needs no branch. The cost of a two-sequence round is not measured: per-token costs put it near 1.2 to 1.4 on the L40S (see section 6).

| Run | Rule | Tokens drafted beside a second sequence | Forks used | Committed per check | No branch | Best schedule, no branch | Free | 1.2 | 1.4 | 2.0 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L40S · Qwen3-8B, math and code, exact | Fork at gap under 0.5 | 40.4% | 25.9% | 35.5 | 1.1x | 1.21x | 1.19x | 1.12x | 1.06x | 0.91x |
| L40S · Qwen3-8B, math and code, exact | Fork at gap under 1.0 | 58.2% | 19.3% | 35.9 | 1.1x | 1.21x | 1.2x | 1.1x | 1.02x | 0.83x |
| L40S · Qwen3-8B, math and code, exact | Fork at gap under 0.5; check at a second unsure token once the buffer holds 16 | 30.8% | 25.9% | 32.5 | 1.1x | 1.21x | 1.25x | 1.2x | 1.15x | 1.02x |
| L40S · Qwen3-8B, math and code, exact | Fork at gap under 1.0; check at a second unsure token once the buffer holds 16 | 41.1% | 19.4% | 27.7 | 1.1x | 1.21x | 1.26x | 1.2x | 1.13x | 0.98x |
| B200 · Qwen3-32B, math and code, exact | Fork at gap under 0.5 | 47.8% | 24.4% | 34.3 | 0.69x | 0.8x | 0.76x | 0.71x | 0.66x | 0.55x |
| B200 · Qwen3-32B, math and code, exact | Fork at gap under 1.0 | 64.3% | 18.0% | 34.1 | 0.69x | 0.8x | 0.75x | 0.68x | 0.62x | 0.5x |
| B200 · Qwen3-32B, math and code, exact | Fork at gap under 0.5; check at a second unsure token once the buffer holds 16 | 35.0% | 24.0% | 30.1 | 0.69x | 0.8x | 0.82x | 0.78x | 0.74x | 0.64x |
| B200 · Qwen3-32B, math and code, exact | Fork at gap under 1.0; check at a second unsure token once the buffer holds 16 | 46.1% | 17.4% | 24.8 | 0.69x | 0.8x | 0.82x | 0.77x | 0.72x | 0.61x |

Runs: `trace32b`, `traceL2_q276`.

### Study 14. Rejections by who chose the token

Exact check. A replica round emits the drafter's tokens that the replica accepts, then one token of the replica's own at the place where the drafter had proposed something else (the token after a block the replica accepted whole, about 1% of tokens, is counted with the drafter's). *Rejected* is how often BF16 rejects a token of that kind; *share of rejections* adds up to 100% over the two *any* rows of a run. Read the first two gap rows of each kind against each other: when the replica is nearly tied, BF16 still sides with the replica's first choice about two times in three, whether or not the drafter did.

| Run | Token chosen by | Replica's top-two gap | Share of tokens | Rejected by BF16 | Share of rejections |
| --- | --- | --- | --- | --- | --- |
| L40S · Qwen3-8B, math and code, exact | The drafter's, accepted by the replica | under 0.25 | 0.4% | 34.0% | 9.8% |
| L40S · Qwen3-8B, math and code, exact | The drafter's, accepted by the replica | 0.25 to 0.5 | 0.7% | 25.1% | 12.1% |
| L40S · Qwen3-8B, math and code, exact | The drafter's, accepted by the replica | 0.5 to 1 | 1.5% | 7.2% | 8.1% |
| L40S · Qwen3-8B, math and code, exact | The drafter's, accepted by the replica | 1 or more | 82.2% | 0.2% | 9.4% |
| L40S · Qwen3-8B, math and code, exact | The drafter's, accepted by the replica | any | 84.8% | 0.6% | 39.3% |
| L40S · Qwen3-8B, math and code, exact | The replica's own: the drafter proposed another | under 0.25 | 0.6% | 38.4% | 16.5% |
| L40S · Qwen3-8B, math and code, exact | The replica's own: the drafter proposed another | 0.25 to 0.5 | 0.9% | 28.5% | 19.4% |
| L40S · Qwen3-8B, math and code, exact | The replica's own: the drafter proposed another | 0.5 to 1 | 1.5% | 12.5% | 14.2% |
| L40S · Qwen3-8B, math and code, exact | The replica's own: the drafter proposed another | 1 or more | 12.1% | 1.2% | 10.6% |
| L40S · Qwen3-8B, math and code, exact | The replica's own: the drafter proposed another | any | 15.2% | 5.5% | 60.7% |
| B200 · Qwen3-32B, math and code, exact | The drafter's, accepted by the replica | under 0.25 | 0.5% | 27.9% | 9.8% |
| B200 · Qwen3-32B, math and code, exact | The drafter's, accepted by the replica | 0.25 to 0.5 | 0.9% | 22.7% | 13.2% |
| B200 · Qwen3-32B, math and code, exact | The drafter's, accepted by the replica | 0.5 to 1 | 2.0% | 7.2% | 9.3% |
| B200 · Qwen3-32B, math and code, exact | The drafter's, accepted by the replica | 1 or more | 77.9% | 0.1% | 3.9% |
| B200 · Qwen3-32B, math and code, exact | The drafter's, accepted by the replica | any | 81.3% | 0.7% | 36.1% |
| B200 · Qwen3-32B, math and code, exact | The replica's own: the drafter proposed another | under 0.25 | 0.8% | 39.8% | 20.1% |
| B200 · Qwen3-32B, math and code, exact | The replica's own: the drafter proposed another | 0.25 to 0.5 | 1.3% | 25.8% | 21.4% |
| B200 · Qwen3-32B, math and code, exact | The replica's own: the drafter proposed another | 0.5 to 1 | 2.1% | 9.6% | 13.3% |
| B200 · Qwen3-32B, math and code, exact | The replica's own: the drafter proposed another | 1 or more | 14.5% | 1.0% | 9.1% |
| B200 · Qwen3-32B, math and code, exact | The replica's own: the drafter proposed another | any | 18.7% | 5.2% | 63.9% |

Runs: `trace32b`, `traceL2_q276`.

### Study 15. What a more faithful replica would give

Exact check, same replay and cost model as Study 12. Each row assumes a replica that never loses a token BF16 prefers by more than the stated number of logits: those rejections are taken out of the trace and everything else is left as measured. *Agreement* is the share of committed tokens BF16 did not have to correct. The last two columns are the modelled speed over DFlash with the schedule that ran and with the early check of Study 12 (after a token with a replica gap under 0.5, once the buffer holds 16). The rows from 0.5 down ask the replica to reproduce choices BF16 itself makes by a fraction of a logit, which 4-bit weights cannot be expected to do; read them as what a relaxed check of that size buys instead.

| Run | Replica never loses a token BF16 prefers | Rejections removed | Agreement | Tokens per rejection | As run | With the early check | With ties kept and the early check |
| --- | --- | --- | --- | --- | --- | --- | --- |
| L40S · Qwen3-8B, math and code, exact | The replica as it is | 0.0% | 98.64% | 73 | 1.1x | 1.2x | 1.25x |
| L40S · Qwen3-8B, math and code, exact | by more than 2.0 | 9.0% | 98.76% | 81 | 1.13x | 1.23x | 1.28x |
| L40S · Qwen3-8B, math and code, exact | by more than 1.0 | 15.7% | 98.85% | 87 | 1.16x | 1.26x | 1.31x |
| L40S · Qwen3-8B, math and code, exact | by more than 0.5 | 28.4% | 99.02% | 102 | 1.22x | 1.29x | 1.34x |
| L40S · Qwen3-8B, math and code, exact | by more than 0.25 | 46.1% | 99.26% | 136 | 1.29x | 1.33x | 1.38x |
| L40S · Qwen3-8B, math and code, exact | at all (no rejections) | 100.0% | 100.0% | – | 1.56x | 1.44x | 1.44x |
| B200 · Qwen3-32B, math and code, exact | The replica as it is | 0.0% | 98.47% | 65 | 0.69x | 0.78x | 0.82x |
| B200 · Qwen3-32B, math and code, exact | by more than 2.0 | 6.0% | 98.56% | 69 | 0.71x | 0.8x | 0.84x |
| B200 · Qwen3-32B, math and code, exact | by more than 1.0 | 12.5% | 98.66% | 74 | 0.73x | 0.82x | 0.85x |
| B200 · Qwen3-32B, math and code, exact | by more than 0.5 | 21.0% | 98.79% | 82 | 0.75x | 0.84x | 0.87x |
| B200 · Qwen3-32B, math and code, exact | by more than 0.25 | 34.9% | 99.0% | 100 | 0.79x | 0.86x | 0.9x |
| B200 · Qwen3-32B, math and code, exact | at all (no rejections) | 100.0% | 100.0% | – | 1.02x | 0.95x | 0.95x |

Runs: `trace32b`, `traceL2_q276`.

<!-- analysis:end -->

## 6. Where more speedup over DFlash can come from

The time per token of the exact hierarchy is

    (replica round time / tokens per round) x (tokens drafted / tokens kept)
      + BF16 check time / tokens kept per check

and DFlash's is one BF16-checked round per 5 to 6 tokens. On the L40S the three terms
are 2.6 ms, a waste factor of about 1.3, and 0.7 ms, against 4.7 ms for DFlash
(Study 1). Each lever below attacks one term. Sizes are for the L40S with Qwen3-8B on
held-out prompts, where the exact hierarchy is at 1.14x.

**First, re-measure with the optimized plugin.** Commit `e30ffb4` changed the one-server
step (section 4, Engine) after every run in this document was launched. Run
`evalL_pair_plan` on held-out prompts with the 276-prompt replica (study
`study.hc.l40s-hier-k48-q276.toml`, and the same with `TINYML_HIER_BUFFER=64`), then the
B200 at 32B, before comparing anything else against the numbers above.

1. **Lose less of the buffer to rejections** (the waste factor; from 1.14x up to the
   ceiling of about 1.56x).
   - *Keep BF16's own ties.* Not yet run, and the cheapest item on this list. A fifth
     of the exact check's rejections are tokens that have exactly BF16's best logit
     (Study 6). `TINYML_HIER_DELTA=0.0001` keeps them and nothing else, with no engine
     change, and the same setting applies the same rule to the DFlash baseline in the
     same job. Modelled at 1.20x against 1.15x on the L40S, and 1.23x to 1.25x with the
     early check below (Study 12). The output is then exact up to ties: every token has
     BF16's highest logit, but where two tokens share it the replica's is kept, so it
     can differ from what the BF16 server alone prints. Say so when quoting it.
     DFlash should gain little from the same rule (ties are about 2% of its
     rejections by the same tie rate), but that is an estimate until it is run.
   - *Relaxed check.* Done: 1.34x at delta 1.0 with BF16's accuracy. The output is no
     longer BF16's exact output.
   - *A more faithful replica.* Each rejection costs about half a buffer, so agreement
     is worth far more than its size suggests: 25.2 to 26.9 tokens kept per check came
     from a larger quantization set alone, and 27.7 with 1,044 prompts (1.16x). GPTQ
     dampening made no difference (LOG 61). Where to aim it: code. On HumanEval only
     6% of rejections are ties and 22% are within 0.25 logits, against 26% and 66% on
     GSM8K (Study 11), so code rejections are real disagreements a better replica can
     remove, and math rejections mostly are not (Study 15 sizes both). A code-heavy
     set is prepared and not yet run: `quantcal3`, 1,753 prompts with 965 MBPP
     problems (section 10). After that: the same larger sets for the 4B and 32B
     replicas, keeping the few most sensitive layers at higher precision, and
     fine-tuning the replica's logits towards BF16's on BF16's own outputs.
   - *Branching at unsure tokens.* When the replica's top two choices are close, also
     draft the continuation of its second choice, and let BF16 pick the branch. A branch
     at gaps under 0.5 would meet 60% of rejections and survive about 90% of those
     (Study 5), and Study 8 shows why nothing cheaper works. But it is **not worth
     building before the check schedule below**. A branch at every unsure token, drafted
     for free, models at 1.30x to 1.40x on the L40S (Study 12). The version an engine can
     run holds one fork per buffer and pays for it: a second sequence through the drafter
     and the replica in the same rounds, and more positions in the BF16 check. Only one
     fork in four is used, and it models at 1.06x to 1.20x (Study 13), which the
     early-check schedule (1.20x to 1.21x) matches with no branch. Under 1.0x on the B200 either way.
     A two-sequence round is put at 1.2 to 1.4 times a normal one on the L40S from
     per-token costs: 16 more positions through the replica add about 1.5 ms to a
     14.6 ms round, and a second block through the drafter between nothing and its
     whole 4.7 ms. Measure that ratio first if this is ever revisited: a branch only
     beats the early-check schedule when it is under 1.2. Engine work it would need: the one-server step serves one
     sequence; a branch is a second sequence sharing the committed prefix, and the BF16
     check must score both (SGLang's tree verification for EAGLE does this with an
     attention mask).
   - *A check schedule that follows the replica's confidence.* Verifying at every unsure
     token costs too many BF16 passes; never doing it loses long tails. Checking after an
     unsure token only once the buffer holds 16 models at +5% on the L40S and +6% on the
     B200 over the best plain buffer (Study 12, LOG 66), and a short buffer right after
     a rejection follows from Study 4.
     `TINYML_HIER_RISK_CAP` implements a schedule of this kind; pick its cap by replaying
     a trace with `simulate` before spending GPU time on it. Do not expect more than
     this from a cleverer rule: one calibrated on measured rejection rates, with the
     drafter's disagreement as a second signal, replays no better (Study 14, LOG 69).
   - *A small threshold.* A threshold of 0.25 forgives only tokens BF16 scores one logit
     step below its top choice and already keeps 81% of a buffer instead of 65%
     (Study 3). Runs at 0.25 and 0.5 with relaxed DFlash in the same job are in flight.
2. **Make the replica's round cheaper** (the first term; raises the ceiling itself).
   - About half of a replica round on the L40S is the drafter and per-round overhead.
     The one-server fill loop used to wait for the GPU after every round (10.4 ms a
     round against 9.2 ms in stock DFlash at 32B). Commit `e30ffb4` overlaps that wait
     with the next round's preparation; its effect on held-out prompts is not measured.
   - On the B200 the weight-only 4-bit kernel is the limit (LOG 42). A kernel that
     splits the tall down projection along its input width would bring the exact check
     there to about parity, not past it (LOG 48).
3. **More tokens per round.** The replica keeps 5.6 of the drafter's 16 tokens, BF16
   keeps 5.9: the drafter was trained against BF16. A drafter tuned to the replica, or
   any better drafter, helps the hierarchy and DFlash alike, so it raises absolute speed
   more than the ratio.
4. **Pick the regime.** The gain needs a GPU where BF16 is memory-bound and a model
   large enough to fill it: GDDR cards with the largest model that fits beside its
   replica. Untested: Qwen3-4B through the one-server engine on the L4 and A10G
   (running), a 14B-class model on a 48 GB card (needs a DFlash drafter for it), and
   unified-memory machines.
5. **Batching.** Everything here is batch size 1. With several requests in a batch BF16
   stops being memory-bound, which should remove the replica's advantage; not measured.

What will not help, so nobody repeats it: longer buffers (LOG 22), a prefill graph
(LOG 33), mixed replicas (LOG 18, 48), re-laying out the kernel's weight (LOG 45),
re-checking the tail after a correction (Study 8), a two-way branch before the check
schedule is in place (Study 13), a cleverer check rule or the drafter as a tie-breaker
(Study 14), and the exact check on HBM cards with Qwen3-8B (ceiling 1.0x, Study 1).

## 7. How to read a number

Five rules were learned the hard way. `tools/summarize.py` applies the first four.

1. **Speedups are over the BF16 run in the same job.** L40S machines differ by up to 13%
   in BF16 speed, so raw tokens per second from two jobs are not comparable.
2. **The first prompt of every run is dropped for every method.** It can pay a server
   cold start even after a warm-up pass (plain BF16 on the L40S, A10G and A100 runs it 4
   to 11 times slower). One such request once made a whole run look 30% slower.
3. **Relaxed is compared with relaxed.** The plugin has a relaxed mode for DFlash itself.
4. **Quote held-out prompts.** The replica is quantized on BF16's own outputs for the
   calibration prompts, so BF16 agrees with it more often there. The same job gives
   1.31x DFlash on the calibration prompts and 1.09x on 255 held-out ones.
   `tools/summarize.py` builds `experiments/tables/heldout.json` from the `eval*` runs.

5. **"Exact" means every token is BF16's best in the pass that checked it, not that the
   text equals what BF16 prints alone.** BF16's logits move in steps of 0.125 to 0.25,
   so ties and near-ties are common, and which token wins one depends on how many
   positions BF16 scored at once. Two exact methods already print different text on
   about 29% of prompts: DFlash and the hierarchy differ on 74 of 255 held-out prompts
   (the same 74 whichever replica is used, so it is BF16's two passes that differ, not
   the replica), plain BF16 and the hierarchy on 74, plain BF16 and DFlash at 32B on
   81. GSM8K accuracy is the same in every pair (118 of 127, give or take one). Report
   accuracy next to any speed, and say which acceptance rule was used: exact, exact
   with ties kept (`TINYML_HIER_DELTA=0.0001`), or relaxed with its threshold.

Do not fit "fixed cost plus cost per token" across GSM8K and HumanEval together. The two
have different acceptance rates and lengths, and the fit invents a start-up cost. An
earlier set of "per generated token" numbers came from that and was withdrawn.

Runs made with `TINYML_HIER_TRACE` or `TINYML_HIER_TIMING` read values back from the GPU
at every check. Use them for the studies in section 5, not for speed.

## 8. Where everything is

| Path | What it is |
| --- | --- |
| `README.md` | How the code works and every command, in detail |
| `experiments/LOG.md` | One question and one answer per experiment, with run names |
| `experiments/tables/` | Result tables as JSON, rebuilt by `tools/summarize.py`, `tools/paper.py` and `tools/analyze.py` |
| `experiments/studies/` | Every study variant a run used (`study.hc.NAME.toml`) |
| `experiments/plans/` | Every run plan (`NAME.jsonl`) |
| `sglang_engine/` | The two-server engine, checkpoint preparation (`prepare.py`), the kernel benchmark (`gemm_bench.py`) and the tie checker (`divergence.py`) |
| `sglang_plugin/` | The one-server engine: an SGLang plugin that runs all three models in one process |
| `modal_b200.py` | Runs everything on Modal GPUs; grades HumanEval in an isolated container |
| `tools/hc.py`, `launch.sh`, `sync.sh`, `status.sh` | Make variants and plans, launch, download, list running jobs |
| `tools/summarize.py`, `paper.py`, `ledger.py` | Speed tables, the results page's tables, `experiments/LOG.md` |
| `tools/analyze.py` | The studies in section 5 |
| `tools/build_quantcal.py`, `build_regime.py` | Prompt sets for quantizing the replica and for natural-language tests |
| `tests/` | CPU tests; `uv run --locked python -m pytest -q` |

Raw run records are not in git. They are on the Modal Volume `tinyml-experiments`
(environment `main`) under `runs/NAME/`, in the owner's Modal workspace. Each holds
`records.jsonl` (one row per prompt, with tokens, timings and counters) and
`metadata.json` (the full study and plan). Console logs are under `logs/` and traces
under `runs/traces/`. You need access to that workspace to download them, or you can
rerun.

## 9. How to run an experiment

```bash
uv sync --locked
uv run --locked modal token new        # once; pick the workspace that owns the Volume

# 1. A study variant: a base study plus overrides.
uv run --locked --with tomli-w python tools/hc.py variant my-test \
    --base study.hc.l40s-8b.toml --set sglang.adaptive_buffer_min=16

# 2. A plan: which methods to run. MODE:DRAFTER:REPLICA:BLOCK:BUFFER:DELTA
uv run --locked python tools/hc.py plan my_plan --study study.hc.my-test.toml \
    --trial direct:bf16::16:32:0 \
    --trial hierarchical:bf16:nvfp4:16:64:0 \
    --trial hierarchical:bf16:nvfp4:16:64:1.0

# 3. Launch on a GPU type. Results go to runs/my_run on the Volume.
tools/launch.sh my_run L40S study.hc.my-test.toml my_plan calibration

# 4. Download and summarize.
tools/sync.sh my_run
python tools/summarize.py && python tools/paper.py && python tools/analyze.py
```

Modes: `bf16_ar` (plain BF16), `direct` (DFlash onto BF16), `replica_to_target`
(QuantSpec-style), `hierarchical` (two servers), `head_to_replica` (DFlash onto the
replica; with the plugin enabled this *is* the one-server hierarchy), `replica_ar`.

Manifests: `calibration` (16 GSM8K + 16 HumanEval), `evaluation` (128 + 128 held out),
`regime` and `regime40` (Spec-Bench prompt sets; `tools/build_regime.py`), `quantcal`
and `quantcal2` (276 and 1,044 prompts used only to quantize; `tools/build_quantcal.py`).
Manifests are not in git; they are on the Volume under `data/manifests/`.

To add a run to the tables, add its name to the right list near the top of
`tools/summarize.py` (`SETUPS`, `PLUGIN_RUNS`, `REGIME_RUNS`, `HELDOUT`) or
`tools/analyze.py`, and add a row to `tools/ledger.py`, then
`python tools/ledger.py > experiments/LOG.md`.

### The one-server engine

Set these in a study's `[sglang.extra_env]` (see `experiments/studies/study.hc.l40s-hier-k48.toml`):

| Variable | Meaning |
| --- | --- |
| `TINYML_HIER_MODE` | `hier` (the hierarchy), `relaxed` (relaxed DFlash baseline), `passthrough`, `build` |
| `TINYML_HIER_TARGET` | The BF16 checkpoint to verify with |
| `TINYML_HIER_BUFFER` | Buffer size K; the BF16 pass covers K positions |
| `TINYML_HIER_DELTA` | Acceptance threshold; 0 is exact. In `hier` mode with a threshold above 0, a server that runs DFlash straight onto the BF16 target gets the same relaxed test, so one job measures the relaxed hierarchy and relaxed DFlash. |
| `TINYML_HIER_MARGIN` | Verify early when the replica's top-two logit gap is below this; `0` only counts the gaps |
| `TINYML_HIER_RISK_CAP` | Verify early on accumulated risk instead: each emitted token adds `clamp(1 - gap / margin, 0)` and BF16 checks once the sum reaches this cap. Needs a positive `TINYML_HIER_MARGIN` |
| `TINYML_HIER_RISK_MIN_TOKENS` | Tokens the buffer must hold before the risk cap can trigger (default 16) |
| `TINYML_HIER_PIPELINE` | `1` (default) copies each round's summary back while the next round is prepared; `0` waits after each round |
| `TINYML_HIER_PREFILL_GRAPH` | `1` captures a prefill graph for BF16; `0` (default) runs its prompt pass eagerly |
| `TINYML_HIER_TRACE` | A file that gets one JSON line per BF16 check (buffer, rounds, BF16's gap at every position, the replica's own gaps with `TINYML_HIER_MARGIN` set). Use `/storage/runs/traces/RUN.jsonl` so that `tools/sync.sh RUN` finds it |
| `TINYML_HIER_TIMING` | `1` logs time per phase (slows the run; diagnosis only) |

The inner server also needs `--disable-overlap-schedule` and a `--context-length` above
the study's `max_seq_len`. A server whose own model is the BF16 target is left as stock
DFlash, so one job can measure DFlash and the hierarchy on the same machine.

### A new replica

```bash
python tools/build_quantcal.py 768 --name quantcal2 --mbpp mbpp.jsonl   # prompts
# BF16 answers for them, then token IDs, then the replica (see .results/quantcal2_8b.sh
# for the exact commands): run.py with plan bf16_8b_plan, then
#   -m sglang_engine.prepare rollouts ...   and   ... replica --calibration ... --tag NAME
```

`--tag NAME` writes `checkpoints/sglang/MODEL-replica-nvfp4-a16-NAME`; point a study at it
with `--set 'sglang.checkpoints.qwen3_8b/replica/nvfp4="checkpoints/sglang/..."'`.
Section 10 has the full command sequence for the next one (`quantcal3`).

## 10. Jobs in flight

**Nothing is running.** The Modal workspace reached its spend limit a second time at
13:25 CST on 2026-11-27 and has refused jobs since. Three groups of runs are affected.

**Queued on Modal: these restart by themselves, from the beginning, once the limit is
raised** (about 20 dollars of GPU time in all). Each had only finished part of its plain
BF16 baseline. To drop one instead, `tools/status.sh` then
`uv run --locked modal app stop -y APP_ID`.

| Run | GPU | Question it answers |
| --- | --- | --- |
| `eval32a4_d025`, `eval32a4_d05`, `eval32a4_d1`, `eval32a4_d1_k128` | B200 | Qwen3-32B with the 4-bit-activation replica (the cheap one) and a relaxed check at thresholds 0.25, 0.5 and 1.0, one server, each in one job with relaxed DFlash. The last uses a 128-token buffer. |
| `trace32_a4` | B200 | A trace of that replica with an exact check, for the studies in section 5. |
| `evalL_relaxed_pair_d05`, `evalL_relaxed_pair_d025` | L40S | The relaxed comparison at thresholds 0.5 and 0.25 with the 276-prompt replica (1.0 gave 1.34x). |
| `eval4_l4` | L4 | Qwen3-4B through the one-server engine on held-out prompts (the A10G gave 0.94x). |
| `traceL2_nl` | L40S | A trace of the natural-language sets. |

**Never started: the first runs of the optimized engine (commit `e30ffb4`) on held-out
prompts.** Launch them first when jobs are accepted again; all use the 1,044-prompt
replica and measure DFlash and the hierarchy in one job.

```bash
tools/launch.sh evalL_opt_k48      L40S study.hc.l40s-hier-k48-q1k.toml   evalL_pair_plan         evaluation
tools/launch.sh evalL_opt_k48_risk L40S study.hc.l40s-opt-k48-risk.toml   evalL_pair_plan         evaluation
tools/launch.sh evalL_opt_k64_risk L40S study.hc.l40s-opt-k64-risk.toml   evalL_pair_plan         evaluation
tools/launch.sh evalL_opt_relaxed  L40S study.hc.l40s-opt-relaxed-q1k.toml evalL_relaxed_pair_plan evaluation
tools/launch.sh evalL_ties         L40S study.hc.l40s-ties-k48-q1k.toml      evalL_relaxed_pair_plan evaluation
tools/launch.sh evalL_ties_risk    L40S study.hc.l40s-ties-k48-q1k-risk.toml evalL_relaxed_pair_plan evaluation
```

The first is the plain comparison with the 1.16x the older engine measured. The two
`risk` studies use the risk-cap schedule with settings picked by replaying the L40S trace
(`simulate(..., risk=(margin, cap))` in `tools/analyze.py`): margin 0.5 with cap 1.0 from 8
tokens at a 48-token buffer, and cap 0.5 from 16 tokens at a 64-token buffer. Both model
at about 1.2x against 1.13x for a plain 48-token buffer. The same replay says a plain
64-token buffer is too long for the exact check now that it fills to 56 before checking
(1.07x modelled).

The two `ties` runs keep a token that has exactly BF16's best logit
(`TINYML_HIER_DELTA=0.0001`, section 6), without and with the risk cap (0.5 from 8
tokens). Their DFlash baseline in the same job uses the same rule, so the ratio is like
for like; compare both against `evalL_opt_k48` through each job's own BF16 speed to see
what the rule does to DFlash. Modelled: 1.20x and 1.24x.

**Prepared, not launched: a replica quantized on more code** (about an hour and a half
of B200 time and one L40S evaluation). The prompt set `quantcal3` (768 GSM8K, 20
HumanEval, 965 MBPP; none of them test prompts; its first 1,044 are `quantcal2`) is
built and already on the Volume. Run in this order, each after the one before finishes:

```bash
ST=study.hc.8b-quantcal3.toml
tools/launch.sh bf16_quantcal3_8b B200 $ST bf16_8b_plan quantcal3      # BF16's answers
TINYML_GPU=B200 uv run --locked modal run --detach --env main modal_b200.py::serve --command \
  "-m sglang_engine.prepare --study $ST rollouts --model qwen3_8b --records runs/bf16_quantcal3_8b/records.jsonl --manifest data/manifests/quantcal3.jsonl --output runs/onpolicy/qwen3_8b_quantcal3.jsonl"
TINYML_GPU=B200 uv run --locked modal run --detach --env main modal_b200.py::quantize --command \
  "-m sglang_engine.prepare --study $ST replica --model qwen3_8b --precision nvfp4 --nvfp4-activations bf16 --calibration runs/onpolicy/qwen3_8b_quantcal3.jsonl --samples 1753 --tag q2k"
tools/launch.sh evalL_pair_q2k L40S study.hc.l40s-hier-k48-q2k.toml evalL_pair_plan evaluation
```

Compare `evalL_pair_q2k` with `evalL_opt_k48` (same engine, 1,044-prompt replica), and
look at HumanEval first: that is where the extra prompts are.

**Cut short earlier** (first spend limit; rows on the Volume and in `.results/part/`):

| Run | GPU | What is missing |
| --- | --- | --- |
| `evalL_main2` | L40S | 256 held-out prompts. BF16, DFlash and 246 prompts of the exact two-server hierarchy are done; the relaxed two-server hierarchy and the QuantSpec-style scheme were not reached. |
| `r40L_hier2` | L40S | Natural-language sets with fixed buffers. BF16 and the exact hierarchy with buffer 32 are done; the other buffers and the relaxed rule were not reached. `r40L_adapt` (self-sizing buffer) is complete and is what the tables use. |

## 11. Pitfalls

- **Jobs and the local client.** `tools/launch.sh` launches detached, so a job keeps
  running on Modal if this machine sleeps or loses its connection (before that, a
  connection drop stopped every in-flight job). The local log stops at a disconnect;
  `tools/sync.sh NAME` fetches the complete one from `logs/NAME.log` on the Volume.
  Killing the local script does not stop the job: use `tools/status.sh`, then
  `uv run --locked modal app stop -y APP_ID`.
- **Spend limit.** A Modal workspace that reaches its spend limit stops every running
  container at once and refuses new jobs with "Workspace has exceeded its spend limit".
  This happened twice on 2026-11-27. A detached job is not lost: its app stays alive
  with no container and Modal starts it again when the limit is raised. Running a dozen
  GPU jobs at once is what reached the limit the second time; launch fewer.
- **Preemption.** Modal restarts a preempted container with the same input; an unfinished
  output folder is then renamed to `NAME.interrupted-N` so the run can start again.
- **Answers that run to the length limit.** A server refuses an input within 7 tokens of
  its context length, and a DFlash server then goes down. Every server now gets 64
  tokens of context beyond the study's `max_seq_len`.
- **Preparing a weight-only replica.** `sglang_engine.prepare replica` needs
  `--nvfp4-activations bf16` and `--calibration` (on-policy GPTQ). Without calibration
  data it rounds to nearest, which loses about 0.8 points of agreement and the
  exact-check win on the L40S.
- **A study must match its manifest.** `calibration_per_dataset` has to equal the
  manifest's prompt counts, or `run.py` stops with "Expected N prompts".
- **A server that fails to start** is reported once per trial, not per prompt. Read the
  traceback in `.results/logs/NAME.log`.
- **Memory.** A 48 GB card holds the 8B models only. On the B200, Qwen3-32B needs
  `live_servers_per_role = 1` and `bf16_reference = false` when two copies of BF16 would
  be loaded.
- **Mixed replicas** must give q/k/v one scheme and gate/up one scheme: SGLang fuses
  them into single layers.
- **Exact outputs still differ from a BF16 run** on about a third of prompts, at ties.
  Use `sglang_engine/divergence.py` to tell a tie from a bug.
- **Generated code is only ever executed** by `modal_b200.py::grade_humaneval`, in a
  container with no GPU, Volume, secrets or network.
