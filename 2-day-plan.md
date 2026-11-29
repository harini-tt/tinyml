# Two-day plan: a story around the regime that works

Written 2026-11-28. Scope: the L40S and the RTX A6000 only, with very little compute.
Background and all numbers are in [`HANDOFF.md`](HANDOFF.md) (section 0 compares the
Modal and Engaging results) and in
[`experiments/engaging/handoff.md`](experiments/engaging/handoff.md).

**The one thing that matters most:** a confirmation run of a single frozen configuration
on prompts nobody has tuned on, on the L40S and the A6000. Everything else the story
needs is already measured or needs no GPU.

## 1. The story

1. **The regime.** On GPUs where single-request decoding is limited by reading weights
   from memory (L40S, A6000, L4), a 4-bit copy of the model runs about 2.5x faster than
   BF16. On fast-memory cards it runs 1.0x to 2.0x faster, and the method loses there.
2. **The method.** Let that copy do the per-round checking that DFlash pays BF16 for,
   and have BF16 check one buffer at a time. On the L40S and A6000 this gives
   BF16-checked output at 1.2x to 1.3x DFlash with the exact rule and 1.4x to 1.6x with
   the relaxed rule, and 2.7x over the QuantSpec-style scheme.
3. **A rule that predicts.** Speedup over DFlash is about `1 / (r x w + s)`, where

   - `r` is the replica round divided by the BF16 round,
   - `w` is the tokens drafted per token kept (what rejections cost),
   - `s` is the BF16 buffer check's share, about 0.2.

   It matched the two runs it was checked on within a few percent (L40S: 1.12x against
   1.14x measured; B200 with Qwen3-32B: 0.76x against 0.78x), so it explains the loss as
   well as the win. The A6000 was predicted from its memory type before Ani measured it.
   So one cheap measurement, the replica alone against BF16, tells you whether the
   method will work on your GPU.
4. **What limits it.** Rejections. A fifth of them are ties inside BF16 itself (the
   replica's token has exactly BF16's best logit), and code behaves differently from
   math: on code the rejections are real disagreements, on math most are coin flips.

## 2. Why the confirmation run comes first

The best numbers so far (1.32x exact and 1.61x relaxed on the L40S) were selected on
questions that were reused across comparisons. Ani's own handoff says to freeze one
configuration and test it on untouched tasks before claiming a winner. Without that, a
reviewer can dismiss the headline.

- **Where:** on Engaging, not Modal. Both cards and Ani's quantized checkpoints are
  already there, and as far as we know Modal has no A6000. It should need no Modal
  credits.
- **What to compare, in one job per card:**
  1. plain BF16,
  2. tuned DFlash,
  3. the QuantSpec-style scheme,
  4. DFlash on the replica with no BF16 check,
  5. the hierarchy with the exact rule,
  6. the hierarchy with the relaxed rule.
- **One extra arm:** exact with ties kept (`TINYML_HIER_DELTA=0.0001`). It is one setting
  in the merged plugin and is modelled at +5% from the traces. It has never been run on a
  GPU, so gate it on the 32 development prompts first (item 3 below).
- **One trap:** code prompts for the confirmation will have to come from MBPP, since
  HumanEval is used up. Our 1,044-prompt replica (`-q1k`) was quantized on 256 MBPP
  problems, so use the 276-prompt replica (`-q276`), or check that the two sets are
  disjoint.

## 3. The schedule

Videet (with Claude) runs the Modal parts and the analysis. The Engaging parts need Ani,
because the A6000 and his quantized checkpoints are only there.

### Day 1

| # | Experiment | Where, who | GPU time | What it gives |
| --- | --- | --- | --- | --- |
| 1 | Smoke test of the merged code on the 31 calibration prompts | Modal, L40S (Videet) | 10 min, about $0.50 | The merged plugin has never run on Modal; this catches a break before the real runs. |
| 2 | Acceptance-rule sweep, plain configuration, 255 held-out prompts: exact, ties kept, relaxed 0.25, relaxed 0.5. Four jobs, two at a time, each with BF16 and DFlash under the same rule in the same job. | Modal, L40S (Videet) | 4 x 45 min, about $6 | The speed-against-fidelity figure, and the first real measurement of keeping ties. Relaxed 1.0 is already measured (1.34x). |
| 3 | Ties check on the 32 development prompts with Ani's best configuration | Engaging, L40S (Ani) | about 20 min | Gate: if ties are at least 3% faster than exact with the same grades, they go into the frozen configuration. Otherwise they stay out. |
| 4 | Freeze the configuration in writing. Build a panel of 128 math and 128 code tasks used in no earlier comparison and not in the replica's quantization set. | Ani | none | The input to day 2. |
| 5 | Regime figure and the prediction rule from existing runs: speedup against `r` for the ten or so GPU and model pairs, with the rule's curve through them | Videet | none | The figure that explains where the method works. |

### Day 2

| # | Experiment | Where, who | GPU time | What it gives |
| --- | --- | --- | --- | --- |
| 6 | Confirmation, one job per card, on the untouched panel: the six methods of section 2, plus ties if it passed the gate. Then grading. | Engaging, L40S and A6000 (Ani) | about 1.5 h per card | The headline table, on prompts nobody tuned on. |
| 7 | Tables and figures from items 2 and 6; handoff updated | Videet | none | The results section of the draft. |

If there are no phase timings for the A6000 yet, add a 15-minute timing run there
(`TINYML_HIER_TIMING=1`) so that card can sit on the regime figure.

### Files already prepared for item 2

| Rule | Study | Plan |
| --- | --- | --- |
| Exact | `study.hc.l40s-hier-k48-q1k.toml` | `evalL_pair_plan` |
| Ties kept | `study.hc.l40s-ties-k48-q1k.toml` | `evalL_relaxed_pair_plan` |
| Relaxed 0.25 | `study.hc.l40s-opt-relaxed-q1k-d025.toml` | `evalL_relaxed_pair_plan` |
| Relaxed 0.5 | `study.hc.l40s-opt-relaxed-q1k-d05.toml` | `evalL_relaxed_pair_plan` |

Launch with `tools/launch.sh NAME L40S STUDY PLAN evaluation` (see `HANDOFF.md`
section 9). These four use the 1,044-prompt replica; that is fine here because the
Modal held-out prompts are GSM8K and HumanEval, with no MBPP. Swap in the `-q276`
studies if the curve has to match the frozen configuration exactly.

## 4. What is needed

- **Modal credits:** about $7 (an estimate from list prices, not from the bill); $10
  leaves margin.
- **The nine queued Modal runs:** all are outside this scope (B200, the L4, two traces,
  two superseded L40S runs). They restart by themselves and spend about $20 the moment
  credits arrive, so they should be stopped first
  (`uv run --locked modal app stop -y APP_ID`). Not done yet: waiting for a yes.
- **Ani's time** for items 3, 4 and 6.

## 5. What gets no GPU time in these two days

Anything on the B200, H200 or A100; the 32B model; branching; more quantization data
and new replicas; the 2-bit and 1-bit cells.

## 6. What the paper can say if day 2 confirms

A study of when a quantized middle verifier pays off, with a replicated win in that
regime. The points a reviewer will push on, so the draft should answer them itself:

- It loses on the GPUs people serve on (A100, H200, B200), and everything is batch size
  1. Under sustained load Ani found plain DFlash with four slots is the better choice.
- The gain is mostly on math. Exact on code is about 1.0x, and exact on natural language
  loses.
- "Why not just run the 4-bit model?" DFlash on the replica with no BF16 check is the
  fastest method within one point of BF16's accuracy. The claim here is BF16's own
  output, and "exact" is itself fuzzy: two exact methods already differ on 29% of
  prompts, because BF16's logits tie.
- One model family and two benchmarks.
