# Handoff: hierarchical speculative decoding

Read this first if you are picking the project up. It says what the idea is, what has
been measured, where everything lives, how to run things, and what to do next. The full
record of experiments, including what did not work, is `experiments/LOG.md`.

## The idea in one paragraph

Three models decode together. A small block drafter (DFlash) proposes 16 tokens at a
time. A 4-bit copy of the target model (the *replica*, NVFP4) checks those proposals
cheaply and fills a buffer of up to K tokens. The full-precision target (BF16) then
verifies the whole buffer in one pass and keeps the longest prefix it agrees with. The
question is whether this beats DFlash drafting directly for BF16, which is already about
4 times faster than plain BF16.

Two acceptance rules are used throughout:

- **Exact:** BF16 keeps a token only if it is BF16's own top choice.
- **Relaxed (delta):** BF16 also keeps a token it scores within `delta` logits of its
  top choice. Results use delta 1.0.

## Where things stand

All speed numbers are on math and code prompts (GSM8K and HumanEval), batch size 1,
greedy decoding, unless a row says otherwise. "vs DFlash" compares speedups over the
plain BF16 run measured in each job.

| Setup | Rule | Hierarchy vs DFlash | Status |
| --- | --- | --- | --- |
| L40S, Qwen3-8B, two servers | exact | 1.10x | solid (same job) |
| L40S, Qwen3-8B, one server | exact | 1.21x to 1.31x | **provisional**: compared across machines through BF16; confirm with runs `calL_pair`, `evalL_pair` |
| L40S, Qwen3-8B | relaxed | 1.34x against relaxed DFlash | solid enough; 31 prompts |
| B200, Qwen3-32B | exact | 0.85x | a loss |
| B200, Qwen3-32B | relaxed | 1.08x against relaxed DFlash (1.18x on GSM8K, 0.89x on HumanEval) | solid |
| H200 32B; H100, A100, H200, B200 8B | exact | 0.52x to 0.84x | losses |
| A10G and L40S, Qwen3-4B | exact | 0.92x, 0.91x | losses |
| Chat, summarization, QA, retrieval, long-form | exact | about 0.5x (translation on the L40S: 1.18x) | losses |
| Natural-language sets, L40S | relaxed | chat 1.17x, translation 1.27x, QA 1.09x, others about 1 or below | **weak**: 15 prompts, one repetition; rerun `r40L_*` in flight |

What holds everywhere:

- **Against a QuantSpec-style scheme** (the replica drafts token by token for BF16) the
  hierarchy is 1.9x to 3.0x faster on all nine GPU and model combinations.
- **The exact hierarchy keeps BF16's output.** On 256 held-out prompts (Qwen3-32B) it
  matches BF16 token for token on 165. Two BF16 runs match each other on 169, because
  BF16 logits tie at the top. The 4-bit replica alone matches on 50. Where the exact
  hierarchy differs, BF16 scored the two tokens within 0.25 nats (one logit step); the
  replica alone picks a token BF16 scored more than 1 nat lower in 73 outputs.
- **Benchmark accuracy does not separate the methods.** BF16, the hierarchy and the bare
  replica all score within a few prompts of each other on GSM8K and HumanEval.
- **A relaxed check helps the hierarchy much more than DFlash** (DFlash gains about 6%).

Why it wins or loses, in one rule: with an exact check the hierarchy needs (a) a DFlash
round verified by the replica to cost about half a round verified by BF16, and (b) BF16
to accept about 99% of replica tokens. Slow-memory GPUs give (a). Math and code give
(b); natural-language prompts give only 89% to 97%.

The results page (a private Claude artifact owned by the repository owner; ask them for
the link) shows only the favourable results, as a paper would. Its source is
`tools/page/index.html` and its data is `experiments/tables/p_*.json`.

## How to read a number

Three rules were learned the hard way. `tools/summarize.py` applies all of them.

1. **Speedups are over the BF16 run in the same job.** L40S machines differ by up to 13%
   in BF16 speed, so raw tokens per second from two jobs are not comparable.
2. **The first prompt of every run is dropped for every method.** It can pay a server
   cold start even after a warm-up pass (plain BF16 on the L40S, A10G and A100 runs it 4
   to 11 times slower). One such request once made a whole run look 30% slower.
3. **Relaxed is compared with relaxed.** The plugin has a relaxed mode for DFlash itself.

Do not fit "fixed cost plus cost per token" across GSM8K and HumanEval together. The two
have different acceptance rates and lengths, and the fit invents a start-up cost. An
earlier set of "per generated token" numbers came from that and was withdrawn.

## Where everything is

| Path | What it is |
| --- | --- |
| `README.md` | How the code works and every command, in detail |
| `experiments/LOG.md` | One question and one answer per experiment, with run names |
| `experiments/tables/` | Result tables as JSON, rebuilt by `tools/summarize.py` and `tools/paper.py` |
| `experiments/studies/` | Every study variant a run used (`study.hc.NAME.toml`) |
| `experiments/plans/` | Every run plan (`NAME.jsonl`) |
| `sglang_engine/` | The two-server engine: a replica + drafter server, and a BF16 server that verifies buffers |
| `sglang_plugin/` | The one-server engine: an SGLang plugin that runs all three models in one process |
| `sglang_engine/divergence.py` | Asks BF16 how close an output difference was to a tie |
| `sglang_engine/gemm_bench.py` | Times one linear layer's matmul for BF16 and the 4-bit kernels |
| `modal_b200.py` | Runs everything on Modal GPUs; grades HumanEval in an isolated container |
| `tools/` | Scripts to make variants and plans, launch, download, summarize |
| `tests/` | 365 CPU tests; `uv run --locked python -m pytest -q` |

Raw run records are not in git. They are on the Modal Volume `tinyml-experiments`
(environment `main`) under `runs/NAME/`, in the owner's Modal workspace. Each holds
`records.jsonl` (one row per prompt, with tokens, timings and counters) and
`metadata.json` (the full study and plan). You need access to that workspace to
download them, or you can rerun.

## How to run an experiment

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
python tools/summarize.py && python tools/paper.py
```

Modes: `bf16_ar` (plain BF16), `direct` (DFlash onto BF16), `replica_to_target`
(QuantSpec-style), `hierarchical` (two servers), `head_to_replica` (DFlash onto the
replica; with the plugin enabled this *is* the one-server hierarchy), `replica_ar`.

Manifests: `calibration` (16 GSM8K + 16 HumanEval), `evaluation` (128 + 128 held out),
`regime` and `regime40` (Spec-Bench prompt sets; built by `tools/build_regime.py`).
Manifests are not in git; they are on the Volume under `data/manifests/`.

To add a run to the tables, add its name to the right list near the top of
`tools/summarize.py` (`SETUPS`, `PLUGIN_RUNS`, `REGIME_RUNS`), and add a row to
`tools/ledger.py`, then `python tools/ledger.py > experiments/LOG.md`.

### The one-server engine

Set these in a study's `[sglang.extra_env]` (see `experiments/studies/study.hc.l40s-hier-k48.toml`):

| Variable | Meaning |
| --- | --- |
| `TINYML_HIER_MODE` | `hier` (the hierarchy), `relaxed` (relaxed DFlash baseline), `passthrough`, `build` |
| `TINYML_HIER_TARGET` | The BF16 checkpoint to verify with |
| `TINYML_HIER_BUFFER` | Buffer size K; the BF16 pass covers K + 1 positions |
| `TINYML_HIER_DELTA` | Acceptance threshold; 0 is exact |
| `TINYML_HIER_MARGIN` | Verify early when the replica's top-two logit gap is below this |
| `TINYML_HIER_TIMING` | `1` logs time per phase (slows the run; diagnosis only) |

The inner server also needs `--disable-overlap-schedule` and a `--context-length` above
the study's `max_seq_len`. A server whose own model is the BF16 target is left as stock
DFlash, so one job can measure DFlash and the hierarchy on the same machine.

## Jobs in flight at handoff

These were running on Modal when this was written. They finish on their own and write to
`runs/NAME` on the Volume. `tools/status.sh` lists what is still running and how to stop
it; `tools/sync.sh NAME` downloads a finished one.

| Run | GPU | Question it answers |
| --- | --- | --- |
| `calL_pair`, `evalL_pair` | L40S | DFlash and the one-server hierarchy on the same machine (31 and 255 prompts). Confirms or corrects the 1.21x to 1.31x. |
| `evalL_main`, `evalL_relaxed` | L40S | The headline comparison on 256 held-out prompts: BF16, DFlash, relaxed DFlash, QuantSpec-style, two-server hierarchy exact and relaxed. |
| `evalL_one`, `evalL_one_relaxed` | L40S | One-server hierarchy on the same 256 prompts, exact and relaxed, with BF16. |
| `r40L_direct`, `r40L_relaxed`, `r40L_hier`, `r40L_adapt` | L40S | Natural-language sets with 40 prompts each and a warm-up pass. Decides whether the relaxed wins on chat, translation and QA are real. |
| `adaptL_cal3`, `adaptL_regime` | L40S | The self-sizing buffer against a fixed one. |
| `l4_4b_hier` | L4 | Qwen3-4B on the smallest GPU. |
| `hier32_a16_k64_timing2` | B200 | Phase timing of the one-server engine at 32B. |
| `gemm_bench/b200_graph.json` | B200 | Whether the 4-bit matmul kernels are limited by memory bandwidth. |

## What to do next

In rough order of value:

1. **Confirm the L40S one-server result** on the same machine (`calL_pair`,
   `evalL_pair`). If it holds, the exact-check headline moves from 1.10x to about 1.2x
   to 1.3x and the results page should be updated.
2. **Put the 256-prompt L40S numbers into Table 1** once `evalL_*` finish; the current
   table rests on 31 prompts with one repetition.
3. **Decide the chat claim** from `r40L_*`. With an exact check chat is a loss
   everywhere; with a relaxed check it may be a small win on the L40S.
4. **Read the kernel benchmark.** If the 4-bit kernels read weights well below BF16's
   5.7 TB/s inside a CUDA graph, a faster skinny matmul for the replica is the largest
   remaining lever on the B200 (see entry "Are the 4-bit matmul kernels limited by
   memory bandwidth?" in the log). Tree attention was discussed and deliberately not
   started.
5. **Remove the per-round wait in the one-server fill loop.** It returns to Python after
   every replica round (10.4 ms a round against about 9.2 ms in stock DFlash at 32B).
6. **A second model family.** A DFlash drafter exists for Llama-3.1-8B, but the base
   model is gated on Hugging Face and needs an access token.
7. **A task where 4-bit quantization visibly hurts accuracy** would strengthen the case
   for the BF16 check beyond output identity.

## Pitfalls

- **Orphaned Modal jobs.** Killing a local `modal run` does not stop the job. Use
  `tools/status.sh`, then `uv run --locked modal app stop -y APP_ID`.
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
