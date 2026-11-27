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
plain BF16 run measured in each job. **Unless a row says "held-out", it was measured on
the 31 calibration prompts, which favours the hierarchy (rule 4 below); treat those as
upper bounds.**

| Setup | Rule | Hierarchy vs DFlash | Status |
| --- | --- | --- | --- |
| L40S, Qwen3-8B, one server | exact | **1.09x** on 255 held-out prompts (95% interval 1.05x to 1.12x) | solid: both methods in one job (`evalL_pair`). On the 31 calibration prompts the same comparison gives 1.31x. |
| L40S, Qwen3-8B, one server, replica quantized on 276 other prompts | exact | **1.14x** on 255 held-out prompts (1.11x to 1.16x) | solid: both methods in one job (`evalL_pair_q276`). GSM8K 1.18x, HumanEval 1.01x. The replica is `qwen3_8b-replica-nvfp4-a16-q276`. |
| L40S, Qwen3-8B, two servers | exact | 0.90x on 245 held-out prompts (0.86x to 0.94x) | a loss (`evalL_main2`, cut short); it was 1.10x on the calibration prompts. Only the one-server engine wins held-out. |
| L40S, Qwen3-8B, one server | relaxed | **1.32x** relaxed DFlash on 255 held-out prompts (1.28x to 1.35x) | solid; separate jobs, each over its own BF16. GSM8K accuracy equals BF16's (117 of 127); relaxed DFlash gets 116. |
| B200, Qwen3-32B, two servers | relaxed | 1.02x relaxed DFlash on 255 held-out prompts (0.96x to 1.08x) | parity. GSM8K 1.15x, HumanEval 0.79x. Accuracy 118 of 127 (= BF16) against 115 for relaxed DFlash. |
| B200, Qwen3-32B | exact | 0.78x (one server), 0.53x to 0.62x (two servers), held-out | a loss |
| H200 32B; H100, A100, H200, B200 8B | exact | 0.52x to 0.84x, calibration prompts only | losses |
| A10G and L40S, Qwen3-4B | exact | 0.92x, 0.91x, calibration prompts only | losses |
| L4, Qwen3-4B, two servers | exact | 0.97x, calibration prompts only | level; relaxed is 4.58x BF16 against 3.74x for exact DFlash (relaxed DFlash was not run there) |
| Chat, summarization, QA, retrieval | exact | 0.59x to 0.72x on the L40S with 40 prompts per set (translation 0.97x); about 0.5x at 32B | losses |
| Natural-language sets, L40S | relaxed | chat 1.15x (1.03x to 1.31x), translation 1.18x (1.10x to 1.27x); summarization 0.97x, QA 0.90x, retrieval 0.88x | 40 prompts per set (`r40L_*`), two servers, self-sizing buffer; no accuracy score for these sets |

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

### Updates since initial handoff

- **Same-machine L40S one-server exact (`K=48`, on-policy GPTQ `NVFP4A16` replica,
  optimized plugin):** Confirmed **1.21x DFlash** (223.1 vs 183.7 tokens/s on 31 warm
  calibration prompts; 1.27x GSM8K, 1.08x HumanEval; 1.20x with `TINYML_HIER_PIPELINE=0`;
  16/16 GSM8K accuracy, 26/32 token-identical to DFlash). Data-free RTN `NVFP4A16`
  dropped agreement to ~98.3%–98.6% (0.97x DFlash), whereas on-policy GPTQ calibration
  restored ~99.35% agreement and cut BF16 verify calls by 29% (185 to 131).
- **B200 CUDA-graph GEMM benchmark (`gemm_bench/b200_graph.json`):** Inside CUDA graphs,
  `nvfp4_a4` (`mm_fp4` + `fp4_quantize`) is HBM bandwidth-bound on 32B decode/draft
  shapes (5.95–6.36 TB/s vs BF16 5.73–5.94 TB/s), whereas `nvfp4_a16` (`mm_bf16_fp4`)
  collapses on large-K `mlp down` (1.70–1.74 TB/s on 32B; 1.26–1.29 TB/s on 8B — slower
  than BF16), explaining the 2.6 TB/s server-level ceiling for W4A16 on B200.
- **One-server plugin (`sglang_plugin/tinyml_sglang/worker.py`):** Added tile-aligned
  verify width (`width = K` instead of `K + 1`), tighter `inner_budget`
  (`width - min(block, 8)`), `TINYML_HIER_PREFILL_GRAPH` default `0`, GPU-resident
  verify/commit (one scalar sync, zero H2D copies), native BF16 `topk(2)`, EOS exemption
  under `delta > 0`, SGLang `on_publish` mid-step overlap (`TINYML_HIER_PIPELINE=1`),
  and cumulative-risk early verification (`TINYML_HIER_RISK_CAP` and
  `TINYML_HIER_RISK_MIN_TOKENS`, packed into the 16-byte async metadata transfer with
  zero extra syncs; CPU-tested and ready for L40S validation).

## How to read a number

Three rules were learned the hard way. `tools/summarize.py` applies all of them.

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
| `tests/` | 375 CPU tests; `uv run --locked python -m pytest -q` |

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
| `TINYML_HIER_BUFFER` | Buffer size K; the BF16 pass covers K positions (tile-aligned) |
| `TINYML_HIER_DELTA` | Acceptance threshold; 0 is exact. In `hier` mode with a threshold above 0, a server that runs DFlash straight onto the BF16 target gets the same relaxed test, so one job measures the relaxed hierarchy and relaxed DFlash. |
| `TINYML_HIER_MARGIN` | Verify early when the replica's top-two logit gap is below this (`0` logs gaps only) |
| `TINYML_HIER_RISK_CAP` | Cumulative-risk cap (`> 0`, requires `TINYML_HIER_MARGIN > 0`); each emitted token adds `clamp(1 - gap / margin, 0)` (CPU-tested, ready for L40S validation) |
| `TINYML_HIER_RISK_MIN_TOKENS` | Minimum buffered tokens before cumulative-risk early verification triggers (default `16`) |
| `TINYML_HIER_PIPELINE` | `1` (default) overlaps round metadata D2H and next-round host prep via `on_publish`; `0` syncs after each round |
| `TINYML_HIER_PREFILL_GRAPH` | `1` captures a verifier prefill CUDA graph; `0` (default) keeps verifier prefill eager |
| `TINYML_HIER_TIMING` | `1` logs time per phase (slows the run; diagnosis only) |

The inner server also needs `--disable-overlap-schedule` and a `--context-length` above
the study's `max_seq_len`. A server whose own model is the BF16 target is left as stock
DFlash, so one job can measure DFlash and the hierarchy on the same machine.

## Jobs in flight

Launched on 2026-11-27 with `tools/launch.sh`; each measures plain BF16, DFlash and the
one-server hierarchy on the 256 held-out prompts in one job. `tools/status.sh` lists what
is still running; `tools/sync.sh NAME` downloads a finished run and its console log.

| Run | GPU | Question it answers |
| --- | --- | --- |
| `evalL_relaxed_pair` | L40S | The relaxed comparison (delta 1.0) in one job, with the replica quantized on 276 other prompts. The 1.32x above comes from separate jobs and the older replica. |
| `eval4_l4`, `eval4_a10` | L4, A10G | Qwen3-4B through the one-server engine. The two-server engine is at 0.97x and 0.92x there on calibration prompts. |

Two earlier runs were cut short when the Modal workspace reached its spend limit (since
raised). Their rows are on the Volume and in `.results/part/`:

| Run | GPU | What is missing |
| --- | --- | --- |
| `evalL_main2` | L40S | 256 held-out prompts. BF16, DFlash and 246 prompts of the exact two-server hierarchy are done; the relaxed two-server hierarchy and the QuantSpec-style scheme were not reached. |
| `r40L_hier2` | L40S | Natural-language sets with fixed buffers. BF16 and the exact hierarchy with buffer 32 are done; the other buffers and the relaxed rule were not reached. `r40L_adapt` (self-sizing buffer) is complete and is what the tables use. |

## Why the L40S wins and the B200 does not

The hierarchy gains only when a draft round checked by the replica is much cheaper than
one checked by BF16 (`experiments/tables/why.json`, exact check, weight-only replica):

| | L40S, Qwen3-8B | B200, Qwen3-32B |
| --- | --- | --- |
| Draft round checked by BF16 | 27.9 ms | 13.8 ms |
| Draft round checked by the replica | 12.9 ms | 9.4 ms |
| Saved per round | 15.0 ms | 4.4 ms |

On the L40S reading weights is nearly the whole step, so 4x smaller weights cut a round
by more than half. The B200 reads weights about 7x faster, so the parts that do not
shrink (the drafter, attention, per-round overhead) dominate, and its weight-only kernel
is slow on one layer (item 4 below). The hierarchy then pays one wide BF16 pass per
buffer (14.9 ms at 32B) for about four rounds of saving, which cancels out.

Even on the L40S the ceiling is low. Per token, DFlash costs 4.7 ms; the hierarchy's
replica rounds cost 2.6 ms and its BF16 buffer check 0.7 ms, so 1.43x DFlash if BF16
never rejected a token. Measured is 1.10x (two servers, calibration prompts): one
rejection discards the rest of the buffer, and on held-out prompts 21% of the tokens the
replica approved are thrown away (34.1 enter each check, 26.9 are kept). The relaxed
check recovers most of that, which is why it is the hierarchy's best setting.

Across the ten GPU and model combinations measured, the dividing line is memory type.
Run alone, the replica is 2.3x to 2.6x faster than BF16 on GDDR cards (L4, A10G, L40S)
and 1.0x to 2.0x on HBM cards (A100, H100, H200, B200). Expect the hierarchy to work on
a GDDR-memory GPU running the largest model that fits beside its replica; a quick test
on a new GPU is to time BF16 and the replica alone and look for a ratio near 2.5x.

## What to do next

In rough order of value:

1. **Validate `K=64`, cumulative-risk early verification (`TINYML_HIER_RISK_CAP`), and
   the optimized plugin on held-out prompts.** Re-benchmark the pipelined one-server
   worker (`TINYML_HIER_PIPELINE=1`) on L40S calibration (`calL_pair_plan`, `K=64` +
   risk cap) and held-out 256-prompt `evalL_pair_q276`, plus B200 32B (especially
   relaxed `K=128` and exact `K=64`).
2. **Quantize the replica on more prompts.** Going from 32 calibration sequences to 276
   other prompts raised the held-out exact-check lead on the L40S from 1.09x to 1.14x
   (`tools/build_quantcal.py`, manifest `quantcal`). Not yet tried: more prompts still,
   prompts closer to the test mix (HumanEval gains nothing: 1.01x), the same for the
   32B replica, and the relaxed rule with the new replica.
3. **Keep the buffer after a rejection.** One BF16 rejection discards the rest of the
   buffer, which is the gap between 1.14x and the 1.44x ceiling on the L40S. The idea:
   where the replica is unsure, also carry its second choice as a branch, so that BF16
   can switch branch instead of discarding. Not built yet.
4. **Finish the two runs cut short** (table above) if the QuantSpec-style scheme and the
   two-server relaxed hierarchy are wanted on held-out prompts.
5. **Make the weight-only replica as fast as the other one on the B200.** The kernel
   benchmark (`experiments/tables/gemm_bench_b200.json`) shows the 4-bit-activation
   matmul already reads weights at memory speed (6 TB/s), while the weight-only matmul
   drops to 1.7 TB/s on the tall MLP down projection. Two things were tried and did not
   pay: a mixed replica that quantizes activations only into that layer (agreement
   98.65%, 0.86x to 0.88x DFlash) and re-laying the weight out (1.25x at 16 rows). What
   is left is a kernel change that splits the work along the input width. Tree attention
   was discussed and deliberately not started.
6. **A second model family.** A DFlash drafter exists for Llama-3.1-8B, but the base
   model is gated on Hugging Face and needs an access token.
7. **A task where 4-bit quantization visibly hurts accuracy** would strengthen the case
   for the BF16 check beyond output identity.

## Pitfalls

- **Preparing a W4A16 replica.** `sglang_engine.prepare replica` needs
  `--nvfp4-activations bf16` explicitly for W4A16 and `--calibration` (on-policy GPTQ):
  data-free RTN loses ~0.8% agreement and erases the exact-check speedup on L40S.
- **Jobs and the local client.** `tools/launch.sh` launches detached, so a job keeps
  running on Modal if this machine sleeps or loses its connection (before that, a
  connection drop stopped every in-flight job). The local log stops at a disconnect;
  `tools/sync.sh NAME` fetches the complete one from `logs/NAME.log` on the Volume.
  Killing the local script does not stop the job: use `tools/status.sh`, then
  `uv run --locked modal app stop -y APP_ID`.
- **Spend limit.** A Modal workspace that reaches its spend limit stops every running
  container at once and refuses new jobs with "Workspace has exceeded its spend limit".
  This happened on 2026-11-27 and cut two runs short; the limit was raised afterwards.
- **Preemption.** Modal restarts a preempted container with the same input; an unfinished
  output folder is then renamed to `NAME.interrupted-N` so the run can start again.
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
