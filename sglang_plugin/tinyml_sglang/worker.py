"""The worker class the scheduler constructs in place of DFlashWorkerV2.

Built as a subclass at call time so importing this module needs no SGLang: the base
class is whatever `SpeculativeAlgorithm.create_worker` resolved (dflash_worker_v2.py:500).
Own attributes must be set before use: DFlashWorkerV2.__getattr__ delegates every
unknown name to the target worker (dflash_worker_v2.py:1487-1493).

Server layout for the hierarchical modes: stock DFLASH with the quantized replica Q as
`--model-path` and the drafter D as its draft model. This worker adds the BF16 target P
as a third, draft-type runner (`TpModelWorker(is_draft_worker=True)`), the in-tree
pattern for extra runners (speculative/draft_worker_common.py:72-121).
"""

import inspect
import json
import logging
import os
import sys
import time
from contextlib import ExitStack, contextmanager

logger = logging.getLogger(__name__)

TARGET_ENV = "TINYML_HIER_TARGET"  # BF16 verifier checkpoint (Hugging Face id or path).
REVISION_ENV = "TINYML_HIER_TARGET_REVISION"
BUFFER_ENV = "TINYML_HIER_BUFFER"  # K: replica tokens per BF16 verification.
ATTENTION_ENV = "TINYML_HIER_ATTENTION"  # Verifier attention backend; default: the replica's.
DELTA_ENV = "TINYML_HIER_DELTA"  # 0 = exact; > 0 accepts a token within delta of BF16's best logit.
# Verify early: when the replica emits a token whose top-two logit gap is below this, stop
# filling and let BF16 check now. Unset = fill the whole buffer; 0 = only count the gaps.
MARGIN_ENV = "TINYML_HIER_MARGIN"
# Cumulative-risk early verification: when set (> 0) alongside a positive MARGIN_ENV (T),
# each emitted token adds clamp(1 - gap / T, min=0) to the cycle's risk; verify early once
# cumulative risk reaches this cap and at least RISK_MIN_TOKENS_ENV tokens are buffered.
RISK_CAP_ENV = "TINYML_HIER_RISK_CAP"
RISK_MIN_TOKENS_ENV = "TINYML_HIER_RISK_MIN_TOKENS"
# Overlap the next replica round's host prep + attention plan with the trailing
# context-KV append via DFlashWorkerV2's on_publish hook. "0" syncs after each round.
PIPELINE_ENV = "TINYML_HIER_PIPELINE"
# Write one JSON line per BF16 verification to this file (see trace_row). For analysis
# runs only: it reads logits back from the GPU, so speeds measured with it are not quoted.
TRACE_ENV = "TINYML_HIER_TRACE"


def _flag(text: str, *, default: bool) -> bool:
    value = text.strip().lower()
    if not value:
        return default
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"expected a boolean flag ('0' or '1'), got {text!r}")


def settings(environ=os.environ) -> dict:
    target = environ.get(TARGET_ENV, "").strip()
    if not target:
        raise ValueError(f"{TARGET_ENV} must name the BF16 verifier checkpoint")
    buffer = int(environ.get(BUFFER_ENV, "32"))
    if buffer < 1:
        raise ValueError(f"{BUFFER_ENV} must be a positive number of tokens")
    margin = _margin(environ.get(MARGIN_ENV, ""))
    risk_cap = _risk_cap(environ.get(RISK_CAP_ENV, ""))
    if risk_cap is not None and not margin:
        raise ValueError(f"{RISK_CAP_ENV} requires a positive {MARGIN_ENV}")
    return {
        "target": target,
        "revision": environ.get(REVISION_ENV, "").strip() or None,
        "buffer": buffer,
        # One verify pass feeds [bonus, tokens[0..count-2]] (count positions) to score
        # count candidates, so width == buffer avoids 1-token GEMM tile-spill past K.
        "width": buffer,
        "attention": environ.get(ATTENTION_ENV, "").strip() or None,
        "delta": _delta(environ.get(DELTA_ENV, "0")),
        "margin": margin,
        "risk_cap": risk_cap,
        "risk_min_tokens": _risk_min_tokens(environ.get(RISK_MIN_TOKENS_ENV, "")),
        "pipeline": _flag(environ.get(PIPELINE_ENV, "1"), default=True),
        "trace": environ.get(TRACE_ENV, "").strip() or None,
    }


def _delta(text: str) -> float:
    value = float(text)
    if not (0 <= value < float("inf")):
        raise ValueError(f"{DELTA_ENV} must be a finite, nonnegative logit gap")
    return value


def _margin(text: str):
    if not text.strip():
        return None
    value = float(text)
    if not (0 <= value < float("inf")):
        raise ValueError(f"{MARGIN_ENV} must be a finite, nonnegative logit gap")
    return value


def _risk_cap(text: str):
    if not text.strip():
        return None
    value = float(text)
    if not (0 < value < float("inf")):
        raise ValueError(f"{RISK_CAP_ENV} must be a finite, positive risk threshold")
    return value


def _risk_min_tokens(text: str) -> int:
    if not text.strip():
        return 16
    value = int(text)
    if value < 0:
        raise ValueError(f"{RISK_MIN_TOKENS_ENV} must be a nonnegative number of tokens")
    return value


# Buckets for the replica's top-two logit gap. BF16 logits step by 0.25 at these
# magnitudes, so the first two buckets are exact ties and one step apart.
MARGIN_EDGES = (0.25, 0.5, 1.0, 2.0, 4.0)
MARGIN_LABELS = ("0", "0.25", "0.5-1", "1-2", "2-4", "4+")
RISK_SCALE = 1000  # Fixed-point scale for packing per-round risk into int32 metadata.


def margin_bucket(margin: float) -> int:
    return sum(margin >= edge for edge in MARGIN_EDGES)


def token_risk(margin: float, threshold: float) -> float:
    """Disagreement risk in [0, 1] for one token's replica top-two logit gap."""
    if threshold <= 0 or margin >= threshold:
        return 0.0
    return max(0.0, 1.0 - margin / threshold)


def round_risk(margins: list[float], threshold) -> float:
    """Total risk contributed by one round's emitted tokens."""
    if not threshold:
        return 0.0
    return sum(token_risk(margin, threshold) for margin in margins)


def unsure(margins: list[float], threshold) -> bool:
    """Whether a round emitted a token the replica barely preferred over its runner-up.

    Quantization changes the replica's choice only where BF16's own top two are close,
    so these are the positions where BF16 is likely to disagree. Verifying right after
    one keeps a rejection from costing the rest of a long buffer.
    """
    return bool(threshold) and any(margin < threshold for margin in margins)


def runner_up(top_two: list[list[int]], emitted: list[int]) -> list[int]:
    """The replica's second choice for each emitted token.

    At an exact tie the sort that produced `top_two` may list the emitted token second,
    so the runner-up is whichever of the two is not the token that was emitted.
    """
    return [second if first == token else first for (first, second), token in zip(top_two, emitted)]


def trace_row(*, request: str, start: int, round_tokens: list[int], margins: list[float],
              gaps: list[float], accepted: int, committed: int, second: bool, delta: float,
              argmax_matches=None, stop_mismatches=None, emitted=None, rejected_token=None, draft_ids=None,
              bf16_margins=None) -> dict:
    """One BF16 verification, with enough to replay other acceptance rules offline.

    gaps[i] is BF16's best logit minus its logit for the replica's token at buffer
    position i (0 where they agree), computed with the replica's tokens before it as
    context. The prefix accepted under any threshold d is the positions before the first
    gap above d, so one exact run answers "how much would a relaxed check have kept".
    margins[i] is the replica's own top-two gap there (empty unless gaps are counted).
    """
    return {
        **({"bf16_margins": bf16_margins} if bf16_margins is not None else {}),
        **({"draft_ids": draft_ids} if draft_ids is not None else {}),
        **({"rejected_token": rejected_token} if rejected_token is not None else {}),
        **({"emitted": emitted} if emitted is not None else {}),
        **({"argmax_matches": argmax_matches, "stop_mismatches": stop_mismatches}
           if argmax_matches is not None else {}),
        "request": request, "start": start, "rounds": len(round_tokens), "round_tokens": round_tokens,
        "drafted": len(gaps), "accepted": accepted, "committed": committed, "second": bool(second),
        "delta": delta, "gaps": list(gaps), "margins": [round(m, 3) for m in margins],
    }


def tally_margins(histogram: list, margins: list[float], accepted: int, rejected: bool) -> None:
    """Count gaps by outcome: [agreed, rejected] per bucket.

    Tokens before the first rejection agreed with BF16; the rejected one did not; the
    ones after it were never judged.
    """
    for position, margin in enumerate(margins[: accepted + int(rejected)]):
        histogram[margin_bucket(margin)][int(position == accepted)] += 1


def accepted_prefix(candidates: list[int], best: list[int], within: list[bool]) -> int:
    """How many leading candidates the verifier accepts.

    candidates[i] is the replica's token for the position the verifier scores in row i;
    best[i] is the verifier's own argmax there and within[i] says the candidate's logit
    is within delta of it (always False at delta = 0). Same rule as steve.verification.verify.
    """
    count = 0
    for candidate, top, close in zip(candidates, best, within):
        if candidate != top and not close:
            break
        count += 1
    return count


def request_stops(request):
    return frozenset(request.sampling_params.stop_token_ids or ()) | frozenset(
        getattr(request, "eos_token_ids", None) or ()
    )


def is_stop(tokens, stops):
    return (tokens.unsqueeze(-1) == stops).any(dim=-1)


def relaxed_matches(top, best, chosen, candidates, delta, stops):
    matches = best == candidates
    if delta <= 0:
        return matches
    near = (top - chosen) <= delta
    if stops is not None and stops.numel():
        near = near & ~is_stop(best, stops) & ~is_stop(candidates, stops)
    return matches | near


def relaxed_predict(torch, candidates, next_token_logits, bs: int, block: int, delta: float, stops=None):
    """Verifier argmax per block position, with near-misses forgiven.

    `candidates` is [bs, block]: the committed token, then the drafted ones. Row j of the
    logits scores the token at position j + 1, so candidate j + 1 replaces the argmax of
    row j when its logit is within delta of that row's best. The first row that is not
    forgiven keeps the true argmax, which is the correction the stock accept then emits;
    the last row (the bonus token after a fully accepted block) is never altered.
    """
    logits = next_token_logits.view(bs, block, -1)
    top, predict = logits.max(dim=-1)
    following = candidates[:, 1:].to(torch.long)
    rows = logits[:, :-1]
    chosen = rows.gather(-1, following.unsqueeze(-1)).squeeze(-1)
    matches = relaxed_matches(top[:, :-1], predict[:, :-1], chosen, following, delta, stops)
    predict[:, :-1] = torch.where(matches, following, predict[:, :-1])
    return predict


@contextmanager
def unquantized_draft(server_args):
    """Inside the block, a draft-type model loads as a plain (unquantized) checkpoint.

    A draft worker reads its quantization from the server arguments through SGLang's
    list of resolved overrides (configs/model_config.py from_server_args, last entry
    wins), and that is where a quantized drafter's flag lives. The BF16 verifier is
    draft-typed too, so without this it inherits the drafter's quantization and fails
    to load.
    """
    entry = ("tinyml_hier", {"speculative_draft_model_quantization": None})
    stash = getattr(server_args, "_resolved_overrides", None)
    created = stash is None
    if created:
        stash = server_args._resolved_overrides = []
    stash.append(entry)
    try:
        yield
    finally:
        stash.remove(entry)
        if created:
            del server_args._resolved_overrides


PREFILL_GRAPH_ENV = "TINYML_HIER_PREFILL_GRAPH"  # "1": capture a prefill graph for the verifier (default off).
TIMING_ENV = "TINYML_HIER_TIMING"  # "1": time each phase, waiting for the GPU at its edges.


class Stopwatch:
    """Wall time per phase of a hierarchical step, for diagnosis only.

    Timing a GPU phase needs a synchronize at both edges, which costs a little, so
    nothing is measured unless TINYML_HIER_TIMING=1.
    """

    def __init__(self, torch, enabled: bool):
        self.torch, self.enabled = torch, enabled
        self.seconds, self.calls, self.samples = {}, {}, {}

    @contextmanager
    def phase(self, name: str):
        if not self.enabled:
            yield
            return
        self.torch.cuda.synchronize()
        began = time.perf_counter()
        try:
            yield
        finally:
            self.torch.cuda.synchronize()
            elapsed = time.perf_counter() - began
            self.seconds[name] = self.seconds.get(name, 0.0) + elapsed
            self.calls[name] = self.calls.get(name, 0) + 1
            self.samples.setdefault(name, []).append(elapsed)

    def summary(self) -> str:
        """Mean and median per phase; the median ignores the slow first calls."""
        parts = []
        for name in self.seconds:
            ordered = sorted(self.samples[name])
            median = ordered[len(ordered) // 2]
            parts.append(
                f"{name} {1000 * self.seconds[name] / self.calls[name]:.1f} ms "
                f"(median {1000 * median:.1f}) x {self.calls[name]}"
            )
        return ", ".join(parts)


def inner_budget(width: int, block: int, remaining: int) -> int:
    """Replica tokens to collect before one verification.

    The verify graph holds `width` positions. Leaving `min(block, 8)` tokens of
    headroom lets another typical DFlash round fill close to the full graph without
    leaving a quarter of the verify pass empty; the request's remaining token budget
    caps it further.
    """
    return max(1, min(width - min(block, 8), remaining))


def width_override(spec, width: int) -> dict:
    """Spec leaves that size a runner's verify graph and its logits rows.

    The decode graph runner captures TARGET_VERIFY at one static width read from
    `speculative_num_draft_tokens` (runner/decode_cuda_graph_runner.py:381-404), and the
    shared logits buffer takes its rows from the larger of that and
    `max_speculative_num_draft_tokens` (runtime_context.py:2014-2030).
    """
    names = ("speculative_num_draft_tokens", "max_speculative_num_draft_tokens")
    return {name: width for name in names if name in spec}


class Verifier:
    """The BF16 target as a draft-type runner beside the stock replica + drafter pair."""

    def __init__(self, owner, module, config: dict, worker, runner):
        self.owner, self.module, self.config = owner, module, config
        self.worker, self.runner = worker, runner
        self._offsets = self._spec_info = self._embed = None
        self.graph_replays = 0
        self.causal_probe = None
        if probe_file := os.environ.get("TINYML_CAUSAL_PROBE"):
            from .causality import CausalProbe
            self.causal_probe = CausalProbe(probe_file)

    @classmethod
    def build(cls, owner, module, *, server_args, gpu_id, nccl_port, target_worker):
        from sglang.srt.runtime_context import get_spec
        from sglang.srt.speculative.draft_worker_common import build_draft_tp_worker

        config = settings()
        replica_runner = target_worker.model_runner
        backend = config["attention"]
        if backend is None:
            # The replica's own decode backend, which is also what verifies in-graph
            # (trtllm_mha on SM100). Left to the draft default it resolves to fa4,
            # whose decode step measured slower for a full causal LM.
            from sglang.srt.runtime_context import attention_backends

            backend = attention_backends()[1]
        spec = get_spec()
        # A draft-type worker reads its checkpoint from the spec bag
        # (managers/tp_worker.py:468-485); the override is scoped to this construction.
        with ExitStack() as stack:
            stack.enter_context(unquantized_draft(server_args))
            stack.enter_context(module.draft_pp_context())
            stack.enter_context(module.draft_tp_context(owner.draft_parallel_layout))
            stack.enter_context(
                spec.override(
                    speculative_draft_model_path=config["target"],
                    speculative_draft_model_revision=config["revision"],
                    # The verifier is plain BF16 whatever the drafter is; a quantized
                    # drafter's flag would otherwise be applied to it and fail to load.
                    speculative_draft_model_quantization=None,
                    **width_override(spec, config["width"]),
                )
            )
            bundle = build_draft_tp_worker(
                server_args=server_args,
                gpu_id=gpu_id,
                nccl_port=nccl_port,
                target_model_config=replica_runner.model_config,
                algo_label="DFLASH",
                attention_backend_override=backend,
                random_seed=target_worker.random_seed,
                load_group=module.get_pp_stage_load_group(),
            )
        verifier = cls(owner, module, config, bundle.draft_worker, bundle.draft_model_runner)
        risk_info = (
            f", margin={config['margin']:g}, risk_cap={config['risk_cap']:g}, "
            f"risk_min={config['risk_min_tokens']}"
            if config["risk_cap"] is not None
            else (f", margin={config['margin']:g}" if config["margin"] is not None else "")
        )
        verifier.log(
            "built %s (attention=%s, buffer=%d, pipeline=%d%s)",
            config["target"],
            bundle.resolved_attention_backend,
            config["buffer"],
            int(config["pipeline"]),
            risk_info,
        )
        return verifier

    def _scope(self, *, width: bool):
        from sglang.srt.runtime_context import get_spec

        stack = ExitStack()
        stack.enter_context(self.module.draft_pp_context())
        stack.enter_context(self.module.draft_tp_context(self.owner.draft_parallel_layout))
        if width:
            spec = get_spec()
            stack.enter_context(spec.override(**width_override(spec, self.config["width"])))
        return stack

    def alloc_memory_pool(
        self, memory_pool_config=None, req_to_token_pool=None, token_to_kv_pool_allocator=None
    ):
        # Shares the replica's request->token rows and slot allocator, so one position
        # means the same KV slot id in all three pools; its KV tensors are its own.
        with self._scope(width=False):
            self.worker.alloc_memory_pool(
                memory_pool_config=memory_pool_config,
                req_to_token_pool=req_to_token_pool,
                token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            )
        self.log("KV pool allocated")

    def init_attention_backends(self):
        with self._scope(width=True):
            self.worker.init_attention_backends()

    def init_cuda_graphs(self):
        with self._scope(width=True):
            self.worker.init_cuda_graphs(capture_decode_cuda_graph=True)
        with self._scope(width=False):
            self._capture_prefill_graph()
        graph = getattr(self.runner, "decode_cuda_graph_runner", None)
        self.log(
            "verify graph ready: captured width %s (wanted %d), mode %s",
            getattr(graph, "captured_req_width", "?"),
            self.config["width"],
            getattr(graph, "capture_forward_mode", "?"),
        )

    def _capture_prefill_graph(self):
        """Optionally put the verifier's prompt pass on a captured graph.

        Defaults to eager (TINYML_HIER_PREFILL_GRAPH=0): capturing 39 prefill graphs
        measured 0% speed gain on B200 and L40S (cebc7fd:experiments/LOG.md #33)
        while costing startup time and VRAM. Set TINYML_HIER_PREFILL_GRAPH=1 to capture them.
        """
        if not _flag(os.environ.get(PREFILL_GRAPH_ENV, "0"), default=False):
            self.log("prefill graph: off (set %s=1 to enable)", PREFILL_GRAPH_ENV)
            return
        from sglang.srt.model_executor.cuda_graph_config import (
            Backend,
            Phase,
            check_cuda_graph_backend,
        )

        if not check_cuda_graph_backend(Phase.PREFILL, Backend.BREAKABLE):
            self.log("prefill graph: not captured (the prefill graph backend is not 'breakable')")
            return
        self.runner.init_prefill_cuda_graph(force_for_draft_worker=True)
        captured = getattr(self.runner, "prefill_cuda_graph_runner", None) is not None
        self.log("prefill graph: %s", "captured" if captured else "not captured")

    # --- Runtime (mode "hier") -------------------------------------------------------

    def record(self, *, rounds: int, drafted: int, committed: int, margins=(), accepted: int = 0,
               second: bool = False) -> None:
        """Running totals, logged every 500 verifications (warning level is visible)."""
        totals = self.__dict__.setdefault("_totals", {"cycles": 0, "rounds": 0, "drafted": 0, "committed": 0})
        if margins:
            histogram = self.__dict__.setdefault("_margins", [[0, 0] for _ in MARGIN_LABELS])
            tally_margins(histogram, list(margins), accepted, rejected=accepted < drafted)
            if accepted < drafted and accepted < len(margins):
                # Per gap bucket: [rejections, rejections where BF16 chose the replica's
                # second choice, replica tokens discarded after them].
                lost = self.__dict__.setdefault("_rejections", [[0, 0, 0] for _ in MARGIN_LABELS])
                row = lost[margin_bucket(margins[accepted])]
                row[0] += 1
                row[1] += int(second)
                row[2] += drafted - accepted - 1
        totals["cycles"] += 1
        totals["rounds"] += rounds
        totals["drafted"] += drafted
        totals["committed"] += committed
        if totals["cycles"] <= 5:
            # The first few verifications in full, to make a wrong step visible at once.
            self.log(
                "verification %d: %d replica rounds, %d drafted, %d committed",
                totals["cycles"], rounds, drafted, committed,
            )
        if totals["cycles"] % 500 == 0:
            self.log(
                "%d verifications: %.2f replica rounds, %.1f drafted and %.1f committed tokens "
                "each; %d graph replays",
                totals["cycles"], totals["rounds"] / totals["cycles"],
                totals["drafted"] / totals["cycles"], totals["committed"] / totals["cycles"],
                self.graph_replays,
            )
        if "_margins" in self.__dict__ and totals["cycles"] % 500 == 0:
            self.log(
                "replica top-two gap, agreed/rejected by BF16: %s",
                ", ".join(
                    f"{label}: {agreed}/{refused}"
                    for label, (agreed, refused) in zip(MARGIN_LABELS, self._margins)
                ),
            )
        if "_rejections" in self.__dict__ and totals["cycles"] % 500 == 0:
            self.log(
                "rejections by replica top-two gap, rejected/BF16 chose the replica's second choice/tokens discarded: %s",
                ", ".join(
                    f"{label}: {count}/{chose}/{discarded}"
                    for label, (count, chose, discarded) in zip(MARGIN_LABELS, self._rejections)
                ),
            )
        if self.watch.enabled and (totals["cycles"] in (50, 200) or totals["cycles"] % 250 == 0):
            self.log("timing per call: %s", self.watch.summary())

    def trace(self, row: dict) -> None:
        """Append one verification to the trace file (TINYML_HIER_TRACE)."""
        handle = self.__dict__.get("_trace_file")
        if handle is None:
            path = self.config["trace"]
            os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
            handle = self._trace_file = open(path, "a", buffering=1)
        handle.write(json.dumps(row) + "\n")

    @property
    def watch(self) -> "Stopwatch":
        if "_watch" not in self.__dict__:
            self._watch = Stopwatch(self.module.torch, os.environ.get(TIMING_ENV) == "1")
        return self._watch

    def prefill(self, batch):
        """Run the prompt through the verifier; returns its greedy next token ids.

        Same ScheduleBatch the replica prefills, so the verifier's KV for the prompt
        lands at the same slot ids in its own pool.
        """
        torch = self.module.torch
        with torch.inference_mode(), self._scope(width=False):
            output = self.worker.forward_batch_generation(batch)
        return output.next_token_ids

    def _ready(self, device):
        if getattr(self, "_offsets", None) is None:
            torch = self.module.torch
            width = self.config["width"]
            self._offsets = torch.arange(width, dtype=torch.int64, device=device)
            self._positions_2d = torch.empty((1, width), dtype=torch.int64, device=device)
            self._num_token_non_padded = torch.full((), width, dtype=torch.int32, device=device)
            self._spec_info = self.module.make_draft_block_spec_info(
                draft_token_num=width, device=device
            )
            model = self.runner.model
            embed = getattr(model, "get_input_embeddings", None)
            self._embed = embed() if callable(embed) else model.model.embed_tokens

    def _ready_step(self, device, block: int):
        """Pre-allocate reusable step buffers and private D2H sync primitives."""
        if (
            getattr(self, "_step_device", None) == device
            and getattr(self, "_step_block", None) == block
        ):
            return
        torch = self.module.torch
        width = self.config["width"]
        is_cuda = device.type == "cuda"
        self._ids = torch.empty((1, width), dtype=torch.long, device=device)
        self._candidates = torch.empty((width,), dtype=torch.long, device=device)
        self._meta_gpu = torch.empty((4,), dtype=torch.int32, device=device)
        self._meta_cpu = torch.empty((4,), dtype=torch.int32, device="cpu", pin_memory=is_cuda)
        self._margins_cpu = torch.empty(
            (block,), dtype=torch.float32, device="cpu", pin_memory=is_cuda
        )
        self._block_offsets = torch.arange(block, dtype=torch.int32, device=device)
        self._block_sentinel = torch.tensor(block, dtype=torch.int32, device=device)
        self._zero_i32 = torch.tensor(0, dtype=torch.int32, device=device)
        self._zero_f32 = torch.tensor(0.0, dtype=torch.float32, device=device)
        self._out_slot = 0
        self._padded_bufs = self._accept_len_bufs = self._bonus_bufs = None
        if is_cuda:
            self._d2h_stream = torch.cuda.Stream(device=device)
            self._publish_event = torch.cuda.Event()
            self._d2h_done = torch.cuda.Event()
        else:
            self._d2h_stream = self._publish_event = self._d2h_done = None
        self._step_device = device
        self._step_block = block

    def _stops_tensor(self, stops: frozenset, device):
        if (
            getattr(self, "_stops_key", None) != stops
            or getattr(self, "_stops_gpu", None) is None
            or self._stops_gpu.device != device
        ):
            torch = self.module.torch
            self._stops_gpu = torch.tensor(sorted(stops), dtype=torch.long, device=device)
            self._stops_key = stops
        return self._stops_gpu

    def _pack_round_meta(
        self, commit_lens, out_tokens, stops_gpu, margins, threshold, risk_cap, block: int
    ):
        """Pack [emitted, first_stop_pos_or_block, hit_margin, risk_milli] on GPU in one tensor."""
        torch = self.module.torch
        emitted = commit_lens.reshape(-1)[0].to(torch.int32)
        toks = out_tokens.reshape(-1)
        n = min(block, toks.numel())
        if stops_gpu.numel() > 0 and n > 0:
            offsets = self._block_offsets[:n]
            stop_mask = (offsets < emitted) & (toks[:n].unsqueeze(1) == stops_gpu).any(dim=1)
            stop_pos = torch.where(stop_mask, offsets, self._block_sentinel).min()
        else:
            stop_pos = self._block_sentinel
        if threshold and margins is not None:
            m_n = min(n, margins.numel())
            active = self._block_offsets[:m_n] < emitted
            if risk_cap is not None:
                hit_margin = self._zero_i32
                per_tok = (1.0 - margins[:m_n] / threshold).clamp(min=0.0)
                round_r = torch.where(active, per_tok, self._zero_f32).sum()
                risk_milli = torch.round(round_r * RISK_SCALE).to(torch.int32)
            else:
                hit_margin = (active & (margins[:m_n] < threshold)).any().to(torch.int32)
                risk_milli = self._zero_i32
        else:
            hit_margin = self._zero_i32
            risk_milli = self._zero_i32
        return torch.stack((emitted, stop_pos, hit_margin, risk_milli), out=self._meta_gpu)

    def _stage_round_meta(
        self,
        commit_lens,
        out_tokens,
        stops_gpu,
        margins,
        threshold,
        risk_cap,
        block: int,
        *,
        copy_margins: bool,
    ):
        """Stage round metadata on _d2h_stream right after _accept_block."""
        torch = self.module.torch
        self._pack_round_meta(
            commit_lens, out_tokens, stops_gpu, margins, threshold, risk_cap, block
        )
        if self._d2h_stream is not None:
            self._publish_event.record()
            self._d2h_stream.wait_event(self._publish_event)
            with torch.cuda.stream(self._d2h_stream):
                self._meta_cpu.copy_(self._meta_gpu, non_blocking=True)
                if copy_margins and margins is not None:
                    n = min(block, margins.numel())
                    self._margins_cpu[:n].copy_(margins[:n], non_blocking=True)
            self._d2h_done.record(self._d2h_stream)
        else:
            self._meta_cpu.copy_(self._meta_gpu)
            if copy_margins and margins is not None:
                n = min(block, margins.numel())
                self._margins_cpu[:n].copy_(margins[:n])

    def _read_staged_meta(self) -> tuple[int, int, int, int]:
        if self._d2h_done is not None:
            self._d2h_done.synchronize()
        emitted, stop_pos, hit_margin, risk_milli = self._meta_cpu.tolist()
        return int(emitted), int(stop_pos), int(hit_margin), int(risk_milli)

    def _next_commit_buffers(
        self,
        *,
        token_dtype,
        accept_dtype,
        accept_device,
        bonus_dtype,
        bonus_device,
    ):
        """Double-buffered commit outputs, mirroring DFlashWorkerV2's 2-slot ring."""
        torch = self.module.torch
        width = self.config["width"]
        device = self._candidates.device
        slot = self._out_slot
        self._out_slot = (slot + 1) % 2
        if (
            self._padded_bufs is None
            or self._padded_bufs[0].dtype != token_dtype
            or self._padded_bufs[0].device != device
        ):
            self._padded_bufs = (
                torch.empty((width,), dtype=token_dtype, device=device),
                torch.empty((width,), dtype=token_dtype, device=device),
            )
        if (
            self._accept_len_bufs is None
            or self._accept_len_bufs[0].dtype != accept_dtype
            or self._accept_len_bufs[0].device != accept_device
        ):
            self._accept_len_bufs = (
                torch.empty((1,), dtype=accept_dtype, device=accept_device),
                torch.empty((1,), dtype=accept_dtype, device=accept_device),
            )
        if (
            self._bonus_bufs is None
            or self._bonus_bufs[0].dtype != bonus_dtype
            or self._bonus_bufs[0].device != bonus_device
        ):
            self._bonus_bufs = (
                torch.empty((1,), dtype=bonus_dtype, device=bonus_device),
                torch.empty((1,), dtype=bonus_dtype, device=bonus_device),
            )
        return self._padded_bufs[slot], self._accept_len_bufs[slot], self._bonus_bufs[slot]

    def verify(self, batch, prefix_lens, committed_cpu, ids):
        """One teacher-forced pass over `ids` ([bs, width]) from position prefix_lens.

        Mirrors the stock draft forward (dflash_worker_v2.py:3334-3389), which is how a
        draft-type runner replays its TARGET_VERIFY graph: direct ForwardBatch, the
        window's KV slots from the shared req_to_token rows, and input_embeds, which the
        captured graph reads instead of input_ids (decode_cuda_graph_runner.py:1531-1545).
        Returns next-token logits, one row per input position.
        """
        m = self.module
        torch = m.torch
        runner, width = self.runner, self.config["width"]
        bs, device = ids.shape[0], ids.device
        self._ready(device)
        if bs == 1:
            positions = torch.add(
                prefix_lens.to(torch.int64).unsqueeze(1), self._offsets, out=self._positions_2d
            ).reshape(-1)
            num_non_padded = self._num_token_non_padded
        else:
            positions = (prefix_lens.to(torch.int64).unsqueeze(1) + self._offsets).reshape(-1)
            num_non_padded = torch.full((), bs * width, dtype=torch.int32, device=device)
        cache_loc = m.assign_extend_cache_locs_func(
            req_pool_indices=batch.req_pool_indices,
            req_to_token=runner.req_to_token_pool.req_to_token,
            start_offset=prefix_lens,
            end_offset=prefix_lens + width,
            batch_size=bs,
            draft_token_num=width,
            device=device,
        )
        # Host bound of the KV this pass may touch: committed prefix + one window.
        seq_lens_cpu = (committed_cpu.to(torch.int32) + width).contiguous()
        plan = runner.runner_ids.plan(
            req_pool_indices=batch.req_pool_indices,
            seq_lens=prefix_lens,
            seq_lens_cpu=seq_lens_cpu,
            write_virtual=cache_loc,
            read_extent=width,
        )
        embeds = self._embed(ids)
        forward_batch = m.ForwardBatch(
            forward_mode=m.ForwardMode.TARGET_VERIFY,
            batch_size=bs,
            input_ids=ids.reshape(-1),
            req_pool_indices=batch.req_pool_indices,
            seq_lens=prefix_lens,
            out_cache_loc=cache_loc,
            seq_lens_sum=int(seq_lens_cpu.sum()),
            seq_lens_cpu=seq_lens_cpu,
            positions=positions,
            input_embeds=embeds.view(-1, embeds.shape[-1]),
            spec_algorithm=m.SpeculativeAlgorithm.DFLASH,
            spec_info=self._spec_info,
            capture_hidden_mode=m.CaptureHiddenMode.NULL,
            num_token_non_padded=(
                num_non_padded if m.enable_num_token_non_padded() else None
            ),
            global_num_token_non_padded_cpu=bs * width,
            can_run_decode_cuda_graph=batch.can_run_decode_cuda_graph,
        )
        plan.bind(forward_batch, runner.runner_ids)
        with torch.inference_mode(), self._scope(width=False):
            output = runner.forward(forward_batch)
        self.graph_replays += int(bool(getattr(output, "can_run_graph", False)))
        return output.logits_output.next_token_logits.view(bs, width, -1)

    def log(self, message: str, *args) -> None:
        memory = ""
        try:
            import torch

            free, total = torch.cuda.mem_get_info()
            memory = f" [GPU {(total - free) / 2**30:.1f} of {total / 2**30:.1f} GiB in use]"
        except Exception:  # Diagnostics only.
            pass
        # Warning level: the servers run with --log-level warning.
        logger.warning("tinyml_sglang verifier: " + message + memory, *args)


_RESERVE_CLASSES: dict = {}


def build_worker_class(base: type, mode: str) -> type:
    module = sys.modules[base.__module__]
    relax_delta = _delta(os.environ.get(DELTA_ENV, "0")) if mode == "relaxed" else 0.0
    fwd_params = inspect.signature(base.forward_batch_generation).parameters
    supports_on_publish = "on_publish" in fwd_params or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in fwd_params.values()
    )

    class HierDFlashWorker(base):
        tinyml_hier_mode = mode

        def __init__(self, *args, **kwargs):
            self._hier_verifier = None
            self._acl = None
            self._fixed_hier_rounds = int(os.environ.get("TINYML_BATCHED_HIER_ROUNDS", "0"))
            self._seen_hier_batches = set()
            self._shared_prefill = _flag(os.environ.get("TINYML_HIER_SHARED_PREFILL", "0"), default=False)
            self._relaxed_stop_sets = ()
            self._relaxed_stop_key = self._relaxed_stop_tensor = None
            super().__init__(*args, **kwargs)
            if (os.getenv("STEVE_T1") == "1" or os.getenv("STEVE_SCREEN") == "1"
                    or os.getenv("STEVE_TEACHER")):
                from .acl_diagnostics import Extension
                self._acl = Extension(mode, relax_delta, int(self.block_size))
                if self._fixed_hier_rounds or (mode == "hier" and not self._shared_prefill):
                    raise ValueError("ACL evaluation requires the single-request shared-prefill worker")
            logger.warning(
                "tinyml_sglang: %s constructed over %s (mode=%s)",
                type(self).__name__,
                base.__name__,
                mode,
            )
            if mode in ("passthrough", "relaxed") or not getattr(self, "_hosts_draft", True):
                return
            arguments = dict(inspect.signature(base.__init__).bind(self, *args, **kwargs).arguments)
            arguments.pop("self", None)
            self._hier_verifier = Verifier.build(self, module, **arguments)

        def _maybe_build_draft_sampler(self):
            # A quantized replica normally uses the eager head path. Never let
            # an argmax-only capture bypass the probability cache in this arm.
            if mode == "hier" and self._acl is not None and self._acl.full:
                return None
            return super()._maybe_build_draft_sampler()

        def _greedy_sample_from_vocab_parallel_head(self, *, hidden_states, lm_head, chunk_size=256):
            if mode != "hier" or self._acl is None or not self._acl.full:
                return super()._greedy_sample_from_vocab_parallel_head(
                    hidden_states=hidden_states, lm_head=lm_head, chunk_size=chunk_size
                )
            # Unlike the direct worker, DFlash here borrows the replica's
            # loaded W8 head. Use the same projection as the native eager path.
            from .distribution_draft import draw_replica_head
            return draw_replica_head(self._acl, lm_head, hidden_states, int(self.block_size))

        def alloc_memory_pool(self, *args, **kwargs):
            super().alloc_memory_pool(*args, **kwargs)
            if self._hier_verifier is not None:
                self._hier_verifier.alloc_memory_pool(*args, **kwargs)

        def init_attention_backends(self):
            super().init_attention_backends()
            if self._hier_verifier is not None:
                self._hier_verifier.init_attention_backends()

        def init_cuda_graphs(self):
            super().init_cuda_graphs()
            if self._hier_verifier is not None:
                self._hier_verifier.init_cuda_graphs()

        # --- Mode "relaxed": stock DFlash with the same lenient accept rule ----------
        # The like-for-like baseline for a relaxed hierarchy: no replica, no verifier,
        # only the acceptance test changes.

        def _can_skip_verify_logits(self, batch, sampling_info):
            if relax_delta > 0 or self._acl is not None:
                return False  # The gap test needs the logits, not just their argmax.
            verifier = getattr(self, "_hier_verifier", None)
            if mode == "hier" and verifier is not None and verifier.config["margin"] is not None:
                return False  # Margin tracking needs the replica's full logits.
            return super()._can_skip_verify_logits(batch, sampling_info)

        def _accept_block(self, **kwargs):
            logits = kwargs.get("next_token_logits")
            if self._acl is not None:
                if self._acl.stock and not getattr(self, "_steve_checked_stock", False):
                    if (not module.is_dflash_sampling_verify_available()
                            or getattr(self, "_selector_sample", None) is not None):
                        raise RuntimeError("Pinned native DFlash sampling kernel is unavailable")
                    logger.warning("STEVE using native DFlash sampling verification kernel")
                    self._steve_checked_stock = True
                self._acl.block(kwargs)
            elif relax_delta > 0 and logits is not None:
                device = logits.device
                key = (self._relaxed_stop_sets, device)
                if key != self._relaxed_stop_key:
                    stops = [sorted(ids) for ids in self._relaxed_stop_sets]
                    size = max(map(len, stops), default=0)
                    self._relaxed_stop_tensor = None
                    if size:
                        padded = [ids + [-1] * (size - len(ids)) for ids in stops]
                        self._relaxed_stop_tensor = module.torch.tensor(padded, device=device)[:, None, :]
                    self._relaxed_stop_key = key
                kwargs["target_predict"] = relaxed_predict(
                    module.torch, kwargs["candidates"], logits, kwargs["bs"],
                    int(self.block_size), relax_delta, self._relaxed_stop_tensor,
                )
            verifier = getattr(self, "_hier_verifier", None)
            if mode == "hier" and verifier is not None and logits is not None and (
                verifier.config["margin"] is not None
            ):
                # Row i scores the i-th token this round emits (accepted drafts, then
                # the replica's own next token), so its top-two gap is that token's.
                # Run topk(2) in native dtype (BF16) and cast only the 2 values to FP32.
                top_two = logits.view(kwargs["bs"], int(self.block_size), -1).topk(2, dim=-1)
                top = top_two.values.float()
                self._hier_margins = (top[..., 0] - top[..., 1])[0]
                self._hier_top_two = top_two.indices[0]  # [block, 2] token ids, best first.
            out = super()._accept_block(**kwargs)
            if self._acl is not None:
                self._acl.after_block(out)
            if mode == "hier" and verifier is not None:
                # Tuple layout (dflash_worker_v2.py:2925):
                # (accept_len, commit_lens, bonus, out_tokens, new_seq_lens, cap_trim_lens).
                self._hier_round_out = (out[1], out[3])
            return out

        # --- Mode "hier": only BF16-verified tokens leave a scheduler step ------------

        def _hier_reserve(self, draft_input):
            """Reserve KV slots for a whole buffer plus one block per step.

            The stock reserve is 2 x block (dflash_info_v2.py:145-157); a hierarchical
            step writes up to width - 1 + block positions past the committed prefix.
            """
            verifier = self._hier_verifier
            if verifier is None or mode != "hier" or draft_input is None:
                return draft_input
            tokens = -(-(verifier.config["width"] + int(self.block_size)) // 2)
            stock = type(draft_input)
            patched = _RESERVE_CLASSES.get((stock, tokens))
            if patched is None:

                class HierDraftInput(stock):
                    def prepare_for_decode(self, batch):
                        from sglang.srt.runtime_context import get_spec

                        with get_spec().override(speculative_num_draft_tokens=tokens):
                            return super().prepare_for_decode(batch)

                patched = _RESERVE_CLASSES[(stock, tokens)] = HierDraftInput
            draft_input.__class__ = patched
            return draft_input

        def _make_next_draft_input_prefill(self, **kwargs):
            return self._hier_reserve(super()._make_next_draft_input_prefill(**kwargs))

        def _make_next_draft_input_decode(self, **kwargs):
            return self._hier_reserve(super()._make_next_draft_input_decode(**kwargs))

        def forward_batch_generation(self, batch, *args, **kwargs):
            verifier = self._hier_verifier
            extension = self._acl
            if extension is not None and not batch.forward_mode.is_idle():
                extension.start(batch, request_stops(batch.reqs[0]))
            if mode == "relaxed" and not batch.forward_mode.is_idle():
                self._relaxed_stop_sets = tuple(request_stops(req) for req in batch.reqs)
            if verifier is None or mode != "hier" or batch.forward_mode.is_idle():
                if (extension is not None and extension.replay and not batch.forward_mode.is_idle()
                        and (batch.forward_mode.is_extend() or batch.is_extend_in_batch)):
                    return extension.prefill(super().forward_batch_generation(batch, *args, **kwargs))
                return super().forward_batch_generation(batch, *args, **kwargs)
            if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
                if self._shared_prefill:
                    from .shared_prefill import shared_prefill_target
                    with shared_prefill_target(self, verifier):
                        result = super().forward_batch_generation(batch, *args, **kwargs)
                        return extension.prefill(result) if extension is not None else result
                # The verifier decides the first token; the replica and drafter then
                # start from it. Verifier first: the stock step rewrites the batch.
                with verifier.watch.phase("prefill BF16"):
                    first = verifier.prefill(batch)
                with verifier.watch.phase("prefill replica+drafter"):
                    result = super().forward_batch_generation(batch, *args, **kwargs)
                first = first.to(result.next_token_ids.dtype).view_as(result.next_token_ids)
                result.next_token_ids = first
                result.next_draft_input.bonus_tokens = first
                return result
            if self._fixed_hier_rounds:
                from .batched import fixed_round_step

                publish = args[0] if args else kwargs.get("on_publish")
                # Inner advances are private. Publish only the verified lanes.
                tail = args[1:] if args else ()
                opts = {k:v for k,v in kwargs.items() if k != "on_publish"}
                native = super().forward_batch_generation
                return fixed_round_step(self, batch, lambda b: native(b, None, *tail, **opts),
                                        self._fixed_hier_rounds, publish)
            return self._hier_cycle(batch, args, kwargs)

        def _hier_cycle(self, batch, args, kwargs):
            with self._hier_verifier.watch.phase("whole step"):
                return self._hier_step(batch, args, kwargs)

        def _hier_step(self, batch, args, kwargs):
            torch = module.torch
            verifier = self._hier_verifier
            width, block = verifier.config["width"], int(self.block_size)
            if len(batch.reqs) != 1:
                raise RuntimeError("The hierarchical worker serves one request at a time")
            request = batch.reqs[0]
            params = request.sampling_params
            stops = request_stops(request)
            remaining = max(1, int(params.max_new_tokens) - len(request.output_ids))
            # Keep graph and allocation sizes unchanged. Only the number
            # of buffered tokens changes at a verifier boundary.
            active = self._acl.active_cap(width) if self._acl is not None else width
            budget = inner_budget(active, block, remaining)

            first_input = batch.spec_info
            start_lens = batch.seq_lens.clone()
            device = start_lens.device
            committed_cpu = (
                batch.seq_lens_cpu.clone() if batch.seq_lens_cpu is not None
                else start_lens.to("cpu")
            )
            bonus = first_input.bonus_tokens.clone()
            carried = {
                name: getattr(first_input, name)
                for name in ("nxt_kv_lens_cpu", "nxt_kv_lens_sum", "max_top_k", "uniform_top_k_value")
                if hasattr(first_input, name)
            }

            verifier._ready_step(device, block)
            stops_gpu = verifier._stops_tensor(stops, device)
            candidates = verifier._candidates
            threshold = verifier.config["margin"]
            risk_cap = verifier.config.get("risk_cap")
            risk_min_tokens = verifier.config.get("risk_min_tokens", 16)
            risk_cap_milli = (
                max(1, int(round(risk_cap * RISK_SCALE))) if risk_cap is not None else None
            )
            # Only copy per-token margins to host when logging histograms (MARGIN without
            # RISK_CAP); cumulative-risk folds risk_milli into the 16-byte _meta_gpu tensor.
            log_margins = threshold is not None and risk_cap is None
            tracing = bool(verifier.config.get("trace"))
            use_pipeline = verifier.config["pipeline"] and supports_on_publish

            # --- 1) Fill: stock replica + drafter rounds, keeping tokens GPU-resident.
            # With pipelining enabled, an on_publish hook stages the 16-byte round
            # summary onto a private D2H stream right after _accept_block (before
            # DFlash's context-KV append), overlapping the next round's host prep and
            # attention plan with the trailing context-KV append on GPU.
            total, raw_emitted, rounds, cycle_risk_milli, result = 0, 0, 0, 0, None
            margins, runners_up, round_tokens = [], [], []
            while True:
                self._hier_margins = None
                self._hier_round_out = None
                published = False
                round_args, round_kwargs = args, kwargs
                if use_pipeline:
                    orig_on_publish = args[0] if args else kwargs.get("on_publish")

                    def _on_publish(new_seq_lens, *p_args, **p_kwargs):
                        nonlocal published
                        if self._hier_round_out is not None:
                            commit_lens, out_tokens = self._hier_round_out
                            verifier._stage_round_meta(
                                commit_lens,
                                out_tokens,
                                stops_gpu,
                                self._hier_margins,
                                threshold,
                                risk_cap,
                                block,
                                copy_margins=log_margins,
                            )
                            published = True
                        if orig_on_publish is not None:
                            orig_on_publish(new_seq_lens, *p_args, **p_kwargs)

                    if args:
                        round_args = (_on_publish, *args[1:])
                    else:
                        round_kwargs = {**kwargs, "on_publish": _on_publish}

                with verifier.watch.phase("replica round"):
                    result = super().forward_batch_generation(batch, *round_args, **round_kwargs)
                rounds += 1

                if published:
                    emitted, stop_pos, hit_margin, risk_milli = verifier._read_staged_meta()
                    if log_margins and self._hier_margins is not None:
                        margins.extend(verifier._margins_cpu[:emitted].tolist())
                else:
                    verifier._pack_round_meta(
                        result.accept_lens,
                        result.next_token_ids,
                        stops_gpu,
                        self._hier_margins,
                        threshold,
                        risk_cap,
                        block,
                    )
                    emitted, stop_pos, hit_margin, risk_milli = verifier._meta_gpu.tolist()
                    if log_margins and self._hier_margins is not None:
                        margins.extend(self._hier_margins[:emitted].tolist())

                has_stop = stop_pos < emitted
                usable = (stop_pos + 1) if has_stop else emitted
                take = min(usable, active - total, remaining - total)
                if take > 0:
                    if self._acl is not None:
                        self._acl.append(total, take, width, device)
                    candidates[total : total + take].copy_(
                        result.next_token_ids.reshape(-1)[:take]
                    )
                total += take
                round_tokens.append(max(take, 0))
                if log_margins and self._hier_margins is not None:
                    # Diagnostics only (two host copies): the replica's second choice.
                    runners_up.extend(runner_up(
                        self._hier_top_two[:emitted].tolist(),
                        result.next_token_ids.reshape(-1)[:emitted].tolist(),
                    ))
                raw_emitted += emitted
                cycle_risk_milli += risk_milli
                hit_risk = (
                    risk_cap_milli is not None
                    and cycle_risk_milli >= risk_cap_milli
                    and total >= risk_min_tokens
                )

                if total >= budget or has_stop or hit_margin or hit_risk:
                    break
                following = result.next_draft_input
                for name, value in carried.items():
                    setattr(following, name, value)
                batch.spec_info = following
                batch.seq_lens = result.new_seq_lens
                # Exact host length without a D2H sync (raw_emitted tracks GPU advance).
                batch.seq_lens_cpu = committed_cpu + raw_emitted
                batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
                batch.input_ids = None
                # TARGET_VERIFY counts as an extend mode (forward_mode.py:45-52); left
                # in place, the next round would take the prefill branch.
                batch.forward_mode = module.ForwardMode.DECODE

            count = total
            margins = margins[:count] if len(margins) >= count else []
            runners_up = runners_up[:count]
            cand = candidates[:count]

            # --- 2) One BF16 pass over [last committed token, the replica's tokens].
            ids = verifier._ids
            ids[0, 0] = bonus.reshape(-1)[0]
            if count > 1:
                ids[0, 1:count].copy_(cand[: count - 1])
            if count < width:
                ids[0, count:].zero_()
            with verifier.watch.phase("BF16 verify"):
                logits = verifier.verify(batch, start_lens, committed_cpu, ids)[0]
            if verifier.causal_probe is not None:
                logits = verifier.causal_probe.check(
                    request, committed_cpu, count,
                    lambda: verifier.verify(batch, start_lens, committed_cpu, ids), ids, logits,
                    lambda: verifier.graph_replays,
                )
            logits = logits[:count]

            delta = verifier.config["delta"]
            if self._acl is not None and not self._acl.screen:
                if tracing or threshold is not None:
                    raise ValueError("Use independent diagnostics for sampling or teacher replay")
                accepted, best = self._acl.check(logits, cand, delta)
            else:
                top_values, best = logits.max(dim=-1)
                matches = best == cand
                if delta > 0:
                    chosen = logits.gather(1, cand.unsqueeze(1)).squeeze(1)
                    matches = relaxed_matches(top_values, best, chosen, cand, delta, stops_gpu)
                accepted = int(matches.to(torch.int32).cumprod(0).sum().item())
                if self._acl is not None:
                    self._acl.report_screen(logits, cand, accepted)

            # --- 3) Commit on GPU: positions are shared by all three KV pools, so
            # rejecting the tail is only a shorter sequence length; its slots are overwritten.
            padded, accept_lens, bonus_buf = verifier._next_commit_buffers(
                token_dtype=result.next_token_ids.dtype,
                accept_dtype=result.accept_lens.dtype,
                accept_device=result.accept_lens.device,
                bonus_dtype=bonus.dtype,
                bonus_device=bonus.device,
            )
            padded.zero_()
            if accepted == count:
                committed = count
                padded[:count].copy_(cand)
                following = result.next_draft_input if count == raw_emitted else None
            else:
                committed = accepted + 1
                if accepted > 0:
                    padded[:accepted].copy_(cand[:accepted])
                padded[accepted] = best[accepted]
                following = None

            new_lens = start_lens + committed
            if following is None:
                bonus_buf.copy_(padded[committed - 1 : committed])
                following = self._make_next_draft_input_decode(
                    bonus_tokens=bonus_buf,
                    new_seq_lens=new_lens,
                )
            accept_lens.fill_(committed)
            result.next_token_ids = padded
            result.accept_lens = accept_lens
            result.speculative_num_draft_tokens = width
            if hasattr(result, "speculative_output_stride"):
                result.speculative_output_stride = width
            result.new_seq_lens = new_lens
            result.next_draft_input = following
            result.block_accept_lens = None
            result.cap_lens = None
            # At a rejection: did BF16 pick the token the replica ranked second there?
            second = False
            if accepted < count and len(runners_up) > accepted:
                second = int(best[accepted]) == runners_up[accepted]
            verifier.record(
                rounds=rounds, drafted=count, committed=committed, margins=margins,
                accepted=accepted, second=second,
            )
            if tracing:
                gaps = top_values - logits.gather(1, cand.unsqueeze(1)).squeeze(1)
                bf16_margins = None
                if os.environ.get("TINYML_HIER_TRACE_BF16_MARGINS") == "1":
                    pair = logits[:committed].topk(2, dim=-1).values.float()
                    bf16_margins = (pair[:, 0] - pair[:, 1]).tolist()
                verifier.trace(trace_row(
                    bf16_margins=bf16_margins,
                    request=str(getattr(request, "rid", "")), start=int(committed_cpu.reshape(-1)[0]),
                    round_tokens=round_tokens, margins=margins, gaps=gaps.float().tolist(),
                    accepted=accepted, committed=committed, second=second, delta=delta,
                    emitted=padded[:committed].tolist(), draft_ids=cand.tolist(),
                    rejected_token=int(cand[accepted]) if accepted < count else None,
                    argmax_matches=(best == cand).tolist(),
                    stop_mismatches=((best != cand) & (is_stop(cand, stops_gpu) | is_stop(best, stops_gpu))).tolist(),
                ))
            return result

    HierDFlashWorker.__qualname__ = HierDFlashWorker.__name__
    return HierDFlashWorker
