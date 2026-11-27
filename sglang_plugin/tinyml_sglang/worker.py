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


def settings(environ=os.environ) -> dict:
    target = environ.get(TARGET_ENV, "").strip()
    if not target:
        raise ValueError(f"{TARGET_ENV} must name the BF16 verifier checkpoint")
    buffer = int(environ.get(BUFFER_ENV, "32"))
    if buffer < 1:
        raise ValueError(f"{BUFFER_ENV} must be a positive number of tokens")
    return {
        "target": target,
        "revision": environ.get(REVISION_ENV, "").strip() or None,
        "buffer": buffer,
        # One verify pass scores the last committed token plus K candidates.
        "width": buffer + 1,
        "attention": environ.get(ATTENTION_ENV, "").strip() or None,
        "delta": _delta(environ.get(DELTA_ENV, "0")),
        "margin": _margin(environ.get(MARGIN_ENV, "")),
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


# Buckets for the replica's top-two logit gap. BF16 logits step by 0.25 at these
# magnitudes, so the first two buckets are exact ties and one step apart.
MARGIN_EDGES = (0.25, 0.5, 1.0, 2.0, 4.0)
MARGIN_LABELS = ("0", "0.25", "0.5-1", "1-2", "2-4", "4+")


def margin_bucket(margin: float) -> int:
    return sum(margin >= edge for edge in MARGIN_EDGES)


def unsure(margins: list[float], threshold) -> bool:
    """Whether a round emitted a token the replica barely preferred over its runner-up.

    Quantization changes the replica's choice only where BF16's own top two are close,
    so these are the positions where BF16 is likely to disagree. Verifying right after
    one keeps a rejection from costing the rest of a long buffer.
    """
    return bool(threshold) and any(margin < threshold for margin in margins)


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
    is within delta of it (always False at delta = 0). Same rule as decoding.verify.
    """
    count = 0
    for candidate, top, close in zip(candidates, best, within):
        if candidate != top and not close:
            break
        count += 1
    return count


def relaxed_predict(torch, candidates, next_token_logits, bs: int, block: int, delta: float):
    """Verifier argmax per block position, with near-misses forgiven.

    `candidates` is [bs, block]: the committed token, then the drafted ones. Row j of the
    logits scores the token at position j + 1, so candidate j + 1 replaces the argmax of
    row j when its logit is within delta of that row's best. The first row that is not
    forgiven keeps the true argmax, which is the correction the stock accept then emits;
    the last row (the bonus token after a fully accepted block) is never altered.
    """
    logits = next_token_logits.view(bs, block, -1)
    predict = logits.argmax(dim=-1)
    following = candidates[:, 1:].to(torch.long)
    rows = logits[:, :-1]
    best = rows.max(dim=-1).values
    chosen = rows.gather(-1, following.unsqueeze(-1)).squeeze(-1)
    predict[:, :-1] = torch.where((best - chosen) <= delta, following, predict[:, :-1])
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


PREFILL_GRAPH_ENV = "TINYML_HIER_PREFILL_GRAPH"  # "0": leave the verifier's prompt pass eager.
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

    The verify graph holds `width` positions and one more replica round can add up to
    `block` tokens, so rounds continue only while another full block still fits; the
    request's remaining token budget caps it further.
    """
    return max(1, min(width - block, remaining))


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
        verifier.log("built %s (attention=%s)", config["target"], bundle.resolved_attention_backend)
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
        """Put the verifier's prompt pass on a captured graph, like the replica's.

        SGLang captures no prefill graph for a draft-type runner unless asked
        (model_runner_components/cuda_graph_setup.py capture_prefill_graph), so BF16
        would read every prompt eagerly. EAGLE asks for its drafter the same way
        (speculative/eagle_worker_v2.py init_cuda_graphs). TINYML_HIER_PREFILL_GRAPH=0
        keeps the eager pass.
        """
        if os.environ.get(PREFILL_GRAPH_ENV, "1").strip() == "0":
            self.log("prefill graph: off by %s", PREFILL_GRAPH_ENV)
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

    def record(self, *, rounds: int, drafted: int, committed: int, margins=(), accepted: int = 0) -> None:
        """Running totals, logged every 500 verifications (warning level is visible)."""
        totals = self.__dict__.setdefault("_totals", {"cycles": 0, "rounds": 0, "drafted": 0, "committed": 0})
        if margins:
            histogram = self.__dict__.setdefault("_margins", [[0, 0] for _ in MARGIN_LABELS])
            tally_margins(histogram, list(margins), accepted, rejected=accepted < drafted)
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
        if self.watch.enabled and (totals["cycles"] in (50, 200) or totals["cycles"] % 250 == 0):
            self.log("timing per call: %s", self.watch.summary())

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
            self._spec_info = self.module.make_draft_block_spec_info(
                draft_token_num=width, device=device
            )
            model = self.runner.model
            embed = getattr(model, "get_input_embeddings", None)
            self._embed = embed() if callable(embed) else model.model.embed_tokens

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
        positions = (prefix_lens.to(torch.int64).unsqueeze(1) + self._offsets).reshape(-1)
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
                torch.full((), bs * width, dtype=torch.int32, device=device)
                if m.enable_num_token_non_padded()
                else None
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

    class HierDFlashWorker(base):
        tinyml_hier_mode = mode

        def __init__(self, *args, **kwargs):
            self._hier_verifier = None
            super().__init__(*args, **kwargs)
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
            if relax_delta > 0:
                return False  # The gap test needs the logits, not just their argmax.
            return super()._can_skip_verify_logits(batch, sampling_info)

        def _accept_block(self, **kwargs):
            logits = kwargs.get("next_token_logits")
            if relax_delta > 0 and logits is not None:
                kwargs["target_predict"] = relaxed_predict(
                    module.torch, kwargs["candidates"], logits, kwargs["bs"],
                    int(self.block_size), relax_delta,
                )
            verifier = getattr(self, "_hier_verifier", None)
            if mode == "hier" and verifier is not None and logits is not None and (
                verifier.config["margin"] is not None
            ):
                # Row i scores the i-th token this round emits (accepted drafts, then
                # the replica's own next token), so its top-two gap is that token's.
                top = logits.view(kwargs["bs"], int(self.block_size), -1).float().topk(2, dim=-1).values
                self._hier_margins = (top[..., 0] - top[..., 1])[0]
            return super()._accept_block(**kwargs)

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
            if verifier is None or mode != "hier" or batch.forward_mode.is_idle():
                return super().forward_batch_generation(batch, *args, **kwargs)
            if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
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
            stops = set(params.stop_token_ids or ()) | set(getattr(request, "eos_token_ids", None) or ())
            remaining = max(1, int(params.max_new_tokens) - len(request.output_ids))
            budget = inner_budget(width, block, remaining)

            first_input = batch.spec_info
            start_lens = batch.seq_lens.clone()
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

            # --- 1) Fill: stock replica + drafter rounds, driven as the synchronous
            # scheduler path does between steps (managers/scheduler.py:5641-5663).
            tokens, margins, rounds, result = [], [], 0, None
            threshold = verifier.config["margin"]
            while True:
                self._hier_margins = None
                with verifier.watch.phase("replica round"):
                    result = super().forward_batch_generation(batch, *args, **kwargs)
                rounds += 1
                emitted = int(result.accept_lens.reshape(-1)[0])
                tokens.extend(result.next_token_ids.reshape(-1)[:emitted].tolist())
                fresh = []
                if self._hier_margins is not None:
                    fresh = self._hier_margins[:emitted].tolist()
                    margins.extend(fresh)
                if len(tokens) >= budget or stops.intersection(tokens[-emitted:]):
                    break
                if unsure(fresh, threshold):
                    break  # BF16 looks now, while a rejection costs at most this round.
                following = result.next_draft_input
                for name, value in carried.items():
                    setattr(following, name, value)
                batch.spec_info = following
                batch.seq_lens = result.new_seq_lens
                batch.seq_lens_cpu = result.new_seq_lens.to("cpu")
                batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
                batch.input_ids = None
                # TARGET_VERIFY counts as an extend mode (forward_mode.py:45-52); left
                # in place, the next round would take the prefill branch.
                batch.forward_mode = module.ForwardMode.DECODE
            for stop_at, token in enumerate(tokens):
                if token in stops:
                    tokens = tokens[: stop_at + 1]
                    break
            tokens = tokens[:width]
            count = len(tokens)
            margins = margins[:count] if len(margins) >= count else []

            # --- 2) One BF16 pass over [last committed token, the replica's tokens].
            ids = torch.zeros((1, width), dtype=torch.long, device=start_lens.device)
            ids[0, 0] = bonus.reshape(-1)[0]
            if count > 1:
                ids[0, 1:count] = torch.tensor(tokens[: count - 1], device=ids.device)
            with verifier.watch.phase("BF16 verify"):
                logits = verifier.verify(batch, start_lens, committed_cpu, ids)[0, :count]
            top_values, best = logits.max(dim=-1)
            delta = verifier.config["delta"]
            if delta > 0:
                candidates = torch.tensor(tokens, device=logits.device)
                chosen = logits.gather(1, candidates.unsqueeze(1)).squeeze(1)
                within = ((top_values - chosen) <= delta).tolist()
            else:
                within = [False] * count
            best = best.tolist()
            accepted = accepted_prefix(tokens, best, within)

            # --- 3) Commit: positions are shared by all three KV pools, so rejecting
            # the tail is only a shorter sequence length; its slots are overwritten.
            if accepted == count:
                out, following = tokens, result.next_draft_input
            else:
                out = tokens[:accepted] + [best[accepted]]
                following = None
            new_lens = start_lens + len(out)
            if following is None or accepted == count and int(result.new_seq_lens.reshape(-1)[0]) != int(new_lens.reshape(-1)[0]):
                following = self._make_next_draft_input_decode(
                    bonus_tokens=torch.tensor([out[-1]], dtype=bonus.dtype, device=bonus.device),
                    new_seq_lens=new_lens,
                )
            padded = torch.zeros((width,), dtype=result.next_token_ids.dtype, device=start_lens.device)
            padded[: len(out)] = torch.tensor(out, device=padded.device)
            result.next_token_ids = padded
            result.accept_lens = torch.tensor(
                [len(out)], dtype=result.accept_lens.dtype, device=result.accept_lens.device
            )
            result.speculative_num_draft_tokens = width
            if hasattr(result, "speculative_output_stride"):
                result.speculative_output_stride = width
            result.new_seq_lens = new_lens
            result.next_draft_input = following
            result.block_accept_lens = None
            result.cap_lens = None
            verifier.record(rounds=rounds, drafted=count, committed=len(out), margins=margins, accepted=accepted)
            return result

    HierDFlashWorker.__qualname__ = HierDFlashWorker.__name__
    return HierDFlashWorker
