"""Initialize only the proposal model's prompt KV from the independently computed BF16 cache."""

from contextlib import contextmanager
import logging
import os

logger = logging.getLogger(__name__)


def copy_prompt_kv(
    torch, source_pool, destination_pool, source_slots, destination_slots, *, verify
):
    """Copy newly written rows across per-runner physical slot maps and private BF16 pools."""
    src = source_slots.reshape(-1).long()
    dst = destination_slots.reshape(-1).long()
    if src.numel() == 0 or src.numel() != dst.numel():
        raise ValueError("Prompt KV maps differ in length")
    if (source_pool.start_layer, source_pool.layer_num) != (
        destination_pool.start_layer,
        destination_pool.layer_num,
    ):
        raise ValueError("Prompt KV layer ranges differ")
    if verify and (
        torch.unique(dst).numel() != dst.numel()
        or torch.unique(src).numel() != src.numel()
    ):
        raise ValueError("Repeated physical slots in a single prefill")
    for layer in range(
        source_pool.start_layer, source_pool.start_layer + source_pool.layer_num
    ):
        for accessor in ("get_key_buffer", "get_value_buffer"):
            a = getattr(source_pool, accessor)(layer)
            b = getattr(destination_pool, accessor)(layer)
            if (
                a.data_ptr() == b.data_ptr()
                or a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
                or a.ndim != 3
                or a.shape[1:] != b.shape[1:]
                or a.dtype != torch.bfloat16
                or b.dtype != a.dtype
                or a.device != b.device
            ):
                raise ValueError(
                    "Expected independent dense, token-major BF16 KV buffers"
                )
            new = a.index_select(0, src)
            b.index_copy_(0, dst, new)
            if verify and not torch.equal(b.index_select(0, dst), new):
                raise ValueError("Replica prompt KV differs from the copied BF16 rows")


class PrefillFromVerifier:
    """Provide the existing DFlash prefill path its BF16 sample and auxiliary hidden states."""

    def __init__(self, replica, verifier):
        self.replica = replica
        self.verifier = verifier
        self.calls = 0

    def __getattr__(self, key):
        return getattr(self.replica, key)

    def forward_batch_generation(self, batch, **kwargs):
        v = self.verifier
        model = v.runner.model
        replica = self.replica.model_runner
        torch = v.module.torch
        layers = replica.model.model.layers_to_capture
        if (
            self.calls
            or not layers
            or len(batch.reqs) != 1
            or not kwargs.get("return_iteration_ids")
            or kwargs.get("capture_hidden_mode") != v.module.CaptureHiddenMode.FULL
            or type(model).__name__ not in ("Qwen3ForCausalLM", "LlamaForCausalLM")
            or type(replica.model).__name__ != type(model).__name__
            or getattr(v.runner, "prefill_cuda_graph_runner", None) is not None
        ):
            raise ValueError(
                "Shared prefill requires single-request Qwen3 eager prompt execution with full DFlash capture"
            )
        self.calls += 1
        # In this diagnostic only, materialize both models' prompt states before choosing
        # which KV rows and which auxiliary hidden states the unmodified decoder consumes.
        sources = os.environ.get("TINYML_HIER_PREFILL_COMPONENTS")
        replica_output = None
        if sources is not None:
            if sources not in ("replica-replica", "bf16-replica", "replica-bf16", "bf16-bf16"):
                raise ValueError(f"Unknown prompt KV and hidden sources: {sources}")
            with torch.inference_mode():
                replica_output = self.replica.forward_batch_generation(batch, **kwargs)
        previous = (model.capture_aux_hidden_states, model.model.layers_to_capture)
        with torch.inference_mode(), v._scope(width=False):
            try:
                # Copy the resolved (post-offset) layer indices already used by this DFlash checkpoint.
                model.capture_aux_hidden_states = True
                model.model.layers_to_capture = list(layers)
                result = v.worker.forward_batch_generation(batch, **kwargs)
            finally:
                model.capture_aux_hidden_states, model.model.layers_to_capture = (
                    previous
                )
            plan = result.iteration_ids
            src = plan.write_ids(v.runner.runner_ids)
            dst = plan.write_ids(replica.runner_ids)
            hidden = result.logits_output.hidden_states
            expected = sum(batch.extend_lens)
            if (
                src is None
                or dst is None
                or src.numel() != expected
                or dst.numel() != expected
                or hidden is None
                or hidden.ndim != 2
                or hidden.shape[0] < expected
                or hidden.shape[1] != len(layers) * replica.model.config.hidden_size
            ):
                raise ValueError(
                    "BF16 prompt hidden states or newly allocated KV rows differ from the DFlash layout"
                )
            verify = os.environ.get("TINYML_HIER_CHECK_PREFILL_KV") == "1"
            if replica_output is not None:
                rk = replica_output.iteration_ids.write_ids(replica.runner_ids)
                rhidden = replica_output.logits_output.hidden_states
                if rhidden is None or (rhidden.shape, rhidden.dtype, rhidden.device) != (hidden.shape, hidden.dtype, hidden.device):
                    raise ValueError("Captured proposal and BF16 feature shapes differ")
                if verify and (not torch.equal(dst, rk) or torch.equal(rhidden[:expected], hidden[:expected])):
                    raise ValueError("Prompt KV slot maps differ, or hidden-state intervention is inert")
                if sources.endswith("-replica"):
                    result.logits_output.hidden_states = rhidden
                if verify:
                    layer = replica.token_to_kv_pool.start_layer + replica.token_to_kv_pool.layer_num - 1
                    sk = v.runner.token_to_kv_pool.get_key_buffer(layer).index_select(0, src.long())
                    dk = replica.token_to_kv_pool.get_key_buffer(layer).index_select(0, dst.long())
                    if torch.equal(sk, dk):
                        raise ValueError("Quantized and target prompt KV intervention is inert")
            copy_kv = sources is None or sources.startswith("bf16-")
            observer = getattr(self, "_steve_observer", None)
            if observer is not None:
                observer.prompt(
                    result.logits_output.next_token_logits,
                    None if replica_output is None else replica_output.logits_output.next_token_logits,
                )
            if copy_kv:
                copy_prompt_kv(torch, v.runner.token_to_kv_pool, replica.token_to_kv_pool, src, dst, verify=verify)
            if sources is not None and not getattr(v, "_reported_prefill_components", False):
                logger.warning("tinyml dual-forward prompt sources=%s checked=%s", sources, verify)
                v._reported_prefill_components = True
            if not getattr(v, "_reported_shared_prefill", False):
                logger.warning(
                    "tinyml shared BF16 prefill active: %d KV layers, %d hidden layers, verified copies=%s",
                    v.runner.token_to_kv_pool.layer_num,
                    len(layers),
                    verify,
                )
                v._reported_shared_prefill = True
        return result


@contextmanager
def shared_prefill_target(owner, verifier):
    # Only the synchronous, single-request hierarchy enters here. Stock DFlash retains
    # its publish, draft-KV append, sampling, and request-state bookkeeping.
    old = owner._target_worker
    proxy = PrefillFromVerifier(old, verifier)
    extension = getattr(owner, "_acl", None)
    if extension is not None and extension.replay:
        proxy._steve_observer = extension
    owner._target_worker = proxy
    try:
        yield
        if proxy.calls != 1:
            raise ValueError("Stock DFlash did not dispatch one BF16 prompt pass")
    finally:
        owner._target_worker = old
