"""Entry point for the `sglang.srt.plugins` group.

`sglang.srt.plugins.load_plugins()` calls `register()` early in every SGLang process
(main, scheduler subprocess, detokenizer; scheduler.py:7213). The hook wraps
`SpeculativeAlgorithm.create_worker` (speculative/spec_info.py:309-328), which only the
scheduler calls, so the DFlash worker module and its kernels are never imported by the
other processes on this plugin's account.
"""

import logging
import os

logger = logging.getLogger(__name__)

MODE_ENV = "TINYML_HIER_MODE"
# passthrough: a subclass with no behaviour change (proves the seam and its cost).
# build: also loads the BF16 verifier as a third runner with its own KV pool and verify
#        graph, but never uses it (proves three models and a wide verify graph coexist).
# hier: every scheduler step fills a buffer with replica-verified tokens and returns
#       only what the BF16 verifier accepts (the hierarchical decoder in one process).
# relaxed: stock DFlash whose accept test forgives a drafted token within
#       TINYML_HIER_DELTA of the verifier's best logit (the fair relaxed baseline).
MODES = ("passthrough", "build", "hier", "relaxed", "draft-w8")
CREATE_WORKER = "sglang.srt.speculative.spec_info.SpeculativeAlgorithm.create_worker"


def selected_mode(environ=os.environ) -> str | None:
    value = environ.get(MODE_ENV, "").strip().lower()
    if value in ("", "0", "off", "none"):
        return None
    if value not in MODES:
        raise ValueError(f"{MODE_ENV}={value!r}; expected one of {MODES} or unset")
    return value


def eagle_replica_embedding(original, worker):
    """The pinned EAGLE-3 owns its 32k head. Only share Qwen's input embedding."""
    if not worker.speculative_algorithm.is_eagle3():
        return original(worker)
    target = worker.target_worker.model_runner.model
    if hasattr(target.lm_head, "weight"):
        return original(worker)
    draft = worker.draft_runner.model
    if draft.load_lm_head_from_target or draft.config.draft_vocab_size != 32000:
        raise ValueError("This EAGLE-3 checkpoint requires a different head")
    embed = target.model.embed_tokens.weight
    assert tuple(embed.shape) == (151936, 4096)
    assert tuple(draft.lm_head.weight.shape) == (32000, 4096)
    logger.warning("STEVE EAGLE3 uses a private 32k head with the replica embedding")
    return embed, None


def register() -> None:
    if os.getenv("STEVE_EAGLE_EMBED") == "1":
        from sglang.srt.plugins.hook_registry import HookRegistry, HookType
        HookRegistry.register(
            "sglang.srt.speculative.eagle_worker_v2.EagleDraftWorker._resolve_shared_embed_and_head",
            eagle_replica_embedding, HookType.AROUND,
        )
    if os.environ.get("TINYML_NVFP4_VOCAB") == "1":
        from sglang.srt.plugins.hook_registry import HookRegistry, HookType
        from .fp4_vocab import SCHEME, prepare_vocab

        HookRegistry.register(SCHEME, prepare_vocab, HookType.AROUND)
    mode = selected_mode()
    if mode is None:
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if os.getenv("STEVE_DS7")=="1":
        from .q14_alignment import shifted
        HookRegistry.register("sglang.srt.models.dflash.DFlashDraftModel.forward",shifted,HookType.AROUND)
    HookRegistry.register(CREATE_WORKER, create_worker, HookType.AROUND)
    logger.warning("tinyml_sglang: registered %s hook (mode=%s)", CREATE_WORKER, mode)


def serves_the_target(server_args, environ=os.environ) -> bool:
    """Whether this server's own model is the BF16 target the verifier would load.

    A study's environment reaches every server it launches. A server that already runs
    DFlash directly on the BF16 target is the baseline, not a replica to be verified,
    so the modes that add a verifier leave it alone. That lets one job measure plain
    BF16, stock DFlash and the hierarchy on the same machine. When the hierarchy is
    relaxed (TINYML_HIER_DELTA > 0) the baseline gets the same relaxed accept test.
    """
    target = environ.get("TINYML_HIER_TARGET", "").strip().rstrip("/")
    served = str(getattr(server_args, "model_path", "") or "").strip().rstrip("/")
    return bool(target) and served == target


def create_worker(original, algorithm, server_args):
    """AROUND hook: fn(original_fn, self, server_args) -> worker class."""
    worker_class = original(algorithm, server_args)
    mode = selected_mode()
    if mode == "hier" and os.getenv("STEVE_EAGLE") == "1" and algorithm.is_eagle3():
        from .eagle_hier import build_eagle
        return build_eagle(worker_class)
    if mode is None or not algorithm.is_dflash():
        return worker_class
    if os.getenv("STEVE_DLOOP") is not None:
        from .dloop import build_dloop_worker
        return build_dloop_worker(worker_class)
    from .worker import DELTA_ENV, _delta, build_worker_class

    if mode == "draft-w8":
        from .draft_projection import build_draft_projection_worker

        delta = _delta(os.environ.get(DELTA_ENV, "0"))
        extension = os.getenv("STEVE_T1") == "1" or bool(os.getenv("STEVE_TEACHER"))
        return build_draft_projection_worker(
            build_worker_class(worker_class, "relaxed") if delta or extension else worker_class
        )
    if mode in ("build", "hier") and serves_the_target(server_args):
        delta = _delta(os.environ.get(DELTA_ENV, "0")) if mode == "hier" else 0.0
        if delta > 0:
            # A relaxed hierarchy is compared with DFlash under the same rule, in one job.
            logger.warning("tinyml_sglang: this server runs the BF16 target itself; relaxed DFlash (delta %s)", delta)
            return build_worker_class(worker_class, "relaxed")
        logger.warning("tinyml_sglang: this server runs the BF16 target itself; left as stock DFlash")
        return worker_class
    return build_worker_class(worker_class, mode)
