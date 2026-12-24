"""A draft-only W8A16 vocabulary projection for the pinned, single-GPU DFlash worker."""

import logging

logger = logging.getLogger(__name__)


class CaptureSampler:
    """Preserve the stock captured sampler's output buffer and seeded block position."""

    def __init__(self, original, project, rows=None):
        self.out = original.out
        self.block_size = original.block_size
        self.project = project
        self.rows = rows

    def __call__(self, hidden_states, input_ids=None):
        width = hidden_states.shape[-1]
        states = hidden_states.reshape(-1, self.block_size, width)[:, 1:].reshape(-1, width)
        z = self.project(states)
        tokens = self.rows.draw(z) if self.rows is not None else z.argmax(dim=-1)
        self.out[:len(states)].copy_(tokens)


def build_draft_projection_worker(base):
    class DraftProjectionWorker(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            import torch
            from tools.engaging.head_kernel import error, projection, reference

            if not self._hosts_draft or self.selector is not None or self.lilicorr is not None or self._is_domino:
                raise ValueError("Draft W8 supports the standard Qwen DFlash worker on one GPU")
            head = self._target_worker.model_runner.model.lm_head
            w = head.weight
            shard = getattr(head, "shard_indices", None)
            if w.dtype != torch.bfloat16 or tuple(w.shape) not in ((151936, 2560), (151936, 4096), (151936, 5120), (128256, 4096)):
                raise ValueError("Expected one complete BF16 Qwen3 or Llama-3.1-8B vocabulary projection")
            if shard is not None and (shard.org_vocab_start_index or shard.num_added_elements or shard.num_org_elements != w.shape[0]):
                raise ValueError("Unexpected vocabulary sharding or padding")
            with torch.inference_mode():
                selected = torch.arange(0, len(w), 593, device=w.device)
                before = w[selected].clone()
                self._tinyml_project, scales = projection(w.detach())
                self._tinyml_head = w
                # Deterministic control on the actual loaded target, without changing request RNG.
                x = torch.cos(torch.arange(w.shape[1], device=w.device, dtype=torch.float32) / 128).to(w.dtype)[None, :]
                expected = x @ reference(before, scales[selected]).T
                rms = error(self._tinyml_project(x)[:, selected], expected)
                if not rms < .012 or not torch.equal(w[selected], before):
                    raise ValueError(f"Invalid draft projection or changed BF16 target: RMS {rms}")
            self._tinyml_eager_seen = False
            self._sample_rows = None
            if getattr(getattr(self, "_acl", None), "full", False) or getattr(getattr(self, "_acl", None), "marginal", False):
                from .distribution_draft import DraftRows
                self._sample_rows = self._acl.draft_rows = DraftRows(w, int(self.block_size))
            logger.warning("tinyml draft W8 ready; BF16 target unchanged; sampled_rms=%.6g", rms)

        def _maybe_build_draft_sampler(self):
            original = super()._maybe_build_draft_sampler()
            if original is None:
                return None
            if type(original).__name__ != "_DflashDraftSampler" or original.tp_size != 1:
                raise ValueError("Unexpected captured DFlash sampler")
            logger.warning("tinyml draft W8 graph sampler installed")
            return CaptureSampler(original, self._tinyml_project, self._sample_rows)

        def _greedy_sample_from_vocab_parallel_head(self, *, hidden_states, lm_head, chunk_size=256):
            if lm_head.weight is not self._tinyml_head:
                raise ValueError("DFlash supplied a different projection")
            if not self._tinyml_eager_seen:
                logger.warning("tinyml draft W8 eager sampler used")
                self._tinyml_eager_seen = True
            import torch
            if not len(hidden_states):
                return hidden_states.new_empty((0,), dtype=torch.long)
            if self._sample_rows is not None:
                return self._sample_rows.draw(self._tinyml_project(hidden_states))
            return torch.cat([self._tinyml_project(s).argmax(dim=-1) for s in hidden_states.split(chunk_size)])

    return DraftProjectionWorker
