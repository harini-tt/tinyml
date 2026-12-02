"""Instrument native DFlash phase boundaries for a batch-one diagnostic replay."""

import json
from functools import wraps
from time import perf_counter


PROFILE_ENV = "TINYML_GEMMA_PROFILE_PATH"


def profile_worker(base, path):
    class ProfiledWorker(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._phase_seconds = None
            self._time_method(self.draft_model_runner, "forward", "draft_forward")
            verifier = getattr(self, "_hier_verifier", None)
            phase = "bf16_verify" if verifier is None else "middle_verify"
            self._time_method(self._target_worker, "forward_batch_generation", phase)
            if verifier is not None:
                self._time_method(verifier, "verify", "bf16_verify")

        def _time_method(self, owner, name, phase):
            call = getattr(owner, name)

            @wraps(call)
            def timed(*args, **kwargs):
                if self._phase_seconds is None:
                    return call(*args, **kwargs)
                self._profile_sync()
                start = perf_counter()
                result = call(*args, **kwargs)
                self._profile_sync()
                values = self._phase_seconds.setdefault(phase, [0.0, 0])
                values[0] += perf_counter() - start
                values[1] += 1
                return result

            setattr(owner, name, timed)

        @staticmethod
        def _profile_sync():
            import torch

            torch.cuda.synchronize()

        def forward_batch_generation(self, batch, *args, **kwargs):
            if batch.forward_mode.is_idle():
                return super().forward_batch_generation(batch, *args, **kwargs)
            (request,) = batch.reqs
            request_id = str(request.rid)
            prefill = batch.forward_mode.is_extend() or batch.is_extend_in_batch
            self._phase_seconds = None if prefill else {}
            try:
                self._profile_sync()
                start = perf_counter()
                result = super().forward_batch_generation(batch, *args, **kwargs)
                self._profile_sync()
                elapsed = perf_counter() - start
                with open(path, "a") as stream:
                    stream.write(json.dumps({
                        "request_id": request_id,
                        "stage": "prefill" if prefill else "decode",
                        "elapsed_s": elapsed,
                        "phases": self._phase_seconds or {},
                    }) + "\n")
                return result
            finally:
                self._phase_seconds = None

    # The worker activation check reads the implementation name from its log.
    ProfiledWorker.__name__ = base.__name__
    return ProfiledWorker
