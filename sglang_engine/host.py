"""Run one `sglang.Engine` per child process and talk to it over a pipe.

Why not construct the engines in the experiment process? `Engine.shutdown()` ends with
`kill_process_tree(os.getpid(), include_parent=False)` (sglang @ a3f0bff5,
srt/entrypoints/engine.py:1523-1560): it kills *every* child of the calling process. The
hierarchy needs two or three engines alive at once and relaunches the inner one when the
block size changes, so each engine gets a host process of its own and shutting one down
cannot take the BF16 verifier with it.

Why not HTTP? The pipe carries the same request dict `Engine.generate` takes and the
dict it returns: no uvicorn/FastAPI hop, no JSON for a few-thousand-token prompt. The
engine itself still crosses ZMQ to its scheduler process and back (engine.py:266-279),
so the per-request floor is that round trip plus this pipe; `profile.py` measures it as
the width-0 intercept rather than trusting an estimate.

`serve` is transport-agnostic and unit-tested with a fake engine; `EngineHost` (spawn,
sglang import, GPU) is UNTESTED off the B200.
"""

import json
import os
import signal
from typing import Any, Callable

KEEP = ("output_ids", "meta_info")  # Never ship generated text back over the pipe.


def serve(connection, engine, shutdown: Callable[[], None] | None = None) -> None:
    """Answer requests until None arrives: ('ok', response) or ('error', message)."""
    try:
        while True:
            request = connection.recv()
            if request is None:
                break
            try:
                response = engine.generate(**request)
                if isinstance(response, dict):
                    response = {key: response[key] for key in KEEP if key in response}
                connection.send(("ok", response))
            except Exception as error:  # Report, keep serving: one bad request is not fatal.
                connection.send(("error", f"{type(error).__name__}: {error}"))
    except (EOFError, OSError):
        pass  # Parent went away.
    finally:
        if shutdown is not None:
            shutdown()


def _child(connection, argv: list[str], environment: dict[str, str]) -> None:
    # Own process group, so the parent can reap the scheduler/detokenizer subprocesses
    # of exactly this engine even if it stops answering.
    os.setsid()
    os.environ.update(environment)  # Must precede the sglang import (envs are read once).
    try:
        import sglang
        from sglang.srt.server_args import prepare_server_args

        engine = sglang.Engine(server_args=prepare_server_args(argv))
        info = engine.get_server_info()
    except BaseException as error:
        connection.send(("failed", f"{type(error).__name__}: {error}"))
        raise
    # Server info is diagnostics only; never let an unpicklable value block startup.
    connection.send(("ready", json.loads(json.dumps(info, default=str))))
    serve(connection, engine, engine.shutdown)


class EngineHost:
    """Parent-side handle: a `client.Transport` plus lifecycle."""

    def __init__(self, argv: list[str], environment: dict[str, str] | None = None, timeout=1800.0):
        import multiprocessing

        context = multiprocessing.get_context("spawn")
        self.connection, child_end = context.Pipe()
        # Not a daemon: the engine starts scheduler subprocesses of its own.
        self.process = context.Process(
            target=_child, args=(child_end, list(argv), dict(environment or {})), daemon=False
        )
        self.process.start()
        child_end.close()
        if not self.connection.poll(timeout):
            self.close()
            raise TimeoutError(f"SGLang engine did not come up within {timeout:.0f}s")
        try:
            status, payload = self.connection.recv()
        except (EOFError, OSError):
            # SGLang kills its process tree when the scheduler dies during startup
            # (e.g. a CUDA graph capture error), so the child never reports "failed".
            self.close()
            raise RuntimeError(
                "SGLang engine exited during startup; its traceback is in the log above"
            ) from None
        if status != "ready":
            self.close()
            raise RuntimeError(f"SGLang engine failed to start: {payload}")
        self.server_info = payload

    def __call__(self, request: dict) -> Any:
        self.connection.send(request)
        status, payload = self.connection.recv()
        if status != "ok":
            from .client import ServerError

            raise ServerError(payload)
        return payload

    def close(self) -> None:
        process, self.process = self.process, None
        if process is None:
            return
        try:
            self.connection.send(None)
        except (OSError, ValueError):
            pass
        process.join(120)
        if process.is_alive() and process.pid:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            process.join(30)
        self.connection.close()
