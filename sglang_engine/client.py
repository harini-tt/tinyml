"""Request construction, response parsing and transports for SGLang's native generate API.

Verified against sgl-project/sglang @ a3f0bff5 (see sglang_engine/__init__.py SOURCES):
  * request fields         srt/managers/io_struct.py:220-328 (GenerateReqInput)
  * Engine.generate        srt/entrypoints/engine.py:431-545 (same fields, in-process)
  * response shape         srt/managers/tokenizer_manager.py:2980-3160
                           {"output_ids": [...], "meta_info": {...}} (+ "text" when a
                           tokenizer is loaded)
  * logprob entries        tokenizer_manager.py:3588-3626 -> (logprob, token_id, None)
  * input logprob layout   srt/managers/scheduler_components/logprob_result_processor.py:27-90
                           position j of input_token_logprobs / input_top_logprobs is the
                           input token at logprob_start_len + j; entry 0 is None; the
                           row predicting the first generated token is dropped there and
                           reported as the output token instead
  * prefix reuse           srt/managers/schedule_batch.py:1250-1259: the radix match is
                           capped at min(len(input) - 1, logprob_start_len)
  * speculative counters   srt/speculative/spec_decoding_metrics.py:24-60
Nothing here imports sglang; the transports import it (or open a socket) lazily.
"""

import json
from dataclasses import dataclass
from typing import Any, Callable

from steve.utils import Tokens

from .cycle import TOP_K, Fill, Score, ScoreRow


class ServerError(RuntimeError):
    pass


# Per-request phases SGLang adds to meta_info under --enable-metrics
# (observability/req_time_stats.py compute_ttft_breakdown, tokenizer_manager.py):
# before_queue -> queue -> prefill_latency (scheduler forward entry to prefill done) ->
# after_prefill -> first token. e2e_latency minus first_token_latency is decode time.
SERVER_TIMINGS = (
    "first_token_latency",
    "before_queue",
    "other_queue",
    "storage_prefetch_wait",
    "prefill_latency",
    "after_prefill",
)


def _timing(meta: dict) -> dict:
    return {
        key: float(meta[key])
        for key in SERVER_TIMINGS
        if isinstance(meta.get(key), (int, float)) and not isinstance(meta.get(key), bool)
    }


def fill_request(prefix: Tokens, max_tokens: int, eos: frozenset[int]) -> dict:
    """Greedy continuation of `prefix`, token IDs in and out.

    stop_token_ids adds the experiment's EOS set to whatever the served checkpoint's
    generation config says (a quantized export may have lost it). The server includes
    the stop token in output_ids and truncates a speculative over-accept to
    max_new_tokens (srt/managers/schedule_batch.py:1326-1352,1466-1536). temperature 0
    becomes top_k = 1, i.e. greedy (srt/sampling/sampling_params.py:263-266).
    """
    if not prefix or max_tokens < 1:
        raise ValueError("A nonempty prefix and a positive token budget are required")
    return {
        "input_ids": list(prefix),
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": int(max_tokens),
            "stop_token_ids": sorted(eos),
        },
        "stream": False,
    }


def score_request(prefix: Tokens, candidates: Tokens, top_k: int = TOP_K) -> dict:
    """One causal pass over prefix + candidates plus one greedy token (the bonus row).

    logprob_start_len = len(prefix) - 1 asks for logprobs from the last committed token
    on, which makes row j (j >= 1) the distribution that predicts candidates[j - 1]. The
    same value caps radix-cache reuse, so the server recomputes exactly the last prefix
    token and the candidates: len(candidates) + 1 positions in one forward.
    """
    if not prefix or top_k < 1:
        raise ValueError("A nonempty prefix and top_k >= 1 are required")
    return {
        "input_ids": list(prefix + candidates),
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": 1,
        },
        "return_logprob": True,
        "logprob_start_len": len(prefix) - 1,
        "top_logprobs_num": int(top_k),
        # No return_text_in_logprobs: Engine.generate has no such parameter (engine.py
        # generate signature) and with --skip-tokenizer-init there is no text to return.
        "stream": False,
    }


def _meta(response: Any) -> dict:
    if isinstance(response, list):
        if len(response) != 1:
            raise ServerError("Expected a single response for a batch-of-one request")
        response = response[0]
    if not isinstance(response, dict) or "meta_info" not in response:
        raise ServerError(f"Malformed SGLang response: {str(response)[:200]}")
    reason = response["meta_info"].get("finish_reason")
    if isinstance(reason, dict) and reason.get("type") == "abort":
        raise ServerError(f"SGLang aborted the request: {reason.get('message')}")
    return response


def _matched_stop(meta: dict) -> int | None:
    reason = meta.get("finish_reason")
    matched = reason.get("matched") if isinstance(reason, dict) else None
    return matched if isinstance(matched, int) and not isinstance(matched, bool) else None


def parse_fill(response: Any, eos: frozenset[int]) -> Fill:
    response = _meta(response)
    meta = response["meta_info"]
    tokens = tuple(int(t) for t in response.get("output_ids") or ())
    # If the server reports a stop on one of our EOS ids but did not echo the token,
    # restore it: the buffer must end with the EOS the replica proposed.
    matched = _matched_stop(meta)
    if matched in eos and (not tokens or tokens[-1] != matched):
        tokens += (matched,)
    return Fill(
        tokens=tokens,
        rounds=int(meta.get("spec_verify_ct") or 0),
        proposed=int(meta.get("spec_num_proposed_drafts") or 0),
        accepted=int(meta.get("spec_num_correct_drafts") or 0),
        request_id=meta.get("id"),
        first_token_s=_timing(meta).get("first_token_latency"),
        cached_tokens=meta.get("cached_tokens"),
        server_seconds=meta.get("e2e_latency"),
        timing=_timing(meta),
    )


def _pairs(entries, where: str) -> tuple[tuple[int, float], ...]:
    if not entries:
        raise ServerError(f"Missing top logprobs at {where}")
    return tuple((int(entry[1]), float(entry[0])) for entry in entries)


def parse_score(response: Any, prefix: Tokens, candidates: Tokens) -> Score:
    response = _meta(response)
    meta = response["meta_info"]
    output = meta.get("output_token_logprobs") or []
    output_top = meta.get("output_top_logprobs") or []
    if len(output) != 1:
        raise ServerError("Expected exactly one generated (bonus) token")
    bonus_token, bonus_value = int(output[0][1]), float(output[0][0])
    # The sampled token is the server's own argmax; keep it first so a top list that
    # omits it (it cannot, but the reply is external data) never changes the bonus.
    bonus_top = dict(_pairs(output_top[0], "the bonus row")) if output_top else {}
    bonus_top[bonus_token] = bonus_value
    rows = []
    if candidates:
        tokens = meta.get("input_token_logprobs") or []
        tops = meta.get("input_top_logprobs") or []
        expected = len(candidates) + 1
        if len(tokens) != expected or len(tops) != expected:
            raise ServerError(
                f"Expected {expected} input logprob rows from logprob_start_len="
                f"{len(prefix) - 1}, got {len(tokens)} and {len(tops)}"
            )
        for j, candidate in enumerate(candidates, start=1):
            value, token = tokens[j][0], int(tokens[j][1])
            if token != candidate or value is None:
                raise ServerError(f"Input logprob row {j} is not for candidate {candidate}")
            rows.append(ScoreRow(_pairs(tops[j], f"input row {j}"), float(value)))
    rows.append(ScoreRow(tuple(bonus_top.items())))
    return Score(tuple(rows), meta.get("cached_tokens"), meta.get("e2e_latency"), _timing(meta))


Transport = Callable[[dict], Any]


@dataclass
class SGLangClient:
    """`cycle.Engine` over any transport that maps a request dict to a response."""

    send: Transport
    name: str = "sglang"

    def fill(self, prefix: Tokens, max_tokens: int, eos: frozenset[int]) -> Fill:
        return parse_fill(self.send(fill_request(prefix, max_tokens, eos)), eos)

    def score(self, prefix: Tokens, candidates: Tokens, top_k: int = TOP_K) -> Score:
        response = self.send(score_request(prefix, candidates, top_k))
        return parse_score(response, prefix, candidates)


def engine_transport(engine) -> Transport:
    """In-process `sglang.Engine`: no HTTP server, no JSON."""

    def send(request: dict):
        return engine.generate(**request)

    return send


class HttpTransport:
    """POST /generate on a running `sglang.launch_server`, one keep-alive connection.

    stdlib only. Costs a JSON round trip and the FastAPI/uvicorn hop per request on top
    of the in-process path; use it when the servers are managed outside this process.
    """

    def __init__(self, base_url: str, timeout: float = 600.0):
        from urllib.parse import urlsplit

        parts = urlsplit(base_url)
        if parts.scheme != "http" or not parts.hostname:
            raise ValueError("Expected a base URL like http://127.0.0.1:30000")
        self.host, self.port, self.timeout = parts.hostname, parts.port or 80, timeout
        self.connection = None

    def _connect(self):
        import http.client
        import socket

        self.connection = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
        self.connection.connect()
        self.connection.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def __call__(self, request: dict):
        import http.client

        body = json.dumps(request)
        for attempt in (0, 1):
            if self.connection is None:
                self._connect()
            try:
                self.connection.request(
                    "POST", "/generate", body, {"Content-Type": "application/json"}
                )
                reply = self.connection.getresponse()
                payload = reply.read()
            except (http.client.HTTPException, OSError):
                self.close()  # A dropped keep-alive connection: reconnect once.
                if attempt:
                    raise
                continue
            if reply.status != 200:
                raise ServerError(f"HTTP {reply.status}: {payload[:300]!r}")
            return json.loads(payload)

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None
