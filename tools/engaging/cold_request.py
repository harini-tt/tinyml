"""Require a request-reported zero-token cache hit after flushing a live SGLang server."""
from time import perf_counter, sleep


def cold_generate(engine, request):
    for attempt in range(5):
        engine.flush_cache()
        start = perf_counter()
        response = engine.generate(**request)
        elapsed = perf_counter() - start
        cached = response["meta_info"].get("cached_tokens")
        if type(cached) is not int or cached < 0:
            raise ValueError("SGLang did not report an integer cached-token count")
        if cached == 0:
            return response, elapsed, attempt
        sleep(.05 * (attempt + 1))
    raise ValueError("Five cold requests still reused cached prompt tokens")
