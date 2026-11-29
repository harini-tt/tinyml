"""Score named experimental arms with their native verifier's acceptance policy."""

from tools.engaging_bench import oracle_check


def check_variants(records, oracle, prompts, methods):
    if records.keys() != methods.keys():
        raise ValueError("Every measured variant needs exactly one scoring method")
    results = {}
    for label, rows in records.items():
        method = methods[label]
        if method not in ("dflash", "dflash-relaxed", "hier-exact", "hier-relaxed"):
            raise ValueError(f"Unknown verifier policy for {label}: {method}")
        try:
            results[label] = oracle_check({method: rows}, oracle, prompts)[method]
        except ValueError as exc:
            raise ValueError(f"{label}: {exc}") from exc
    return results
