"""Studies of how the algorithm behaves, written into HANDOFF.md.

    python tools/analyze.py

Rebuilds experiments/tables/analysis.json and the part of HANDOFF.md between the
"analysis:start" and "analysis:end" markers. It reads two kinds of input, both under
.results/ (git-ignored; fetch with tools/sync.sh):

  .results/RUN/records.jsonl   one row per prompt and method, with counters
  .results/traces/NAME.jsonl   one row per BF16 verification of a one-server run made
                               with TINYML_HIER_TRACE (sglang_plugin worker.trace_row)

Every table says which runs it came from. A study whose runs are missing is left out.
"""
import collections
import json
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / ".results"
COLD_START = {"gsm8k/0daf43cfc24208b1", "chat/81", "gsm8k/75188122e96b5843"}
NAMES = {"gsm8k": "GSM8K", "humaneval": "HumanEval", "chat": "Chat", "translation": "Translation",
         "summarization": "Summarization", "qa": "Question answering", "rag": "Retrieval"}


def records(run: str) -> list[dict]:
    path = RESULTS / run / "records.jsonl"
    if not path.exists():
        path = RESULTS / "part" / run / "records.jsonl"  # A run that was cut short.
    if not path.exists():
        return []
    rows = (json.loads(line) for line in path.open())
    return [r for r in rows if r["status"] == "ok" and r["prompt_id"] not in COLD_START and r.get("completion_tokens")]


def pick(rows, mode, delta=0.0, cap=None, dataset=None):
    out = []
    for r in rows:
        e, s = r["trial"]["experiment"], r["trial"]["schedule"]
        if e["mode"] != mode or (mode != "bf16_ar" and abs(e["delta"] - delta) > 1e-9):
            continue
        if (cap is not None and s["buffer_cap"] != cap) or (dataset and r["dataset"] != dataset):
            continue
        out.append(r)
    return out


def speed(rows):
    return sum(r["completion_tokens"] for r in rows) / sum(r["latency_s"] for r in rows)


def total(rows, counter):
    return sum(r["counters"].get(counter, 0) for r in rows)


def pct(part, whole):
    return round(100 * part / whole, 1) if whole else None


# --- 1. How much of a buffer BF16 keeps (two-server runs: counters per prompt) -----------
BUFFER_RUNS = [  # label, run, buffer cap, delta, prompts
    ("L40S · Qwen3-8B", "l40s_8b", 64, 0.0, "31 calibration"),
    ("L40S · Qwen3-8B", "l40s_8b", 64, 0.5, "31 calibration"),
    ("L40S · Qwen3-8B", "evalL_main2", 64, 0.0, "245 held-out"),
    ("L40S · Qwen3-8B, natural language", "r40L_adapt", 64, 0.0, "199 unseen"),
    ("L40S · Qwen3-8B, natural language", "r40L_adapt", 64, 1.0, "199 unseen"),
    ("B200 · Qwen3-32B, weight-only replica", "eval32_a16", 96, 0.0, "255 held-out"),
    ("B200 · Qwen3-32B, 4-bit-activation replica", "eval32_hier", 64, 0.0, "255 held-out"),
    ("B200 · Qwen3-32B, 4-bit-activation replica", "eval32_relaxed", 64, 1.0, "255 held-out"),
]


def buffer_acceptance():
    out = []
    for setup, run, cap, delta, prompts in BUFFER_RUNS:
        rows = pick(records(run), "hierarchical", delta, cap)
        if not rows:
            continue
        calls, proposed = total(rows, "bf16_verification_calls"), total(rows, "bf16_verification_proposed")
        accepted, rejected = total(rows, "bf16_verification_accepted"), total(rows, "bf16_verification_rejections")
        out.append({
            "setup": setup, "check": "Exact" if not delta else f"Relaxed, delta {delta}", "prompts": prompts,
            "buffer": cap, "sent_per_check": round(proposed / calls, 1), "kept_per_check": round(accepted / calls, 1),
            "kept_pct": pct(accepted, proposed), "checks_with_rejection_pct": pct(rejected, calls),
            "tokens_per_rejection": round(accepted / rejected) if rejected else None, "run": run,
        })
    return out


# --- 2. How many of the drafter's 16 tokens each verifier keeps per round ----------------
ROUND_RUNS = [  # label, run with DFlash rows, run with hierarchy rows
    ("L4 · Qwen3-4B", "l4_4b_direct", "l4_4b_hier2"), ("A10G · Qwen3-4B", "a10_4b_direct", "a10_4b_hier"),
    ("L40S · Qwen3-8B", "l40s_8b", "l40s_8b"), ("A100 · Qwen3-8B", "a100_8b", "a100_8b"),
    ("H100 · Qwen3-8B", "h100_8b", "h100_8b"), ("H200 · Qwen3-32B", "h200_direct", "h200_hier"),
    ("B200 · Qwen3-32B", "direct_32b_cal", "hc4_a16_32b"),
]


def rounds():
    out = []
    for setup, direct_run, hier_run in ROUND_RUNS:
        direct = [r for r in pick(records(direct_run), "direct") if r["trial"]["experiment"]["head_precision"] == "bf16"
                  and r["trial"]["schedule"]["block_size"] == 16]
        hier = pick(records(hier_run), "hierarchical")
        bf16 = pick(records(direct_run), "bf16_ar")
        if not (direct and hier and bf16):
            continue
        cap = max(r["trial"]["schedule"]["buffer_cap"] for r in hier)
        hier = [r for r in hier if r["trial"]["schedule"]["buffer_cap"] == cap]
        step = 1000 / speed(bf16)
        direct_calls, inner = total(direct, "bf16_verification_calls"), total(hier, "inner_rounds")
        checks = total(hier, "bf16_verification_calls")
        out.append({
            "setup": setup, "bf16_step_ms": round(step, 1),
            "bf16_round_ms": round(1000 * sum(r["latency_s"] for r in direct) / direct_calls, 1),
            "bf16_round_tokens": round(sum(r["completion_tokens"] for r in direct) / direct_calls, 1),
            "replica_round_ms": round(1000 * sum(r["stage_seconds"]["buffer_fill"] for r in hier) / inner, 1),
            "replica_round_tokens": round(total(hier, "buffer_tokens") / inner, 1),
            "check_ms": round(1000 * sum(r["stage_seconds"]["bf16_verification"] for r in hier) / checks, 1),
            "check_tokens": round(total(hier, "bf16_verification_proposed") / checks, 1),
            "run": f"{direct_run}, {hier_run}" if direct_run != hier_run else direct_run,
        })
        row = out[-1]
        dflash = row["bf16_round_ms"] / row["bf16_round_tokens"]
        ideal = row["replica_round_ms"] / row["replica_round_tokens"] + row["check_ms"] / row["check_tokens"]
        measured = 1000 / speed(hier) * (speed(pick(records(hier_run), "bf16_ar") or bf16) / speed(bf16))
        row.update(dflash_ms_token=round(dflash, 2), ideal_ms_token=round(ideal, 2),
                   ceiling_x=round(dflash / ideal, 2), measured_x=round(dflash / measured, 2))
    return out


# --- 3. Same-job pairs, per prompt: who wins, and how that depends on answer length ------
PAIR_RUNS = [("L40S · Qwen3-8B, replica quantized on 32 sequences", "evalL_pair"),
             ("L40S · Qwen3-8B, replica quantized on 276 prompts", "evalL_pair_q276")]
LENGTHS = ((0, 64), (64, 128), (128, 256), (256, 2048))


def pairs():
    wins, lengths = [], []
    for setup, run in PAIR_RUNS:
        rows = records(run)
        d = {r["prompt_id"]: r for r in pick(rows, "direct")}
        h = {r["prompt_id"]: r for r in pick(rows, "head_to_replica")}
        ids = sorted(set(d) & set(h))
        if not ids:
            continue
        for dataset in ("gsm8k", "humaneval"):
            sub = [i for i in ids if d[i]["dataset"] == dataset]
            ratio = [h[i]["tokens_per_second"] / d[i]["tokens_per_second"] for i in sub]
            wins.append({"setup": setup, "dataset": NAMES[dataset], "prompts": len(sub),
                         "answer_tokens": round(statistics.mean(d[i]["completion_tokens"] for i in sub)),
                         "ratio": round(speed([h[i] for i in sub]) / speed([d[i] for i in sub]), 2),
                         "faster_pct": pct(sum(x > 1 for x in ratio), len(sub)),
                         "median_ratio": round(statistics.median(ratio), 2),
                         "same_output_pct": pct(sum(h[i]["token_ids"] == d[i]["token_ids"] for i in sub), len(sub)),
                         "run": run})
        for low, high in LENGTHS:
            sub = [i for i in ids if low <= d[i]["completion_tokens"] < high]
            if len(sub) >= 8:
                lengths.append({"setup": setup, "answer_tokens": f"{low} to {high - 1}" if high < 2048 else f"{low} or more",
                                "prompts": len(sub), "ratio": round(speed([h[i] for i in sub]) / speed([d[i] for i in sub]), 2),
                                "run": run})
    return wins, lengths


# --- 4. After BF16 corrects a token, is the rest of the buffer still right? ---------------
TAIL_RUNS = [("Qwen3-8B, math and code", "mix8_a16"), ("Qwen3-8B, natural language", "regimeL_replica"),
             ("Qwen3-32B, math and code", "replica_baselines_32b_cal"), ("Qwen3-32B, natural language", "regime32_replica")]


def tail_reuse():
    def same(x, y):
        return next((i for i, (a, b) in enumerate(zip(x, y)) if a != b), min(len(x), len(y)))

    out = []
    for setup, run in TAIL_RUNS:
        rows = records(run)
        bf16 = {r["prompt_id"]: r["token_ids"] for r in pick(rows, "bf16_ar")}
        replica = {r["prompt_id"]: r["token_ids"] for r in pick(rows, "replica_ar")}
        matches = []
        for key in set(bf16) & set(replica):
            b, r = bf16[key], replica[key]
            first = same(b, r)
            if first < min(len(b), len(r)) and min(len(b), len(r)) - first > 8:
                matches.append(same(b[first + 1:], r[first + 1:]))
        if matches:
            out.append({"setup": setup, "divergences": len(matches),
                        "one_token_pct": pct(sum(m >= 1 for m in matches), len(matches)),
                        "five_tokens_pct": pct(sum(m >= 5 for m in matches), len(matches)),
                        "mean_tokens": round(statistics.mean(min(m, 48) for m in matches), 1), "run": run})
    return out


# --- Traces: one row per BF16 verification ----------------------------------------------
TRACES = [  # label, trace file stem (also the run whose records give each request's dataset)
    ("L40S · Qwen3-8B, math and code, exact", "traceL2_q276"),
    ("L40S · Qwen3-8B, math and code, relaxed delta 1.0", "traceL_q276_d1"),
    ("L40S · Qwen3-8B, natural language, exact", "traceL2_nl"),
    ("B200 · Qwen3-32B, math and code, exact", "trace32b"),
]
THRESHOLDS = (0.0, 0.25, 0.5, 1.0, 2.0)
GAP_EDGES = ((0, 0.25, "under 0.25"), (0.25, 0.5, "0.25 to 0.5"), (0.5, 1.0, "0.5 to 1"), (1.0, 2.0, "1 to 2"),
             (2.0, 4.0, "2 to 4"), (4.0, 1e9, "4 or more"))


def trace(name: str) -> list[dict]:
    path = RESULTS / "traces" / f"{name}.jsonl"
    return [json.loads(line) for line in path.open()] if path.exists() else []


def requests(name: str) -> list[tuple[str | None, list[dict]]]:
    """Associate trace groups with timed records. Refuse ambiguous legacy joins."""
    groups = {}
    for row in trace(name):
        validate_trace_decision(row)
        groups.setdefault(row["request"], []).append(row)
    path = RESULTS / name / "records.jsonl"
    if not path.exists():
        if groups:
            raise ValueError(f"Timed records are required to identify requests in {name}")
        return []
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    records = [row for row in records if row["status"] == "ok"]
    if any("request_ids" in row for row in records):
        matched = []
        seen = set()
        for row in records:
            ids = row.get("request_ids")
            if not ids or seen.intersection(ids) or len(set(ids)) != len(ids):
                raise ValueError("Missing or duplicated timed request ID")
            seen.update(ids)
            for rid in ids:
                if rid not in groups:
                    if row["completion_tokens"] > 1:
                        raise ValueError(f"Missing hierarchy trace for {rid}")
                    continue  # A single prefill token has no decode cycle.
                matched.append((row["dataset"], groups[rid]))
        return matched
    by_length = {}
    for row in records:
        key = (row["prompt_tokens"], row["completion_tokens"])
        if key in by_length:
            raise ValueError(f"Ambiguous legacy timing records for lengths {key}")
        by_length[key] = row
    latest = {}
    for group in groups.values():
        key = (group[0]["start"], sum(row["committed"] for row in group) + 1)
        if key not in by_length:
            raise ValueError(f"Unmatched legacy trace lengths {key}")
        if key in latest:
            def without_ids(rows):
                return [{k: v for k, v in row.items() if k != "request"} for row in rows]
            if without_ids(group) != without_ids(latest[key]):
                raise ValueError(f"Ambiguous legacy trace for lengths {key}")
        latest[key] = group
    if any(key not in latest and key[1] > 1 for key in by_length):
        raise ValueError("Missing timed legacy trace")
    return [(by_length[key]["dataset"], group) for key, group in latest.items()]


def validate_trace_decision(row):
    """Independently reproduce the actual rule when the trace contains token-ID evidence."""
    if "argmax_matches" not in row:
        return
    count = row["drafted"]
    if not all(len(row[key]) == count for key in ("argmax_matches", "stop_mismatches", "gaps")):
        raise ValueError("Trace arrays have inconsistent lengths")
    delta = row["delta"]
    passed = [match or (delta > 0 and not stop and gap <= delta)
              for match, stop, gap in zip(row["argmax_matches"], row["stop_mismatches"], row["gaps"])]
    accepted = next((i for i, ok in enumerate(passed) if not ok), count)
    if (accepted != row["accepted"] or row["committed"] != min(count, accepted + 1)
            or sum(row["round_tokens"]) != count):
        raise ValueError("Recorded verification disagrees with token-level trace")


def kept(row, threshold):
    """Leading buffer tokens BF16 keeps when it forgives gaps up to `threshold`."""
    actual = row.get("delta", 0.0)
    if threshold == actual:
        return row["accepted"]
    if threshold == 0:
        if "argmax_matches" not in row:
            raise ValueError("Exact replay of a relaxed trace requires recorded argmax matches")
        return next((i for i, match in enumerate(row["argmax_matches"]) if not match), row["drafted"])
    # Historical gap-only traces can replay the historical EOS-permissive rule.
    stops = row.get("stop_mismatches", ())
    return next((i for i, gap in enumerate(row["gaps"])
                 if gap > threshold or (stops and stops[i])), len(row["gaps"]))


def gap_label(margin):
    return next(text for low, high, text in GAP_EDGES if low <= margin < high)


# One-server costs for the schedule model: ms per replica round, ms per BF16 check, ms per
# request for the two prompt passes, and DFlash's measured ms per token on the same
# prompts (same-job run where there is one).
COSTS = {
    "traceL2_q276": {"round_ms": 14.6, "check_ms": 26.6, "request_ms": 27.1 + 13.6, "dflash_ms_token": 1000 / 188.9,
                     "source": "one-server phase timing (timingL_q276, medians); DFlash from evalL_pair_q276"},
    "trace32b": {"round_ms": 10.2, "check_ms": 14.9, "request_ms": 14.8 + 11.6, "dflash_ms_token": 1000 / 374.9,
                 "source": "one-server phase timing (LOG 44); DFlash from eval32_direct"},
}
BLOCK = 16


def streams(group):
    """A request as segments: tokens BF16 accepted, then (if any) the rejection that ended them.

    Each token is (replica top-two gap, ends a replica round). After a rejection the
    replica had already drafted `doomed` further tokens from its own choice; the next
    segment is its continuation from BF16's token, which is also what a branch on the
    replica's second choice would have drafted when BF16 took that choice.
    """
    segments, current = [], []
    for row in group:
        ends, total = set(), 0
        for n in row["round_tokens"]:
            total += n
            ends.add(total - 1)
        margins = row["margins"] or [9.0] * row["drafted"]
        first = kept(row, 0.0)
        tokens = [(margins[i], i in ends) for i in range(min(row["drafted"], len(margins)))]
        current += tokens[:first]
        if first < row["drafted"]:
            segments.append({"tokens": current, "rejected": tokens[first], "doomed": tokens[first + 1:],
                             "second": row["second"]})
            current = []
    segments.append({"tokens": current, "rejected": None, "doomed": [], "second": False})
    return segments


def simulate(groups, *, budget, unsure=None, minimum=0, branch=None, mean_round=5.6):
    """Replay a check schedule over traced requests. Returns drafted, checks, committed.

    A buffer grows one replica round at a time and is checked once it holds `budget`
    tokens, or (with `unsure`) at the end of a round that emitted a token whose replica
    gap is below `unsure` while the buffer holds at least `minimum`. With `branch`, a
    rejection at a token whose gap is below it, where BF16 took the replica's second
    choice, costs nothing: the buffer carries on into BF16's continuation.
    """
    drafted = checks = committed = 0
    for group in groups:
        segments = streams(group)
        size, flagged = 0, False  # Tokens in the open buffer; whether it holds an unsure token.
        for index, segment in enumerate(segments):
            last = index == len(segments) - 1
            rejected = segment["rejected"]
            survives = (rejected is not None and branch is not None and rejected[0] < branch and segment["second"])
            stream = list(segment["tokens"]) + ([rejected] if rejected and survives else [])
            position = 0
            while position < len(stream):
                margin, round_end = stream[position]
                size += 1
                position += 1
                flagged = flagged or (unsure is not None and margin < unsure)
                if round_end and (size >= budget or (flagged and size >= minimum)):
                    drafted, checks, committed, size, flagged = drafted + size, checks + 1, committed + size, 0, False
            if rejected is None or survives:
                if last and size:
                    drafted, checks, committed, size = drafted + size, checks + 1, committed + size, 0
                continue
            # The rejected token and what the replica drafts after it, until the check.
            accepted_here = size
            tail = [rejected] + list(segment["doomed"])
            cursor, checked = 0, False
            while not checked:
                if cursor < len(tail):
                    margin, round_end = tail[cursor]
                else:  # Past what the trace holds: assume sure tokens in rounds of the mean size.
                    margin, round_end = 9.0, (cursor - len(tail) + 1) % round(mean_round) == 0
                size += 1
                cursor += 1
                flagged = flagged or (unsure is not None and margin < unsure)
                checked = round_end and (size >= budget or (flagged and size >= minimum))
            drafted, checks, committed = drafted + size, checks + 1, committed + accepted_here + 1
            size, flagged = 0, False
    return drafted, checks, committed


SCHEDULES = [  # label, simulate() options given the trace's own buffer target
    ("As run: check at the buffer target", {}),
    ("Buffer target 17", {"budget": 17}), ("Buffer target 33", {"budget": 33}), ("Buffer target 97", {"budget": 97}),
    ("Also check after a token with replica gap under 0.5", {"unsure": 0.5}),
    ("The same, once the buffer holds 16", {"unsure": 0.5, "minimum": 16}),
    ("The same with gap under 0.25, once the buffer holds 16", {"unsure": 0.25, "minimum": 16}),
    ("Two-way branch at gap under 0.5, branch drafted for free", {"branch": 0.5}),
    ("Two-way branch at gap under 1.0, branch drafted for free", {"branch": 1.0}),
    ("No rejections at all (the ceiling)", {"branch": 1e9, "all": True}),
]


def trace_studies():
    replay, positions, gaps, sizes, round_rows, datasets, schedules = [], [], [], [], [], [], []
    for setup, name in TRACES:
        grouped = requests(name)
        rows = [row for _, group in grouped for row in group]
        if not rows:
            continue
        whole = [row for _, group in grouped for row in group[:-1]]  # The last check of a request is short.
        actual = rows[0]["delta"]
        # The engine checks once the buffer holds its target (K + 1 - block); a few checks
        # are shorter because the replica proposed to stop and BF16 did not agree.
        target = sorted(r["drafted"] for r in whole)[len(whole) // 10] if whole else 0
        # (a) Kept tokens under each threshold, replayed on the buffers this run sent.
        for threshold in THRESHOLDS:
            if threshold < actual or not whole:
                continue  # Positions past a forgiven token were scored after it; no stricter replay.
            keep = [kept(r, threshold) for r in whole]
            sent = sum(r["drafted"] for r in whole)
            replay.append({"setup": setup, "threshold": threshold, "buffers": len(whole),
                           "buffer": round(sent / len(whole), 1),
                           "kept_mean": round(statistics.mean(keep), 1), "kept_pct": pct(sum(keep), sent),
                           "whole_pct": pct(sum(k == r["drafted"] for k, r in zip(keep, whole)), len(whole)),
                           "measured": "yes" if abs(threshold - actual) < 1e-9 else "replay", "trace": name})
        # (e) Tokens per replica round.
        emitted = [n for r in rows for n in r["round_tokens"]]
        round_rows.append({"setup": setup, "rounds": len(emitted), "mean": round(statistics.mean(emitted), 1),
                           "one_token_pct": pct(sum(n == 1 for n in emitted), len(emitted)),
                           "full_block_pct": pct(sum(n >= BLOCK for n in emitted), len(emitted)),
                           "rounds_per_check": round(statistics.mean(r["rounds"] for r in rows), 1),
                           "sent_per_check": round(statistics.mean(r["drafted"] for r in rows), 1),
                           "committed_per_check": round(statistics.mean(r["committed"] for r in rows), 1), "trace": name})
        if actual != 0:
            continue
        # (b) Where in the buffer the first rejection falls.
        firsts = [(kept(r, 0.0), r["drafted"]) for r in whole]
        misses = sum(first < length for first, length in firsts)
        for low, high in ((0, 8), (8, 16), (16, 32), (32, 48), (48, 64), (64, 128)):
            judged = sum(max(0, min(first + 1, length, high) - low) for first, length in firsts)
            hits = sum(low <= first < high and first < length for first, length in firsts)
            if judged:
                positions.append({"setup": setup, "positions": f"{low + 1} to {high}", "rejections": hits,
                                  "share_pct": pct(hits, misses), "per_token_pct": round(100 * hits / judged, 2), "trace": name})
        # (c) Rejections by how sure the replica was, and whether BF16 took its second choice.
        judged, lost = collections.Counter(), collections.defaultdict(lambda: [0, 0, 0])
        for r in rows:
            first = kept(r, 0.0)
            for position, margin in enumerate(r["margins"][: first + 1]):
                judged[gap_label(margin)] += 1
                if position == first and first < r["drafted"]:
                    entry = lost[gap_label(margin)]
                    entry[0] += 1
                    entry[1] += int(r["second"])
                    entry[2] += r["drafted"] - first - 1
        rejections = sum(v[0] for v in lost.values())
        for _, _, label in GAP_EDGES:
            if judged[label]:
                count, second, discarded = lost[label]
                gaps.append({"setup": setup, "replica_gap": label, "tokens_pct": pct(judged[label], sum(judged.values())),
                             "rejected_pct": pct(count, judged[label]), "share_of_rejections_pct": pct(count, rejections),
                             "second_choice_pct": pct(second, count) if count else None,
                             "discarded_per_rejection": round(discarded / count, 1) if count else None, "trace": name})
        # (d) How far BF16's own choice was ahead of the replica's token when it rejected.
        wrong = [r["gaps"][kept(r, 0.0)] for r in rows if kept(r, 0.0) < r["drafted"]]
        for low, high, label in GAP_EDGES:
            hits = sum(low < g <= high for g in wrong) if low else sum(g <= high for g in wrong)
            sizes.append({"setup": setup, "bf16_gap": "0.25 or less" if not low else label.replace(" to ", " to "),
                          "rejections_pct": pct(hits, len(wrong)), "trace": name})
        # (f) The same numbers per prompt set.
        for dataset in sorted({d for d, _ in grouped if d}):
            sub = [row for d, group in grouped if d == dataset for row in group]
            sent, keep = sum(r["drafted"] for r in sub), sum(r["accepted"] for r in sub)
            missed = sum(r["accepted"] < r["drafted"] for r in sub)
            datasets.append({"setup": setup, "dataset": NAMES.get(dataset, dataset), "checks": len(sub),
                             "sent_per_check": round(sent / len(sub), 1), "kept_pct": pct(keep, sent),
                             "checks_with_rejection_pct": pct(missed, len(sub)),
                             "tokens_per_rejection": round(keep / missed) if missed else None, "trace": name})
        # (g) Check schedules replayed over the same token streams, with a simple cost model.
        cost = COSTS.get(name)
        if cost:
            groups = [group for _, group in grouped]
            mean_round = statistics.mean(emitted)
            for label, options in SCHEDULES:
                options = dict(options)
                if options.pop("all", False):
                    for group in groups:
                        for row in group:
                            row["second"] = True
                result = simulate(groups, **{"budget": target, "mean_round": mean_round, **options})
                drafted, checks, committed = result
                ms = (drafted / mean_round * cost["round_ms"] + checks * cost["check_ms"]
                      + len(groups) * cost["request_ms"]) / committed
                schedules.append({"setup": setup, "schedule": label, "sent_per_check": round(drafted / checks, 1),
                                  "committed_per_check": round(committed / checks, 1),
                                  "discarded_pct": pct(drafted - committed, drafted) if drafted > committed else 0.0,
                                  "ms_token": round(ms, 2), "vs_dflash": round(cost["dflash_ms_token"] / ms, 2), "trace": name})
    return replay, positions, gaps, sizes, round_rows, datasets, schedules


def tables() -> dict:
    wins, lengths = pairs()
    replay, positions, gaps, sizes, round_rows, datasets, schedules = trace_studies()
    return {"buffer_acceptance": buffer_acceptance(), "rounds": rounds(), "pair_by_dataset": wins,
            "pair_by_length": lengths, "tail_reuse": tail_reuse(), "trace_replay": replay,
            "trace_positions": positions, "trace_gaps": gaps, "trace_bf16_gaps": sizes, "trace_rounds": round_rows,
            "trace_datasets": datasets, "trace_schedules": schedules}


START, END = "<!-- analysis:start (generated by tools/analyze.py; edit the script, not this block) -->", "<!-- analysis:end -->"


def markdown_table(rows, columns):
    """columns: (key, heading) or (key, heading, suffix). Missing values print as a dash."""
    def cell(row, key, suffix=""):
        value = row.get(key)
        return "–" if value is None else f"{value}{suffix}"

    lines = ["| " + " | ".join(c[1] for c in columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    lines += ["| " + " | ".join(cell(r, *c[:1], *c[2:]) for c in columns) + " |" for r in rows]
    return "\n".join(lines)


def sources(rows):
    names = sorted({name for r in rows for name in str(r.get("run") or r.get("trace")).split(", ")})
    return "Runs: " + ", ".join(f"`{n}`" for n in names) + "."


STUDIES = [  # table name, heading, how to read it, columns
    ("rounds", "Study 1. Time per token, and the most the hierarchy could gain",
     "Exact check, two-server engine, calibration prompts, so every row is measured the same way. "
     "DFlash pays one BF16-checked round per few tokens. The hierarchy pays a cheaper replica-checked round, "
     "plus one BF16 pass per buffer. *Ceiling* is DFlash's time per token divided by the hierarchy's if BF16 "
     "never rejected a token; *measured* includes rejections. Where the ceiling is near 1 no engine work or "
     "better replica can make the exact hierarchy win.",
     [("setup", "Setup"), ("bf16_step_ms", "BF16 step", " ms"), ("bf16_round_ms", "Round checked by BF16", " ms"),
      ("bf16_round_tokens", "tokens kept"), ("replica_round_ms", "Round checked by replica", " ms"),
      ("replica_round_tokens", "tokens kept"), ("check_ms", "BF16 buffer check", " ms"), ("check_tokens", "tokens sent"),
      ("ceiling_x", "Ceiling", "x"), ("measured_x", "Measured", "x")]),
    ("buffer_acceptance", "Study 2. How much of a buffer BF16 keeps",
     "Two-server engine. *Sent* is the replica-approved tokens in one BF16 check; *kept* is the prefix BF16 "
     "accepts. One rejection discards everything after it, so a per-token agreement near 99% still loses a large "
     "share of each buffer.",
     [("setup", "Setup"), ("check", "Check"), ("prompts", "Prompts"), ("buffer", "Buffer"),
      ("sent_per_check", "Sent per check"), ("kept_per_check", "Kept per check"), ("kept_pct", "Kept", "%"),
      ("checks_with_rejection_pct", "Checks with a rejection", "%"), ("tokens_per_rejection", "Tokens per rejection")]),
    ("trace_replay", "Study 3. The same buffers under other acceptance thresholds",
     "One-server engine, full buffers only. Each BF16 check records, for every buffer position, how far BF16's "
     "best logit is above its logit for the replica's token. The prefix kept under a threshold is everything "
     "before the first gap above it, so one run answers all thresholds for the buffers it sent. Rows marked "
     "*measured* are the threshold the run actually used; the others are replays.",
     [("setup", "Run"), ("threshold", "Threshold (delta)"), ("buffer", "Buffer"), ("buffers", "Full buffers"),
      ("kept_mean", "Tokens kept"), ("kept_pct", "Kept", "%"), ("whole_pct", "Buffers kept whole", "%"), ("measured", "Measured")]),
    ("trace_positions", "Study 4. Where in the buffer the first rejection falls",
     "Exact check, full buffers. *Share* is of all first rejections; *per token* is the chance that a token in "
     "that range is the first one rejected, among buffers that reached it. A flat per-token rate means the "
     "replica does not drift as the buffer grows: a longer buffer is riskier only because it is longer.",
     [("setup", "Run"), ("positions", "Buffer positions"), ("rejections", "First rejections"),
      ("share_pct", "Share", "%"), ("per_token_pct", "Per token", "%")]),
    ("trace_gaps", "Study 5. Which tokens BF16 rejects, and whether it takes the replica's second choice",
     "Exact check. Tokens are grouped by the replica's own top-two logit gap (how sure it was). *Second choice* "
     "is the share of rejections where BF16's token was the one the replica ranked second: those are the "
     "rejections a two-way branch at that token would survive. *Discarded* is the replica-approved tokens "
     "thrown away after each rejection.",
     [("setup", "Run"), ("replica_gap", "Replica top-two gap"), ("tokens_pct", "Share of tokens", "%"),
      ("rejected_pct", "Rejected by BF16", "%"), ("share_of_rejections_pct", "Share of rejections", "%"),
      ("second_choice_pct", "BF16 took the second choice", "%"), ("discarded_per_rejection", "Discarded per rejection")]),
    ("trace_bf16_gaps", "Study 6. How far off the replica's token was when BF16 rejected it",
     "Exact check. The gap is BF16's best logit minus its logit for the replica's token. BF16 logits move in "
     "steps of 0.25 at these magnitudes, so the first row is a one-step difference. This is what a relaxed "
     "threshold forgives.",
     [("setup", "Run"), ("bf16_gap", "BF16 gap at the rejection"), ("rejections_pct", "Share of rejections", "%")]),
    ("trace_rounds", "Study 7. What one BF16 check is made of",
     "One-server engine, all checks including the short last one of each request. A round drafts 16 tokens; "
     "the replica keeps a prefix and adds one of its own.",
     [("setup", "Run"), ("rounds_per_check", "Replica rounds per check"), ("mean", "Tokens per round"),
      ("one_token_pct", "Rounds that kept no draft", "%"), ("full_block_pct", "Rounds that kept all 16", "%"),
      ("sent_per_check", "Sent per check"), ("committed_per_check", "Committed per check")]),
    ("tail_reuse", "Study 8. After BF16 corrects a token, the rest of the old buffer is useless",
     "For each prompt where BF16 alone and the replica alone first differ, the tokens after that point are "
     "compared position by position. If they often matched, a rejected buffer's tail could be re-checked "
     "instead of redrafted. They do not: once one token differs the continuation differs.",
     [("setup", "Model and prompts"), ("divergences", "Prompts that diverge"), ("one_token_pct", "Next token still equal", "%"),
      ("five_tokens_pct", "Next 5 equal", "%"), ("mean_tokens", "Mean tokens reusable")]),
    ("pair_by_dataset", "Study 9. Per prompt: how often the hierarchy is the faster one",
     "One-server engine, exact check, DFlash and the hierarchy in the same job on the same held-out prompts. "
     "*Ratio* is total tokens over total time; *faster on* counts prompts.",
     [("setup", "Setup"), ("dataset", "Benchmark"), ("prompts", "Prompts"), ("answer_tokens", "Mean answer tokens"),
      ("ratio", "Hierarchy vs DFlash", "x"), ("faster_pct", "Faster on", "% of prompts"), ("median_ratio", "Median prompt", "x"),
      ("same_output_pct", "Same output as DFlash", "%")]),
    ("pair_by_length", "Study 10. Speed against answer length",
     "Same runs as Study 9, prompts grouped by the length of DFlash's answer.",
     [("setup", "Setup"), ("answer_tokens", "Answer tokens"), ("prompts", "Prompts"), ("ratio", "Hierarchy vs DFlash", "x")]),
    ("trace_datasets", "Study 11. Buffers by prompt set",
     "One-server engine, exact check, every BF16 check of the traced run.",
     [("setup", "Run"), ("dataset", "Prompt set"), ("checks", "Checks"), ("sent_per_check", "Sent per check"),
      ("kept_pct", "Kept", "%"), ("checks_with_rejection_pct", "Checks with a rejection", "%"),
      ("tokens_per_rejection", "Tokens per rejection")]),
    ("trace_schedules", "Study 12. Other check schedules and branching, replayed on the same token streams",
     "Exact check. A trace fixes what the replica drafts and where BF16 rejects, so any rule for *when* to "
     "check can be replayed on it (`simulate` in `tools/analyze.py`). Time is modelled as rounds times the "
     "measured time of a replica round plus checks times the measured time of a BF16 check (`COSTS`), and "
     "plus each request's two prompt passes, and compared with DFlash's measured time per token on the same "
     "prompts. Read the rows against the first one, which replays the schedule that actually ran. "
     "The branch rows assume the second branch costs nothing to draft: they are the most a two-way "
     "branch could give, not a forecast.",
     [("setup", "Run"), ("schedule", "Schedule"), ("sent_per_check", "Sent per check"),
      ("committed_per_check", "Committed per check"), ("discarded_pct", "Discarded", "%"),
      ("ms_token", "Modelled time per token", " ms"), ("vs_dflash", "Modelled vs DFlash", "x")]),
]


def render(built: dict) -> str:
    parts = []
    for name, heading, caption, columns in STUDIES:
        rows = built.get(name) or []
        if rows:
            parts.append(f"### {heading}\n\n{caption}\n\n{markdown_table(rows, columns)}\n\n{sources(rows)}")
    return "\n\n".join(parts)


if __name__ == "__main__":
    built = tables()
    out = REPO / "experiments" / "tables" / "analysis.json"
    out.write_text(json.dumps(built, indent=1) + "\n")
    handoff = REPO / "HANDOFF.md"
    text = handoff.read_text()
    if START in text and END in text:
        head, rest = text.split(START, 1)
        handoff.write_text(head + START + "\n\n" + render(built) + "\n\n" + END + rest.split(END, 1)[1])
    for name, rows in built.items():
        print(name, len(rows), "rows")
