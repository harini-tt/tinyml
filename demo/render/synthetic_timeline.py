#!/usr/bin/env python3
"""Build a synthetic layout preview from non-streaming Qwen3-8B records.

Use a Standard main comparison directory for --results. The records have
completion text, token counts, latency and TTFT, but no per-chunk times.
This helper interpolates them for renderer tests:

  bf16   : one token per step, evenly spaced between TTFT and latency
  dflash : first token at TTFT, then spec_verify_ct equal-ish chunks
  ours   : first token at TTFT, then hierarchy_outer_checks equal-ish chunks

Text is split across chunks by characters, proportional to tokens. Use the
timelines in demo/data/captures/ for measured streaming times.
"""
import argparse
import json
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MANIFEST = REPO / "data" / "manifests" / "standard_v1.jsonl"
ARM_DIRS = {"bf16": "bf16", "dflash": "direct_d1", "ours": "hier_d1"}
POOLED = {
    "vs_dflash": 1.68,
    "vs_bf16": 5.97,
    "note": "Standard panel, 464 prompts, Qwen3-8B, L40S, batch size 1, delta = 1",
}


def load_records(arm_dir, prompt_id):
    out = []
    with (arm_dir / "records.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            if r.get("prompt_id") == prompt_id and "completion" in r:
                out.append(r)
    out.sort(key=lambda r: r.get("repetition", 0))
    if not out:
        raise SystemExit(f"no record for {prompt_id} in {arm_dir}")
    return out


def load_prompt(prompt_id):
    with open(MANIFEST) as f:
        for line in f:
            r = json.loads(line)
            if r["prompt_id"] == prompt_id:
                return r["prompt"]
    raise SystemExit(f"{prompt_id} not in {MANIFEST}")


def split_sizes(total, n):
    """Split `total` into n near-equal positive integers."""
    n = max(1, min(n, total))
    base, extra = divmod(total, n)
    return [base + (1 if i < extra else 0) for i in range(n)]


def make_events(text, tokens, ttft, latency, n_chunks):
    """First token at TTFT, then the remaining tokens in n_chunks evenly spaced chunks."""
    sizes = [1] + split_sizes(tokens - 1, n_chunks) if tokens > 1 else [tokens]
    k = len(sizes)
    times = [ttft] + [ttft + (latency - ttft) * (i / (k - 1)) for i in range(1, k)]
    events, cum, prev_c = [], 0, 0
    for t, s in zip(times, sizes):
        cum += s
        c = round(len(text) * cum / tokens)
        events.append({"t": round(t, 5), "text": text[prev_c:c], "tokens": s})
        prev_c = c
    events[-1]["text"] += text[prev_c:]
    return events


def build(prompt_id, results):
    arms, medians, reps = {}, {}, None
    for arm, d in ARM_DIRS.items():
        directory = results / d
        if arm == "ours" and not directory.exists() and (results / "hier_k64_d1").is_dir():
            directory = results / "hier_k64_d1"
        recs = load_records(directory, prompt_id)
        r = recs[0]
        text, toks = r["completion"], int(r["completion_tokens"])
        ttft, lat = float(r["ttft_s"]), float(r["latency_s"])
        if arm == "bf16":
            n = toks - 1
        elif arm == "dflash":
            n = int(r["counters"].get("spec_verify_ct") or r.get("spec_verify_ct") or 1)
        else:
            n = int(r["counters"].get("hierarchy_outer_checks") or 1)
        events = make_events(text, toks, ttft, lat, n)
        assert "".join(e["text"] for e in events) == text
        assert sum(e["tokens"] for e in events) == toks
        arms[arm] = {"latency_s": lat, "tokens": toks, "ttft_s": ttft, "events": events}
        medians[arm] = statistics.median(float(x["latency_s"]) for x in recs)
        reps = len(recs) if reps is None else min(reps, len(recs))
    return {
        "prompt_id": prompt_id,
        "prompt": load_prompt(prompt_id),
        "model": "Qwen3-8B",
        "gpu": "NVIDIA L40S",
        "delta": 1.0,
        "buffer": 64,
        "source": "synthetic (non-streaming records; chunk times interpolated)",
        "arms": arms,
        "median_of_reps": {
            "bf16_s": medians["bf16"],
            "dflash_s": medians["dflash"],
            "ours_s": medians["ours"],
            "reps": reps,
        },
        "speedup_vs_dflash": medians["dflash"] / medians["ours"],
        "speedup_vs_bf16": medians["bf16"] / medians["ours"],
        "pooled": POOLED,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, required=True, help="Directory containing the per-method records")
    ap.add_argument("--prompt-id", default="gsm8k/0a2730fdc05ef2ed")
    ap.add_argument("--out", default=str(REPO / "demo" / "out" / "synthetic_timeline.json"))
    a = ap.parse_args()
    tl = build(a.prompt_id, a.results)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(tl, indent=1, ensure_ascii=False))
    print(
        f"wrote {a.out}: vs DFlash {tl['speedup_vs_dflash']:.2f}x, vs BF16 {tl['speedup_vs_bf16']:.2f}x, "
        + ", ".join(f"{k} {len(v['events'])} chunks / {v['latency_s']:.3f}s" for k, v in tl["arms"].items())
    )


if __name__ == "__main__":
    main()
