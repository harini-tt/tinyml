"""Paired L40S timing and quality estimates from the original paper panels."""

import json, sys, csv
from pathlib import Path
import numpy as np

if __package__:
    from .survival import rows, write, PANEL
else:
    from survival import rows, write, PANEL

ROOT = Path(__file__).resolve().parents[2]
FOUR = ROOT / "experiments/four-model-l40s"
SEED = 20261221


def stratified(task, nboot=10000):
    rng = np.random.default_rng(SEED)
    task = np.asarray(task)
    return np.hstack(
        [rng.choice(np.flatnonzero(task == t), (nboot, sum(task == t))) for t in sorted(set(task))]
    )


def estimate(a, b, index, ratio=True):
    def metric(x, y):
        if ratio:
            return x.sum(-1) / y.sum(-1)
        return x.mean(-1) - y.mean(-1)

    v = metric(a, b)
    sim = metric(a[index], b[index])
    return float(v), *np.quantile(sim, [0.025, 0.975]).tolist()


def main(raw, out):
    root = raw / "exp2_std_table1"
    load = lambda p: json.loads(p.read_text())
    div = load(root / "divergence.json")
    ids = rows(root / "bf16/records.jsonl")
    assert len(ids) == 464 and len({d["prompt_id"] for d in ids}) == 464
    assert len({r["dataset"] for r in ids}) == 4
    bidx = stratified([r["dataset"] for r in ids])
    arms = {}
    stats = []
    contrasts = []
    for arm in (
        "bf16",
        "hier_d0",
        "hier_d05",
        "hier_d1",
        "direct_d0",
        "direct_d05",
        "direct_d1",
        "replica_dflash",
    ):
        rec = rows(root / arm / "records.jsonl")
        assert all(
            x["prompt_id"] == y["prompt_id"]
            and x["manifest_sha256"] == PANEL
            and x["status"] == "ok"
            and not x["backend"]["synthetic"]
            and x["completion_tokens"] == len(x["token_ids"])
            for x, y in zip(rec, ids, strict=True)
        )
        diff = {r["prompt_id"]: r for r in div["prompts"] if r["experiment_id"] == arm}
        if arm != "bf16":
            assert len(diff) == 464
        times = np.array([x["latency_s"] for x in rec])
        tokens = np.array([x["completion_tokens"] for x in rec])
        # Match the original BF16 log-probability subtraction tolerance.
        large = np.array(
            [float((diff.get(x["prompt_id"], {}).get("gap") or 0.0) > 0.25 + 1e-4) for x in rec]
        )
        identical = np.array(
            [int(x["token_ids"] == y["token_ids"]) for x, y in zip(rec, ids, strict=True)]
        )
        if arm != "bf16":
            assert sum(identical) == div["summary"][arm]["identical"]
            assert sum(large) == div["summary"][arm]["clear"]
        arms[arm] = (times, large, identical, tokens)
        stats.append(
            dict(
                arm=arm,
                n=len(ids),
                completion_seconds=times.sum(),
                tokens=tokens.sum(),
                identical=sum(identical),
                large=int(sum(large)),
                tokens_per_s=tokens.sum() / times.sum(),
                speedup_vs_bf16=sum(arms["bf16"][0]) / times.sum(),
            )
        )
    for ref, method in [
        ("direct_d05", "hier_d1"),
        ("direct_d1", "hier_d1"),
        ("replica_dflash", "hier_d1"),
        ("direct_d0", "hier_d0"),
        ("bf16", "hier_d1"),
        ("direct_d05", "hier_d05"),
    ]:
        t0, l0, e0, n0 = arms[ref]
        t, l, e, n = arms[method]
        for key, (point, lo, hi) in {
            "speedup": estimate(t0, t, bidx),
            "large_difference_pp": estimate(l * 100, l0 * 100, bidx, False),
            "identity_difference_pp": estimate(e * 100, e0 * 100, bidx, False),
            "length_ratio": estimate(n, n0, bidx),
        }.items():
            contrasts.append(
                dict(ref=ref, method=method, quantity=key, estimate=point, lo=lo, hi=hi)
            )
    write(out, "archived_arms", stats)
    write(out, "paired_inference", contrasts)
    quality = []
    for name in ("qwen3-4b", "llama31-8b", "gemma4-12b", "llama-original"):
        original = name == "llama-original"
        f = (
            "llama-l40s-standard-quality-v1.json"
            if original
            else f"q276-standard-quality-{name}.json"
        )
        j = load(FOUR / f)
        assert j["manifest_sha256"] == PANEL
        for d in (0, 1):
            a = f"hier_d{d}" + ("" if original else "_q276")
            b = f"direct_d{d}"
            for task in ("gsm8k", "humaneval", "mbpp"):
                x, y = [j["scores"][k][task] for k in (a, b)]
                assert x["total"] == y["total"] == 128
                pair = j["paired"][a + "_vs_" + b][task]
                assert x["passed"] - y["passed"] == pair["wins"] - pair["losses"]
                quality.append(
                    dict(
                        model=name,
                        calibration=32 if original else 276,
                        delta=d,
                        task=task,
                        total=128,
                        steve=x["passed"],
                        direct=y["passed"],
                        wins=pair["wins"],
                        losses=pair["losses"],
                    )
                )
    write(out, "transfer_accuracy", quality)

    def table(name):
        return {x["arm"]: x for x in csv.DictReader((ROOT / "poster/final/data" / name).open())}

    batches = []
    q = table("table_bsz_standard.csv")
    for key, ci in table("batch_intervals.csv").items():
        a = q[key]
        b = q["direct_w8_int8_" + key.split("int4_")[1]]
        x = float(a["speedup_vs_matched_direct"])
        assert abs(float(a["tok_per_s"]) / float(b["tok_per_s"]) - x) < 0.0003
        batches.append(
            dict(
                model="Qwen3-8B",
                batch=a["batch_size"],
                policy=key.split("int4_")[1].split("_")[0],
                throughput_ratio=x,
                lo=ci["speedup_lo"],
                hi=ci["speedup_hi"],
            )
        )
    llama = load(FOUR / "llama-l40s-batch-v1-summary.json")
    assert llama["manifest_sha256"] == PANEL and llama["panel_prompts"] == 256
    for row in llama["comparisons"]:
        v = row["speedup"]["all"]
        batches.append(
            dict(
                model="Llama-3.1-8B",
                batch=row["batch_size"],
                policy="d0" if row["policy"] == "exact" else "d1",
                throughput_ratio=v["estimate"],
                lo=v["ci95"][0],
                hi=v["ci95"][1],
            )
        )
    write(out, "batch_throughput", batches)
    print("Checked timing, agreement, transfer, and batch rows.")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
