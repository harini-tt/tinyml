"""Independent checks on complete JSONL runs. Missing rows invalidate an arm."""

from collections import defaultdict
from pathlib import Path
import argparse
import json
import math
from tools.analyze import validate_trace_decision
from .panels import read, digest


def check_returned_blocks(row, seq, resolved):
    """An overlapped direct worker may execute one more block before the
    host observes a terminal token or cap. Validate every block, including
    that overhang. Count only blocks reaching the returned completion.
    """
    pos = 1
    reached = 0
    tokens = row["token_ids"]
    for tr in seq:
        assert tr["start"] == pos
        block = tr["committed"]
        assert block
        if pos < len(tokens):
            reached += 1
            n = min(len(block),len(tokens)-pos)
            assert tokens[pos:pos+n] == block[:n]
        pos += len(block)
    assert pos >= len(tokens) == row["n"]
    assert reached == row["checks"]
    if len(seq) != reached:
        assert resolved["disable_overlap_schedule"] is False
        assert len(seq) == reached + 1 and seq[-1]["start"] >= row["n"]
        assert reached and (row["ended"] or row["n"] == row["cap"])


def check_diagnostics(row, traces, args, eos):
    tokens = row["token_ids"]
    total = 0 if args["teacher"] and args["arm"].startswith("hier") else 1
    count = 0
    for tr in traces:
        if "request" in tr:
            assert tr["request"] == row["rid"]
            assert tr["start"] == row["prompt_tokens"] + total - 1, (
                tr["start"],
                row["prompt_tokens"],
                total,
            )
            validate_trace_decision(tr)
            seq = tr["emitted"]
        else:
            assert tr["rid"] == row["rid"] and tr["start"] == total, (
                row["prompt_id"],
                total,
                tr["start"],
            )
            if args["teacher"]:
                n = tr["n"]
                assert n > 0 and len(tr["gaps"]) == len(tr["argmax_miss"]) == n
                assert all(math.isfinite(v) and v >= 0 for v in tr["gaps"])
                if args["kl"]:
                    assert tr["sums"]
                    if args.get("duplex"):
                        assert len(tr["p_entropy"])==n and all(math.isfinite(x) and x>=0 for x in tr["p_entropy"])
                        assert tr["surprisal"]>=0 and tr["q_entropy"]>=0 and math.isfinite(tr["evidence"])
                        assert set(tr["duplex"])==({"mix20","law"} if args["native"] else {"law"})
                        for key,x in tr["duplex"].items():
                            assert len(x)==7 and x[:3]==tr["sums"][key]
                            assert all(math.isfinite(v) for v in x) and min(x[:-1])>=-1.e-8
                            if not args["native"]:assert max(x[3:6])<=1.e-8
                    if args.get("marginal"):
                        assert n==1 and set(tr["sums"])=={"point","full"}
                        assert abs(tr["mass"]-1.)<1.e-8 and 0<tr["posterior_max"]<=1.+1.e-8
                        assert tr["sums"]["full"][0]<=tr["conditional_bound"]+1.e-8
                        assert -1.e-8<=tr["conditional_bound"]<=math.tanh(.5)+1.e-8
                        assert max(abs(tr["realized"]),abs(tr["realized_point"]))<=1.+1.e-8
                        assert math.isfinite(tr["surprisal"]) and math.isfinite(tr["entropy"])
                    for k, metrics in tr["sums"].items():
                        assert len(metrics) == 3 and all(
                            math.isfinite(v) and v >= -1e-8 for v in metrics
                        )
                        assert metrics[2] <= n + 1e-8
                        if k in ("s0.0", "d0.0"):
                            assert max(map(abs, metrics)) < 1e-7
                        if k.startswith("s"):
                            assert all(
                                a <= b + 1e-7 for a, b in zip(metrics, tr["sums"]["r"], strict=True)
                            )
                        if k[0] in "sd":
                            delta = 1.0 if k[1] == "B" else float(k[1:])
                            assert max(metrics[:2]) <= n * delta * math.tanh(delta / 2) + 1e-7
                if tr.get("prefill"):
                    assert total == 0 and n == 1
                    count -= 1
                total += n
                count += 1
                continue
            if args["screen"]:
                c, t = tr["replica"], tr["target"]
                n = len(c)
                assert n == len(t) == len(tr["raw"]) == len(tr["raw_gap"]) == len(tr["replica_gap"])
                assert all(math.isfinite(x) and x >= 0 for x in tr["raw_gap"] + tr["replica_gap"])
                delta = {"hier_d1": 1.0, "hier_d05": 0.5, "hier_d0": 0.0}[args["arm"]]
                ok = [
                    x == y or (x not in eos and y not in eos and delta > 0 and gap <= delta)
                    for x, y, gap in zip(c, t, tr["replica_gap"], strict=True)
                ]
                nacc = next((i for i, b in enumerate(ok) if not b), n)
                assert tr["accepted"] == nacc
                seq = c[:nacc] + t[nacc : nacc + 1]
            else:
                n = tr["accepted"]
                seq = tr["emitted"]
                ceiling = 32 if args.get("short_buffer") else 64
                assert 0 <= n <= tr["drafted"] == len(tr["candidate"]) <= ceiling
                assert seq[:n] == tr["candidate"][:n] and len(seq) == min(n + 1, tr["drafted"])
                if n < tr["drafted"]:
                    assert seq[n] != tr["candidate"][n]
        assert seq and tokens[total : total + len(seq)] == seq, (row["prompt_id"], total, len(seq))
        total += len(seq)
        count += 1
    assert total == len(tokens), (row["prompt_id"], total, len(tokens))
    assert count == row["checks"], (count, row["checks"], row["prompt_id"])


def validate(root, log=None):
    root = Path(root)
    cfg = json.loads((root / "configuration.json").read_text())
    resolved = json.loads((root / "resolved.json").read_text())
    done = json.loads((root / "complete.json").read_text())
    args = cfg["args"]
    assert __debug__ and cfg["gpu"].split(",")[0] in ("NVIDIA RTX PRO 6000 Blackwell Server Edition",) and cfg["gpu"] == done["gpu"]
    assert done["records_sha256"] == digest(root / "records.jsonl")
    rows = read(root / "records.jsonl")
    eos = frozenset(cfg["eos"])
    llama = args.get("model") == "llama31_8b"
    assert eos == ({128001,128008,128009} if llama else {151643,151645})
    if args.get("int8_final"):
        assert resolved["model_path"].endswith("/qwen3_8b-replica-int8-final")
        assert resolved["quantization"]=="compressed-tensors"
        assert "drafter-int4" in " ".join(cfg["argv"])
        assert args["teacher"] or (args["arm"]=="replica_dflash" and "TINYML_HIER_TARGET" not in cfg["env"])
    if args.get("draft4"):
        assert "drafter-int4" in " ".join(cfg["argv"])
    if args.get("budget") is not None:
        assert float(cfg["env"]["STEVE_REQUEST_BUDGET"]) == args["budget"]
    if args.get("prefix_bound") is not None:
        assert float(cfg["env"]["STEVE_PREFIX_BOUND"]) == args["prefix_bound"]
    if args.get("score_replay"):
        assert cfg["env"]["STEVE_SCORE_REPLAY"]=="1"
    if args.get("marginal"):
        assert cfg["env"]["STEVE_MARGINAL"]=="1" and args["teacher"] and args["arm"]=="direct_d1"
    if args.get("duplex"):
        assert cfg["env"]["STEVE_DUPLEX"]==("replica" if args["native"] else "slack")
    for opt in ("adaptive","full_draft","shortcut","route"):
        assert bool(args.get(opt)) == (cfg["env"].get("STEVE_" + opt.upper()) == "1")
    if "--speculative-num-draft-tokens" in cfg["argv"]:
        assert int(cfg["argv"][cfg["argv"].index("--speculative-num-draft-tokens")+1]) == (7 if args["model"]=="qwen3_14b" else 16)
    assert done["n"] == len(rows) == len({r["prompt_id"] for r in rows}) == cfg["expected"] > 0
    assert done["tokens"] == sum(r["n"] for r in rows)
    assert not resolved.get("disable_radix_cache") is False
    arm = args["arm"]
    smoke = args["panel"] == "smoke"
    hier = arm.startswith("hier")
    teacher = bool(args["teacher"])
    if hier and args["temp"]:
        assert cfg["env"]["TINYML_HIER_BUFFER"] == ("32" if args.get("short_buffer") else "64")
    gpu_peak = done["memory"]["peak_mib"]
    assert 1000 < gpu_peak["decode"] <= int(cfg["gpu"].split(",")[2]) and done["memory"]["sample_count"] > 1
    assert resolved.get("random_seed") in (None, args["seed"])
    if log is not None:
        txt = Path(log).read_text(errors="replace")
        if args.get("route"):
            assert "STEVE request route warmup0 exact=1" in txt
            assert "STEVE request route warmup1 exact=0" in txt
        if args.get("full_draft"):
            name = "inner" if hier else "direct"
            assert f"STEVE {name} full draft sampling active" in txt
        if args.get("adaptive"):
            assert "STEVE adaptive 64/32 active" in txt
        if args.get("shortcut"):
            assert "STEVE exact shortcut enabled" in txt
        if args.get("prefix_bound") is not None:
            assert "STEVE prefix guard limit=" in txt
        assert "FINISHED ARM " + arm in txt
        if args["stock"]:
            assert "STEVE using native DFlash sampling verification kernel" in txt
        if args["temp"] and arm != "bf16":
            if args.get("standard_filter"):
                assert cfg["env"]["STEVE_STANDARD_PRESET"] == args["model"]
                assert "STEVE preset "+args["model"]+" active:" in txt
            elif args["temp"] == 0.6:
                assert cfg["env"]["STEVE_QWEN_SAMPLE"] == "1"
                assert "STEVE Qwen T0.6 K20 P0.95 active:" in txt, arm
            else:
                assert "STEVE T1 active:" in txt, arm
        if hier:
            assert "(mode=hier)" in txt and "tinyml shared BF16 prefill active" in txt
            assert f"verified copies={smoke}" in txt
            if args["native"]:
                assert "dual-forward prompt sources=replica-replica" in txt
        if args.get("loop_gate") is not None:
            assert "checkpoints/sglang/dloop" in cfg["argv"]
            assert resolved["model_path"]=="Qwen/Qwen3-8B"
            if args["loop_gate"]<=0:
                if args.get("no_loop_log"):
                    assert "DLoop graphs ready" in txt and f"gate {args['loop_gate']} trace False" in txt
                    assert cfg["env"]["STEVE_DLOOP_TIMED"] == "1"
                    assert float(cfg["env"]["STEVE_DLOOP"]) == args["loop_gate"]
                    assert not (root / "loop.jsonl").exists()
                    assert {"STEVE_DLOOP_LOG", "STEVE_DLOOP_AUDIT"}.isdisjoint(cfg["env"])
                else:
                    from .loop_validation import check_loop_log
                    check_loop_log(root,rows,args)
        if arm.startswith("direct") and args.get("loop_gate") is None:
            assert "tinyml draft W8 ready" in txt
            assert (
                "tinyml draft W8 graph sampler installed" in txt
                or "tinyml draft W8 eager sampler used" in txt
            )
        if not hier:
            assert "(mode=hier)" not in txt
    traces = defaultdict(list)
    diagnostic = teacher or args["screen"] or (hier and smoke)
    if diagnostic:
        file = (
            "greedy_trace.jsonl"
            if hier and smoke and not (teacher or args["screen"] or args["temp"])
            else "diagnostics.jsonl"
        )
        for t in read(root / file):
            rid = t.get("rid", t.get("request"))
            if rid not in ("warmup0", "warmup1"):
                traces[rid].append(t)
        assert set(traces) <= set(r["rid"] for r in rows)
    if teacher:
        teacher_rows = read(root / "forced.jsonl")
        forced = {x["rid"]: x["token_ids"] for x in teacher_rows}
        assert len(forced) == len(rows)
    for row in rows:
        assert row["temperature"] == args["temp"] and row["arm"] == arm
        if args.get("standard_filter"):
            assert (row["temperature"],row["top_k"],row["top_p"])==((.6,-1,.9) if llama else (.7,20,.8))
        assert row["seed"] == args["seed"] and row["cached"] in (None, 0)
        tokens = row["token_ids"]
        assert 0 < len(tokens) == row["n"] <= row["cap"]
        assert not any(t in eos for t in tokens[:-1])
        assert row["ended"] == (tokens[-1] in eos) and row["cap_hit"] == (not row["ended"])
        assert row["ended"] or row["n"] == row["cap"]
        if teacher:
            assert tokens == forced[row["rid"]]
        if arm != "bf16" and row["n"] > 1:
            assert row["checks"] > 0
        if teacher or args["screen"]:
            assert row["seconds"] is None
        else:
            assert math.isfinite(row["seconds"]) and row["seconds"] > 0
        if diagnostic:
            check_diagnostics(row, traces[row["rid"]], args, eos)
    if args.get("score_replay"):
        for row in rows:
            for t in traces[row["rid"]]:
                ratio=t["step_lr"]
                k=t["step_cost"]
                assert len(k)==len(ratio)==t["n"]
                assert all(abs(v)<=1+1e-8 for v in ratio)
                assert all(-1.e-9<=v<=.463 for v in k)
                assert abs(sum(k)-t["sums"]["s1.0" if hier else "d1.0"][0])<1.e-8
    if smoke and args.get("prefix_bound") is not None:
        bound=args["prefix_bound"]
        seq=defaultdict(list)
        for tr in read(root/"diagnostics.jsonl"):
            seq[tr["rid"]].append(tr)
        switched=0
        for row in rows:
            score=0.
            tokens=row["token_ids"][:1]
            group=seq[row["rid"]]
            if hier:
                assert len(group)==row["checks"]
            else:
                check_returned_blocks(row,group,resolved)
            for tr in group:
                assert tr["start"]==len(tokens)
                closed=abs(score)>=bound-1.-2.e-6
                assert closed==tr["exact"]
                if args.get("adaptive"):
                    assert tr["drafted"]<=tr["active_cap"]==(32 if closed else 64)
                new=tr["emitted" if hier else "committed"]
                assert len(new)==len(tr["log_ratio"])
                for w in tr["log_ratio"]:
                    if abs(score)>=bound-1.-2.e-6:
                        assert w==0.
                        switched+=1
                    assert abs(w)<=1.000002
                    score+=w
                    assert abs(score)<=bound
                assert abs(score-tr["score"])<1.e-9
                tokens.extend(new)
            assert tokens[:row["n"]]==row["token_ids"]
        if bound<1.01:
            assert switched
    if args.get("route"):
        import random
        coin=random.Random(70020261223+args["seed"])
        assert len(set(r["rid"] for r in rows))==len(rows)
        for j,row in enumerate(rows):
            exact=j%2==0 if smoke or args["ids"] else coin.random()<math.exp(-2.)
            assert row["exact_route"]==exact and row["rid"].endswith("e" if exact else "f")
            if smoke:
                if log is not None:
                    assert f"STEVE request route {row['rid']} exact={int(exact)}" in txt
                if hier:
                    for step in traces[row["rid"]]:
                        assert step["active_cap"]==(32 if exact else 64)
                        assert step["drafted"]<=step["active_cap"]
                        assert step["exact"]==exact
        assert {r["exact_route"] for r in rows}=={True,False}
    if smoke and args.get("full_draft") and hier:
        sampled = 0
        for row in rows:
            for d in traces[row["rid"]]:
                buf = []
                cand = d["candidate"]
                for step in d["inner_trace"]:
                    assert len(buf) < len(cand)
                    c, a = step["committed"], step["proposed"]
                    sampled += step["non_argmax"]
                    assert len(a) == (9 if llama else 15)
                    assert 1 <= len(c) <= len(a)+1 and c[:-1] == a[:len(c)-1]
                    if len(c) <= len(a):
                        assert c[-1] != a[len(c)-1]
                    buf.extend(c)
                assert buf[:len(cand)] == cand
                assert not any(i in eos for i in cand[:-1])
        assert sampled > 0
    if smoke and args.get("full_draft") and not hier:
        groups = defaultdict(list)
        for d in read(root / "diagnostics.jsonl"):
            if "committed" in d:
                groups[d["rid"]].append(d)
        assert sum(d["non_argmax"] for seq in groups.values() for d in seq) > 0
        for row in rows:
            seq = groups[row["rid"]]
            tokens = row["token_ids"]
            check_returned_blocks(row,seq,resolved)
            out = tokens[:1]
            for d in seq:
                assert d["start"] == len(out)
                c, a = d["committed"], d["proposed"]
                assert len(a) == (9 if llama else 15)
                assert 1 <= len(c) <= len(a)+1 and c[:-1] == a[:len(c)-1]
                if len(c) <= len(a):
                    assert c[-1] != a[len(c)-1]
                out += c
            assert out[:len(tokens)] == tokens
    if smoke and args.get("budget") is not None:
        diag = [t for t in read(root / "diagnostics.jsonl") if "committed" not in t]
        assert diag
        if args.get("shortcut"):
            prior = defaultdict(lambda: args["budget"])
            for tr in diag:
                assert tr["exact"] == (prior[tr["rid"]] == 0)
                bal = tr.get("account",tr)["balance"]
                assert bal <= prior[tr["rid"]]
                prior[tr["rid"]] = bal
            if args["budget"] < .01:
                assert any(t["exact"] for t in diag)
        if args.get("adaptive"):
            prior = defaultdict(lambda: args["budget"])
            for tr in diag:
                cap = 32 if prior[tr["rid"]] == 0 else 64
                assert tr["active_cap"] == cap and tr["drafted"] <= cap
                prior[tr["rid"]] = tr["account"]["balance"]
            if args["budget"] < .01:
                assert {32,64} == {t["active_cap"] for t in diag}
        for tr in diag:
            a = tr.get("account", tr)
            assert 0 <= a["balance"] <= args["budget"] and a["partial"] <= 1
            assert -1e-8 <= a["actual"] <= args["budget"] - a["balance"] + 1e-4
        if args["budget"] < 0.01:
            assert any(tr.get("account",tr)["balance"] == 0 for tr in diag)
    if smoke and not teacher:
        same = [tuple(r["token_ids"]) for r in rows if r["prompt_id"].startswith("smoke/sample")]
        if len(same) >= 2:
            assert len(set(same)) > 1 if args["temp"] else len(set(same)) == 1
        assert any(r["ended"] for r in rows), "no EOS in smoke"
    if args["panel"] == "standard" and not (
        args["parts"] or args["limit"] or args["ids"] or args["allow_subset"]
    ):
        assert len(rows) == 464
    if args["panel"] == "math500":
        assert all(r["n"] <= 8192 and r["cap"] == 8192 for r in rows)
    if args["panel"] in ("hpilot","heldout"):
        from .transfer_panel import HELD, SEED, COUNTS
        from collections import Counter
        assert args["seed"]==SEED and cfg["inputs"]["heldout"]==HELD
        assert Counter(r["dataset"] for r in rows)==(
            COUNTS if args["panel"]=="heldout" else {k:1 for k in COUNTS})
        assert all(0<r["n"]<=1024-r["prompt_tokens"] for r in rows)
        if not teacher:
            assert all(r["cap"]+r["prompt_tokens"]==1024 for r in rows)
    seconds = sum(r["seconds"] or 0 for r in rows)
    return dict(
        gpu=cfg["gpu"],
        arm=arm,
        temp=args["temp"],
        records=len(rows),
        tokens=done["tokens"],
        cap=sum(r["cap_hit"] for r in rows),
        tps=round(done["tokens"] / seconds, 2) if seconds else None,
        memory_mib=round(gpu_peak["decode"]),
        checks=sum(r["checks"] for r in rows),
        sha=done["records_sha256"],
        code=cfg["git"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arms", type=Path, nargs="+")
    for arm in parser.parse_args().arms:
        print(arm, validate(arm, arm.parent / "logs" / (arm.name + ".txt")))
