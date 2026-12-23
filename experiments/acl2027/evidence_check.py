"""Offline verification of numerical evidence. Uses only the standard library.

Usage from the extracted evidence archive: python evidence_check.py analysis
Runs with assertions enabled. Does not execute model output.
"""
from collections import defaultdict, Counter
import hashlib
import math
from pathlib import Path
import sys

if __package__:
    from .crosscheck import rows, eq, recompute
else:
    from crosscheck import rows, eq, recompute


def avg(seq):
    items = list(seq)
    return math.fsum(items) / len(items)


def quantile(seq, p):
    data = sorted(seq)
    idx = p * (len(data) - 1)
    i = math.floor(idx)
    return data[i] + (idx - i) * (data[math.ceil(idx)] - data[i])


def check_totals(folder):
    groups = defaultdict(list)
    methods = defaultdict(dict)
    for r in rows(folder / "per_prompt.csv"):
        name = r["method"]
        k = r["model"], r["seed"], r["prompt_id"]
        assert name not in methods[k]
        methods[k][name] = r
        if r.get("seconds") and not name.startswith("mix"):
            for task in ("all", r["task"]):
                groups[r["model"], task, name].append(r)
    for block in methods.values():
        # Timing projections are distinct from the one-coin decoder timings.
        for name, p, q, a in [("mix20", "direct0", "replica", .2),
                              ("mixB2", "direct0", "replica", math.exp(-2)),
                              ("mixD", "direct0", "direct1", math.exp(-2)),
                              ("mixS", "s0", "s1", math.exp(-2))]:
            if name not in block:
                continue
            for key in ("seconds", "accuracy", "cap", "tokens"):
                if block[name].get(key):
                    eq(block[name][key], a*float(block[p][key])+(1-a)*float(block[q][key]), name, key)
            if name in ("mix20", "mixB2"):
                # Recompute the signed sample contribution using log-sum-exp.
                u, v = math.log(a), math.log1p(-a)+float(block[q]["llr"])
                eq(block[name]["kl"], -max(u,v)-math.log1p(math.exp(-abs(u-v))), name)
        if "shared4" in block and "s1" in block and block["s1"].get("kl"):
            assert float(block["shared4"]["kl"])+1e-7 >= float(block["s1"]["kl"])
        if "routeS" in block:
            assert len({block[k]["exact_route"] for k in ("routeS", "routeD", "routeF")}) == 1
    if (folder/"requests_summary.csv").is_file():
        for r in rows(folder / "requests_summary.csv"):
            grp = groups.pop((r["model"],r["task"],r["method"]))
            eq(r["samples"], len(grp))
            for key, label in (("seconds","seconds"),("tokens","total_tokens"),
                               ("cap","capped"),("accuracy","pass_count")):
                eq(r[label], math.fsum(float(o.get(key) or 0) for o in grp))
            eq(r["graded"], sum(bool(o.get("accuracy")) for o in grp))
            for field,label in (("tokens","length"),("seconds","time")):
                for q in (50,95):
                    eq(r[f"{label}_p{q}"], quantile([float(o[field]) for o in grp], q/100))
        assert not groups
    if not (folder/"certificate.csv").exists():
        return
    idx = defaultdict(list)
    for (model,seed,pid),block in methods.items():
        for name,item in block.items():
            for s in ("all",seed):
                for t in ("all",item["task"]) + (() if item["task"] in ("chat","alpaca") else ("graded",)):
                    idx[model,s,t,name].append(item)
    for r in rows(folder/"certificate.csv"):
        k = r["model"],r["seed"],r["task"]
        av = idx[*k,r["unrestricted"]]
        bv = idx[*k,r["bounded"]]
        assert len(av)==len(bv)==int(r["samples"])
        budget=float(r["budget"])
        c=[float(o["kl"]) for o in av]
        y=[float(o["kl"]) for o in bv]
        n=[int(float(o["ref_n"])) for o in av]
        hi=[min(v,budget) for v in c]
        lo=[max(0.,u-.125-(t-1)*2e-6) if v+(t-1)*2e-6>budget else u
            for u,v,t in zip(hi,c,n)]
        assert all(l-2e-7<=v<=h+2e-7 for l,v,h in zip(lo,y,hi))
        eq(r["low"],avg(lo))
        eq(r["high"],avg(hi))
        eq(r["max_measured"],max(y))
        eq(r["mean_uncapped"],avg(c))
        eq(r["measured"],avg(y))
        eq(r["mean_gap"],avg(hi)-avg(y))
        eq(r["above_budget"],sum(v>budget for v in c))
        eq(r["fraction_tokens_on_paths_above"],sum(t for t,v in zip(n,c) if v>budget)/sum(n))


def check_gain(folder):
    paths=defaultdict(list)
    for r in rows(folder/"blocks.csv"):
        paths[r["model"],r["seed"],r["prompt_id"]].append(r)
    for group in paths.values():
        pos=1
        for r in sorted(group,key=lambda v:int(v["start"])):
            assert int(r["start"])==pos
            pos+=int(r["n"])
    for r in rows(folder/"summary.csv"):
        model = r["model"]
        d=float(r["delta"])
        n=0
        a=b=0.
        floor=total=base=0.
        count = sum(m==model for m,s,p in paths)
        assert count==int(r["trajectories"])
        for (m,s,p),parts in paths.items():
            if m!=model:continue
            for item in parts:
                t=int(item["n"])
                x=float(item["tv_r"])-float(item[f"tv_{d:g}"])
                z=float(item["stop"])
                k=float(item["kl_r"])
                gain=k-float(item[f"kl_{d:g}"])
                bound=(1-math.exp(-d))*max(0.,x-z)+2*math.exp(-d)*x*x/t
                assert gain+1e-8>=bound
                floor+=bound
                total+=gain
                base+=k
                n+=t
                a+=x
                b+=z
        eq(n,r["positions"])
        eq(a/n,r["rejection"])
        eq(b/n,r["stop_mass"])
        eq(base/count,r["kl_replica"])
        eq((base-total)/count,r["kl_steve"])
        eq(total/count,r["observed"])
        eq(floor/count,r["lower"])
        eq(((1-math.exp(-d))*max(0.,a-b)+2*math.exp(-d)*a*a/n)/count,r["lower_pooled"])
    print(folder.name, len(paths), "reference trajectories verified")


def check_sides(folder):
    groups=defaultdict(list)
    for r in rows(folder/"per_prompt.csv"):
        for task in ("all",r["task"],"graded") if r["task"]!="chat" else ("all","chat"):
            groups[r["model"],task,r["method"]].append(r)
    for r in rows(folder/"paired.csv"):
        method,_,other=r["method"].partition("-")
        metric=r["metric"]
        key = r["model"],r["task"]
        def value(k):
            items=groups[*key,k]
            assert len(items)==int(r["prompts"])*len(r["seed_set"].split("/"))
            if metric.endswith("_per_token"):
                name=metric[:-10]
                den="scored" if name=="nll_residual" else "ref_n" if name.endswith("_p") else "output_n"
                return avg(float(i[name]) for i in items)/avg(float(i[den]) for i in items)
            return avg(float(i[metric]) for i in items)
        eq(r["value"],value(method)-(value(other) if other else 0.),*key,method,metric)
    print(folder.name, len(groups), "forward and reverse groups verified")


def check_screen(folder):
    paths=defaultdict(dict)
    totals={}
    bymodel=defaultdict(set)
    for r in rows(folder/"counts.csv"):
        model,d,use,pid,task=(r[k] for k in ("model","slack","selection","prompt_id","task"))
        assert use in ("reached","submitted") and d in ("0","1")
        assert task in {"gsm8k","mbpp","humaneval","chat"}
        bymodel[model,d,use].add(pid)
        fields={k:int(v) for k,v in r.items() if k not in ("model","slack","selection","prompt_id","task")}
        assert min(fields.values())>=0
        for ds in ("all",task):
            records=paths[model,d,use,ds]
            assert pid not in records
            records[pid]=fields
        n=fields["n"]
        for meth,dis in (("raw","fixed"),("replica","induced")):
            assert sum(fields[meth+"_"+k] for k in ("hit","tie","near","far","stop"))==n
            assert fields[dis]+fields["both_fail"]==fields[meth+"_stop"]+fields[meth+"_far"]
        assert n==sum(fields[k] for k in ("both_pass","both_fail","fixed","induced"))
        assert fields["both_strict"]==sum(fields["strict_"+k] for k in ("both_pass","both_fail","fixed","induced"))
        assert fields["both_strict"]<=fields["both_disagree"]<=n
    assert len(set(map(frozenset,bymodel.values())))==1 and len(next(iter(bymodel.values())))==464
    assert len(bymodel)==4*len({k[0] for k in bymodel})
    for r in rows(folder/"summary.csv"):
        key=tuple(r[k] for k in ("model","slack","selection","task"))
        entries=paths.pop(key)
        assert len(entries)==int(r["prompts"])=={"chat":80,"all":464}.get(key[-1],128)
        values=Counter()
        for counts in entries.values():values.update(counts)
        for k,v in values.items():eq(r[k],v)
        for label in ("raw","replica"):
            hit,tie,near,far=[values[label+"_"+k] for k in ("hit","tie","near","far")]
            if values["n"]>hit:eq(r[label+"_kept_pct"],100*(tie+near)/(values["n"]-hit))
            if near+far:eq(r[label+"_near_strict_pct"],100*near/(near+far))
        if key[-1]=="all":totals[key[:3]]=values
    assert not paths
    for r in rows(folder/"intervals.csv"):
        t=totals[tuple(r[k] for k in ("model","slack","selection"))]
        subset=r["subset"]
        count,prefix={"strict":("both_strict","strict_"),"both_miss":("both_disagree","both_disagree_"),
                      "all_pairs":("n","")}[subset]
        eq(r["n"],t[count])
        eq(r["pass_gain_pp"],100*(t[prefix+"fixed"]-t[prefix+"induced"])/t[count])
    print(folder.name,len(totals),"paired screening panels verified")


def check_math(folder):
    """Independently audit the numerical and unparsed failure counts."""
    original = {(r["model"], r["seed"], r["prompt_id"], r["method"]): r
                for r in rows(folder / "per_prompt.csv") if r["task"] == "gsm8k"}
    joint = defaultdict(dict)
    for r in rows(folder / "math_labels.csv"):
        k = r["model"], r["seed"], r["prompt_id"]
        q = original[k + (r["method"],)]
        assert r["method"] not in joint[k]
        label = r["outcome"]
        end, kind = label.split("_", 1)
        assert end in ("cap", "stop") and kind in ("pass", "numeric_error", "unparsed")
        eq(q["accuracy"], int(kind == "pass"))
        eq(q["cap"], int(end == "cap"))
        joint[k][r["method"]] = (end, kind)
    cells = defaultdict(Counter)
    for (model, seed, _), data in joint.items():
        a, x = data["s1"]
        for ref, (b, y) in data.items():
            if ref == "s1":
                continue
            subset = "cap_both" if a == b == "cap" else ("cap_s1" if a == "cap" else
                    ("cap_ref" if b == "cap" else "stop_both"))
            for g in (seed, "all"):
                for j in (subset, "all"):
                    d = cells[model, g, ref, j]
                    d["n"] += 1
                    d["s1_" + x] += 1
                    d["ref_" + y] += 1
                    d["gain"] += x == "pass" and y != "pass"
                    d["loss"] += x != "pass" and y == "pass"
    seen = set()
    for r in rows(folder / "math_pairs.csv"):
        k = r["model"], r["seed"], r["ref"]
        t = (*k, r["subset"])
        assert t not in seen
        seen.add(t)
        d = cells[t]
        n = cells[k + ("all",)]["n"]
        assert n == 128 if r["seed"] != "all" else n >= 128 and n % 128 == 0
        eq(r["denominator"], n)
        eq(r["net"], d["gain"] - d["loss"])
        for field in set(r) - {"model", "seed", "ref", "subset", "net", "denominator"}:
            eq(r[field], d[field])
    assert seen and set(cells) <= seen and len(seen) == 5 * len({t[:3] for t in seen})
    print(folder.name, len(joint), "paired GSM8K outcomes checked")


def check_paths(folder):
    traces = {(r["model"],r["seed"],r["prompt_id"],r["method"]):r
              for r in rows(folder / "per_prompt.csv")}
    kappa = 1/(math.e-2)
    stats = defaultdict(list)
    seen = set()
    for r in rows(folder / "budget_paths.csv"):
        key = (r["model"], r["seed"], r["prompt_id"], r["method"])
        h = r["history"]
        assert (*key, h) not in seen and h in ("own","target")
        seen.add((*key,h))
        base = traces[key]
        f, b = float(r["conditional_forward"]),float(r["conditional_reverse"])
        assert 0 <= f+1.e-6 <= 2.+2.e-6 and -1.e-6<=b<=kappa*f+1.e-6
        if h=="target":
            eq(base["kl"], f)
        eq(r["tokens"], base["ref_n" if h=="target" else "tokens"])
        assert r["task"]==base["task"]
        for task in ("all",r["task"]):
            stats[r["model"],task,r["method"],h].append(f if h=="target" else b)
    for s in rows(folder / "budget_kl.csv"):
        h = s["history"]
        xs = stats.pop((s["model"],s["task"],s["method"],h))
        assert s["direction"] == ("forward" if h=="target" else "reverse")
        eq(s["ceiling"],2 if h=="target" else 2*kappa)
        eq(s["samples"],len(xs))
        eq(s["largest_path_cost"],max(xs))
        eq(s["mean_kl"],avg(xs))
    assert seen and not stats
    print(folder.name,len(seen),"path costs checked")


def check_prefix(folder):
    vals = defaultdict(list)
    ids = defaultdict(set)
    for q in rows(folder/"per_prompt.csv"):
        if q["method"] not in ("sg","dg"):
            continue
        m,k=q["model"],q["method"]
        i=(q["prompt_id"],q["seed"])
        assert i not in ids[m,k]
        ids[m,k].add(i)
        ell=-float(q["sample_kl"])
        peak=float(q["max_log_ratio"])
        assert abs(ell)<=peak+1.e-9 and peak<=2.+1.e-9
        eq(q["switch"],float(peak>=1.-2.e-6))
        w=math.exp(ell)
        for field,num in dict(weight=w,forward_check=w-1-ell,reverse=w*ell-w+1,
                              total_variation=.5*abs(w-1),forward=float(q["kl"]),
                              switched=float(q["switch"])).items():
            vals[m,k,field].append(num)
    expected={x:avg(v) for x,v in vals.items()}
    for (m,k,f),v in vals.items():
        if k=="sg":
            assert ids[m,k]==ids[m,"dg"]
            expected[m,"sg-dg",f]=avg(v)-expected[m,"dg",f]
    for q in rows(folder/"prefix_audit.csv"):
        m=q["model"]
        expected_ids=ids[m,"sg"]
        eq(q["prompts"],len({z[0] for z in expected_ids}))
        assert set(q["seeds"].split("/"))=={z[1] for z in expected_ids}
        eq(q["value"],expected.pop((m,q["method"],q["metric"])))
    assert not expected and vals


def check_choices(folder):
    """Recompute the task-wise envelope from the separately verified task cells."""
    cells = {}
    for row in rows(folder/"aggregate.csv"):
        if row["task"] in ("all", "graded") or not row["seconds"]:
            continue
        cells[row["model"], row["seed_set"], row["task"], row["method"]] = (
            int(row["prompts"]) * float(row["seconds"]))
    targets = {"routeS"} if folder.name == "nested" else {"s1", "adapt", "sg"}
    tasks = ({"gsm8k", "mbpp", "alpaca"} if folder.name == "transfer" else
             {"gsm8k", "mbpp", "humaneval", "chat"})
    checked = set()
    for row in rows(folder/"task_choice.csv"):
        model, seeds, arm = (row[k] for k in ("model", "seed_set", "method"))
        refs = set(row["eligible"].split("|"))
        eligible = {"direct0", "fd0", "dg"}
        if arm != "sg":
            eligible.update(("fdb", "dbfast"))
            if folder.name != "transfer":
                eligible.add("db")
        if arm == "s1":
            eligible.update(("direct1", "fd1"))
            if folder.name != "transfer":
                eligible.add("d4")
        if arm == "routeS":
            eligible.update(("routeD", "routeF"))
        assert refs == eligible and row["single"] in refs
        choice = dict(x.split("=") for x in row["choices"].split("|"))
        assert set(choice) == tasks and set(choice.values()) <= refs
        def total(k):
            return math.fsum(cells[model, seeds, t, k] for t in tasks)
        for task in tasks:
            eq(cells[model, seeds, task, choice[task]],
               min(cells[model, seeds, task, k] for k in refs), model, arm, task)
        eq(total(row["single"]), min(map(total, refs)), model, arm)
        eq(row["speed_single"], total(row["single"])/total(arm), model, arm)
        eq(row["speed"], math.fsum(cells[model, seeds, t, choice[t]] for t in tasks)/total(arm),
           model, arm)
        assert int(row["resamples"]) == 10000
        assert math.isfinite(float(row["simultaneous_lower95"]))
        assert (model, arm) not in checked
        checked.add((model, arm))
    assert checked == {(model, arm) for model in ("llama", "qwen") for arm in targets}


def check_allocation(folder):
    """The equal-retention comparison shares prefixes and target law with transfer."""
    ref = {r["prompt_id"]: r for r in rows(folder.parent/"transfer"/"per_prompt.csv")
           if r["model"] == "qwen" and r["method"] == "s1"}
    rows_seen = set()
    for row in rows(folder/"allocation.csv"):
        pid = row["prompt_id"]
        assert pid not in rows_seen and row["model"] == "qwen" and row["seed"] == "2027"
        rows_seen.add(pid)
        assert row["task"] == ref[pid]["task"]
        n = int(row["positions"])
        eq(n + 1, ref[pid]["ref_n"])
        eq(row["base"], ref[pid]["kl"])
        assert 0 <= float(row["max_retention_error"]) < 2e-12
        old, new = (float(row[k]) for k in ("base", "minimum"))
        r, s = (float(row[k]) for k in ("base_reverse_on_target","minimum_reverse_on_target"))
        assert -2.e-9 <= new <= old + 2.e-9 and -2.e-9 <= s <= r + 2.e-9
        assert 0 <= int(row["minimum_after"]) <= int(row["base_after"]) <= n
        assert (int(row["minimum_after"]) > 0) == (new > 2)
        assert (int(row["base_after"]) > 0) == (old > 2)
    assert len(rows_seen) == 336 and rows_seen == set(ref)
    print(folder.name,len(rows_seen),"matched allocation comparisons checked")


def main(root):
    if not __debug__:
        raise ValueError("Run with assertions enabled")
    hashes=root.parent/"SHA256SUMS"
    if hashes.exists():
        for line in hashes.read_text().splitlines():
            expected,name=line.split("  ",1)
            path=(root.parent/name).resolve()
            assert path.is_relative_to(root.parent.resolve())
            assert hashlib.sha256(path.read_bytes()).hexdigest()==expected,name
    assert root.is_dir()
    count=0
    for x in sorted(root.iterdir()):
        if not x.is_dir():continue
        if (x/"blocks.csv").is_file() and (x/"summary.csv").exists():
            check_gain(x)
        elif x.name=="allocation":
            check_allocation(x)
        elif x.name=="two-sided":
            check_sides(x)
        elif (x/"counts.csv").exists() and (x/"traces.csv").exists():
            check_screen(x)
        elif (x/"per_prompt.csv").is_file() and (x/"audit.csv").is_file():
            recompute(x)
            check_totals(x)
            if (x/"task_choice.csv").is_file():
                check_choices(x)
            if (x/"math_labels.csv").is_file():
                check_math(x)
            if (x/"budget_paths.csv").is_file():
                check_paths(x)
            if (x/"prefix_audit.csv").is_file():
                check_prefix(x)
        else:
            continue
        count+=1
    assert count
    print(count,"evidence folders checked")


if __name__=="__main__":
    main(Path(sys.argv[1]))
