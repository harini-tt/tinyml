"""One L40S, one SGLang engine, one arm. Run from the repository root.

Every timed arm uses the same requested panel and hardware within a shard.
No answer keys, problem tests, remote code, or untrusted generated code are run.
"""

import argparse, hashlib, json, math, os, platform, random, subprocess, threading, time
from dataclasses import replace
from importlib import metadata
from pathlib import Path
from sglang_engine.exp2_runner import table1_arms, build_arm_study, build_server_argv_and_env
from sglang_engine.client import fill_request, parse_fill
from steve.config import load_study
from .panels import read, write, digest

STUDY = "experiments/studies/study.exp2.l40s.toml"
ARMS = (
    "bf16",
    "direct_d0",
    "direct_d05",
    "direct_d1",
    "replica_dflash",
    "hier_d0",
    "hier_d05",
    "hier_d1",
)


def dump(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n")
    tmp.replace(path)


def gpu_info():
    rows = (
        subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,uuid,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        .strip()
        .splitlines()
    )
    assert len(rows) == 1 and rows[0].split(",")[0] in ("NVIDIA RTX PRO 6000 Blackwell Server Edition",)
    return rows[0]


class Vram:
    """Whole-device high-water sample, separate from PyTorch allocated bytes."""

    def __init__(self):
        import pynvml as nv

        nv.nvmlInit()
        self.nv = nv
        self.h = nv.nvmlDeviceGetHandleByIndex(0)
        self.samples = 0
        self.stop = threading.Event()
        self.state = "init"
        self.maximum = {}
        self.before = self.value()
        self.t = threading.Thread(target=self.loop, daemon=True)
        self.t.start()

    def value(self):
        return self.nv.nvmlDeviceGetMemoryInfo(self.h).used / 1024**2

    def loop(self):
        while not self.stop.is_set():
            kind = self.state
            v = self.value()
            self.maximum[kind] = max(v, self.maximum.get(kind, 0))
            self.samples += 1
            self.stop.wait(0.05)

    def finish(self):
        self.stop.set()
        self.t.join()
        assert self.samples > 2
        return dict(
            initial_mib=self.before,
            peak_mib=self.maximum,
            sample_count=self.samples,
            period_ms=50,
            measurement="NVML total used on an exclusive GPU",
        )


def selection(args):
    lock = json.loads((args.inputs / "inputs.json").read_text())
    panel = args.inputs / (args.panel + ".jsonl")
    assert digest(panel) == lock["hashes"][panel.name]
    items = read(panel)
    if args.ids:
        selection_ids = json.loads(args.ids.read_text())
        sel = {r["prompt_id"]: r for r in items}
        items = [sel[pid] for pid in selection_ids]
    if args.limit:
        items = items[: args.limit]
    if args.parts:
        a, b = map(int, args.parts.split("/"))
        assert 0 <= a < b
        items = items[a::b]
    if args.panel == "loopcal":
        assert all(not r["thinking"] and len(r["input_ids"]) + r["cap"] == 1024 for r in items)
    if args.panel == "math500":
        assert all(r["thinking"] and r["cap"] == 8192 for r in items)
    if args.panel in ("standard", "heldout", "hpilot"):
        assert all(not r["thinking"] and len(r["input_ids"]) + r["cap"] == 1024 for r in items)
        if args.panel != "standard":
            from .transfer_panel import SEED, HELD
            assert args.seed == lock["heldout_seed"] == SEED and lock["heldout"] == HELD
            assert len(items) == (336 if args.panel=="heldout" else 3)
    if args.teacher:
        assert args.temp == 0 and args.arm in ("hier_d1", "direct_d1")
        teach = {r["prompt_id"]: r["token_ids"] for r in read(args.teacher)}
        if args.allow_subset:
            items = [r for r in items if r["prompt_id"] in teach]
        for x in items:
            x["token_ids"] = teach[x["prompt_id"]]
            assert 0 < len(x["token_ids"]) <= x["cap"]
            x["cap"] = len(x["token_ids"])
    assert items and len({r["prompt_id"] for r in items}) == len(items)
    for x in items:
        x["rid"] = hashlib.sha256((x["prompt_id"] + f"/{args.seed}/{args.arm}").encode()).hexdigest()[
            :32
        ]
    return items, frozenset(lock["eos"]), lock


def configure(args, check=True):
    smoke = args.panel == "smoke"
    study = load_study(STUDY)
    cfg = table1_arms()[args.arm]
    if args.draft4:
        cfg = replace(cfg, head_precision="int4")
    key = args.model
    cfg = replace(cfg, block_size=7 if key == "qwen3_14b" else 16, max_total_tokens=2304)
    study["sglang"]["mem_fraction_static"]=0.968
    if key == "llama31_8b":
        cfg = replace(cfg, block_size=10, max_total_tokens=4160)
    is_hier = cfg.hier_mode == "hier"
    if is_hier and (args.temp or args.teacher or args.screen):
        cfg = replace(cfg, early_risk=False, buffer_cap=32 if args.short_buffer else 64)
    if args.temp and args.arm == "replica_dflash":
        cfg = replace(cfg, hier_mode="passthrough")
    if args.teacher or getattr(args,'loop_gate',None) is not None:
        cfg = replace(cfg, disable_overlap=True)
    if getattr(args,'loop_gate',None) is not None:
        cfg = replace(cfg, context_length=1600)
    if args.panel == "math500" or args.long:
        study.update(max_new_tokens=8192, max_seq_len=10240, thinking=True)
        cfg = replace(cfg, context_length=10368, max_total_tokens=12288)
    dest = args.out
    trace = (
        dest / "greedy_trace.jsonl" if is_hier and smoke and not args.temp and not args.teacher else None
    )
    study, trial = build_arm_study(
        study, cfg, model_key=key, smoke=smoke, trace_path=str(trace.resolve()) if trace else None
    )
    argv, env, role = build_server_argv_and_env(study, trial, 1, check_checkpoints=check)
    if getattr(args, "int8_final", False):
        idx = argv.index("--model-path")+1
        assert argv[idx].endswith("qwen3_8b-replica-nvfp4-a16-q276-lmhead-w8")
        assert "drafter-int4" in " ".join(argv)
        argv[idx] = "checkpoints/sglang/qwen3_8b-replica-int8-final"
    if getattr(args,'loop_gate',None) is not None:
        argv[argv.index("--speculative-draft-model-path")+1]="checkpoints/sglang/dloop"
        i=argv.index("--speculative-draft-model-quantization")
        del argv[i:i+2]
        env["TINYML_HIER_MODE"]="passthrough" if args.loop_gate<=0 else "off"
        if args.loop_gate<=0:
            env["STEVE_DLOOP"]=str(args.loop_gate)
            if getattr(args, "no_loop_log", False):
                env["STEVE_DLOOP_TIMED"] = "1"
            else:
                env["STEVE_DLOOP_LOG"]=str((dest/"loop.jsonl").resolve())
                if smoke or args.ids:env["STEVE_DLOOP_AUDIT"]="1"
    if args.model == "qwen3_14b":
        env["STEVE_DS7"]="1"
    # All generation seeds are fixed before launch. No request shares cached prefixes.
    argv += ["--random-seed", str(args.seed), "--disable-radix-cache"]
    # Do not inherit opt-in modes or model overrides from the calling terminal.
    for k in list(os.environ):
        if k.startswith("TINYML_") or k.startswith("STEVE_"):
            os.environ.pop(k)
    if args.temp and cfg.hier_mode != "off":
        env["STEVE_T1"] = "1"
        if getattr(args,"route",False):
            env["STEVE_ROUTE"] = "1"
        if getattr(args,"full_draft",False):
            env["STEVE_FULL_DRAFT"] = "1"
        if getattr(args,"adaptive",False):
            env["STEVE_ADAPTIVE"] = "1"
        if getattr(args,"shortcut",False):
            env["STEVE_SHORTCUT"] = "1"
        if getattr(args,"prefix_bound",None) is not None:
            env["STEVE_PREFIX_BOUND"] = str(args.prefix_bound)
        if args.budget is not None:
            env["STEVE_REQUEST_BUDGET"] = str(args.budget)
        if getattr(args,"standard_filter",False):
            env["STEVE_STANDARD_PRESET"] = key
        elif args.temp == 0.6:
            env["STEVE_QWEN_SAMPLE"] = "1"
        if args.stock:
            env["STEVE_NATIVE"] = "1"
        if smoke:
            env["STEVE_CHECK"] = "1"
    if args.screen:
        assert is_hier and not args.temp and not args.teacher
        env["STEVE_SCREEN"] = "1"
    if args.teacher:
        env["STEVE_TEACHER"] = str((dest / "forced.jsonl").resolve())
        if getattr(args,"duplex",False):
            env["STEVE_DUPLEX"]="replica" if args.native else "slack"
        if getattr(args,"marginal",False):
            env["STEVE_MARGINAL"]="1"
            if smoke:env["STEVE_CHECK"]="1"
        if getattr(args,"score_replay",False):
            env["STEVE_SCORE_REPLAY"] = "1"
        if args.kl:
            env["STEVE_KL"] = "1"
        if getattr(args, "minimum_kl", False):
            env["STEVE_MINIMUM_KL"] = "1"
        if args.native:
            assert is_hier
            env["TINYML_HIER_PREFILL_COMPONENTS"] = "replica-replica"
    if args.teacher or args.screen or (smoke and args.temp and
            (is_hier or args.budget is not None or getattr(args,"full_draft",False)
             or getattr(args,"prefix_bound",None) is not None)):
        env["STEVE_DIAGNOSTICS"] = str((dest / "diagnostics.jsonl").resolve())
    return argv, env, role, cfg


def sampling(x, eos, temp, profile=None):
    prm = fill_request(tuple(x["input_ids"]), x["cap"], eos)["sampling_params"]
    if profile:
        from tinyml_sglang.presets import PROFILES
        expected, cutoff, k = PROFILES[profile]
        assert temp==expected
        prm.update(temperature=temp, top_k=k or -1, top_p=cutoff, min_p=0.0, repetition_penalty=1.0)
    elif temp == 0.6:
        prm.update(temperature=0.6, top_k=20, top_p=0.95, min_p=0.0, repetition_penalty=1.0)
    elif temp == 1:
        prm.update(temperature=1.0, top_k=-1, top_p=1.0, min_p=0.0, repetition_penalty=1.0)
    elif temp != 0:
        raise ValueError("invalid temperature")
    return prm


def run(args):
    assert __debug__
    items, eos, lock = selection(args)
    llama = args.model == "llama31_8b"
    assert lock["model"] == "Qwen/Qwen3-8B"  # locked source of token IDs, same verified Qwen3 vocabulary for all sizes
    argv, env, role, cfg = configure(args, not args.dry)
    if args.dry:
        print(
            "DRY",
            args.arm,
            args.panel,
            len(items),
            "temperature",
            args.temp,
            role,
            {k: v for k, v in env.items() if k.startswith("STEVE_") or "MODE" in k},
        )
        return
    dest = args.out
    dest.mkdir(exist_ok=False, parents=True)
    begin = time.time()
    os.environ.update(env)
    gpu = gpu_info()
    watch = Vram()
    if args.teacher:
        write(dest / "forced.jsonl", [dict(rid=x["rid"], token_ids=x["token_ids"]) for x in items])
    info = dict(
        args=vars(args),
        argv=argv,
        role=role,
        env=env,
        start=begin,
        gpu=gpu,
        engine_versions={
            p: metadata.version(p)
            for p in (
                "sglang",
                "torch",
                "transformers",
                "compressed-tensors",
                "flashinfer-python",
                "sglang-kernel",
            )
        },
        inputs=lock,
        expected=len(items),
        eos=sorted(eos),
        python=platform.python_version(),
        pod=os.getenv("RUNPOD_POD_ID", "local"),
        git=os.getenv("CODE_VERSION", "unknown"),
        teacher_sha256=digest(args.teacher) if args.teacher else None,
    )
    dump(dest / "configuration.json", info)
    import sglang
    from sglang.srt.server_args import prepare_server_args

    options = prepare_server_args(argv)
    assert options.max_running_requests == 1
    engine = sglang.Engine(server_args=options)
    # A separate request coin stream. Warmup and diagnostic calls exercise both
    # paths; the measured panel starts at the first independent Bernoulli draw.
    coin=random.Random(70020261223+args.seed)
    route_index=0

    def one(x):
        nonlocal route_index
        prm = sampling(x, eos, args.temp, args.model if args.standard_filter else None)
        start = time.perf_counter()
        if args.route:
            if x["rid"].startswith("warmup"):
                exact_route=x["rid"]=="warmup0"
            else:
                exact_route=(route_index%2==0 if args.panel=="smoke" or args.ids
                             else coin.random()<math.exp(-2.))
                route_index+=1
                # Last nibble communicates only the chosen branch to the
                # verifier. No access to prompt contents or model scores.
                x=dict(x,rid=x["rid"][:-1]+("e" if exact_route else "f"))
        y = engine.generate(input_ids=[x["input_ids"]], sampling_params=[prm], rid=[x["rid"]])
        elapsed = time.perf_counter() - start
        if isinstance(y, list):
            assert len(y) == 1
            y = y[0]
        assert y["meta_info"]["id"] == x["rid"]
        ans = parse_fill(y, eos)
        tokens = list(ans.tokens)
        if not 0 < len(tokens) <= x["cap"] or any(t in eos for t in tokens[:-1]):
            raise ValueError(f"bad stopping {x['rid']} {len(tokens)}")
        if len(tokens) != x["cap"] and tokens[-1] not in eos:
            raise ValueError("missing stop token")
        assert all(0 <= t < (128256 if llama else 151936) for t in tokens)
        if args.teacher:
            assert tokens == x["token_ids"], ("teacher mismatch", x["prompt_id"])
        if ans.cached_tokens not in (None, 0):
            raise ValueError("Unexpected prompt cache hit")
        return dict(
            prompt_id=x["prompt_id"],
            dataset=x["dataset"],
            rid=x["rid"],
            arm=args.arm,
            seed=args.seed,
            **({"exact_route":exact_route} if args.route else {}),
            temperature=args.temp,
            **({"top_k":prm["top_k"], "top_p":prm["top_p"]} if args.standard_filter else {}),
            prompt_tokens=len(x["input_ids"]),
            cap=x["cap"],
            token_ids=tokens,
            n=len(tokens),
            cap_hit=tokens[-1] not in eos,
            ended=tokens[-1] in eos,
            checks=ans.rounds,
            proposed=ans.proposed,
            reported_correct=ans.accepted,
            seconds=elapsed if not (args.teacher or args.screen) else None,
            cached=ans.cached_tokens,
            level=x.get("level"),
        )

    try:
        resolved = engine.get_server_info()
        dump(
            dest / "resolved.json",
            {
                k: resolved.get(k)
                for k in (
                    "model_path",
                    "speculative_algorithm",
                    "quantization",
                    "speculative_draft_model_quantization",
                    "attention_backend",
                    "kv_cache_dtype",
                    "disable_overlap_schedule",
                    "disable_radix_cache",
                    "context_length",
                    "max_total_num_tokens",
                    "random_seed",
                    "version",
                )
            },
        )
        watch.state = "warmup"
        if not args.teacher:
            smoke = read(args.inputs / "smoke.jsonl")
            for j, x in enumerate((smoke[0], smoke[3])):
                one(dict(x, rid="warmup" + str(j)))
            engine.flush_cache()
        watch.state = "decode"
        total = 0
        with (dest / "records.jsonl").open("x", buffering=1) as f:
            for j, x in enumerate(items, 1):
                r = one(x)
                total += r["n"]
                f.write(json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n")
                if j <= 5 or j % 10 == 0 or j == len(items) or args.panel == "math500":
                    print(
                        "RESULT",
                        args.panel,
                        args.arm,
                        j,
                        len(items),
                        r["prompt_id"],
                        "tokens",
                        r["n"],
                        "checks",
                        r["checks"],
                        "cap",
                        int(r["cap_hit"]),
                        "elapsed",
                        round(time.time() - begin, 2),
                        "total_tokens",
                        total,
                        flush=True,
                    )
        memory = watch.finish()
    finally:
        engine.shutdown()
    dump(
        dest / "complete.json",
        dict(
            gpu=gpu,
            seconds=time.time() - begin,
            tokens=total,
            records_sha256=digest(dest / "records.jsonl"),
            n=len(items),
            memory=memory,
        ),
    )
    print("FINISHED ARM", args.arm, flush=True)


def arguments(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=Path, default=Path("acl-inputs"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--panel", choices=("smoke", "standard", "math500", "hpilot", "heldout", "loopcal"), required=True)
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--temp", type=float, choices=(0, 0.6, 0.7, 1), required=True)
    ap.add_argument("--standard-filter", action="store_true")
    ap.add_argument("--seed", type=int, default=17)
    ap.add_argument("--parts")
    ap.add_argument("--model", choices=("qwen3_8b","qwen3_4b","qwen3_14b","qwen3_32b"), default="qwen3_8b")
    ap.add_argument("--draft4", action="store_true")
    ap.add_argument("--budget", type=float)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ids", type=Path)
    ap.add_argument("--teacher", type=Path)
    ap.add_argument("--short-buffer", action="store_true")
    ap.add_argument("--full-draft", action="store_true")
    ap.add_argument("--route", action="store_true")
    ap.add_argument("--adaptive", action="store_true")
    ap.add_argument("--shortcut", action="store_true")
    ap.add_argument("--prefix-bound", type=float)
    ap.add_argument("--score-replay", action="store_true")
    ap.add_argument("--marginal", action="store_true")
    ap.add_argument("--duplex", action="store_true")
    ap.add_argument("--minimum-kl", action="store_true")
    for flag in ("screen", "dry", "kl", "native", "long", "allow-subset", "stock"):
        ap.add_argument("--" + flag, action="store_true")
    ap.add_argument("--int8-final", action="store_true")
    ap.add_argument("--loop-gate",type=float,choices=(-0.25,-0.5,-0.75,-1.,-2.,-4.,1.,0.,-1000.))
    ap.add_argument("--no-loop-log", action="store_true")
    a = ap.parse_args(argv)
    if a.no_loop_log and (a.loop_gate is None or a.loop_gate > 0):
        ap.error("--no-loop-log requires an active DLoop gate")
    if a.loop_gate is not None and not (a.arm=="direct_d0" and a.model=="qwen3_8b" and not a.temp and not a.draft4 and not a.teacher):
        ap.error("DLoop supports greedy Qwen direct_d0")
    if a.int8_final and not (a.model=="qwen3_8b" and a.panel in ("smoke","standard")
            and ((a.arm=="replica_dflash" and (a.temp==0 or a.stock)) or
                 (a.arm=="hier_d1" and a.teacher and a.kl and a.native))):
        ap.error("INT8 final requires a standalone verifier or native teacher diagnostics")
    if a.minimum_kl and not (a.kl and a.teacher and a.arm == "hier_d1" and a.temp == 0
                             and not (a.native or a.score_replay or a.duplex or a.marginal or a.screen)):
        ap.error("minimum KL requires a shared-prefill hierarchical teacher replay")
    if a.route and (a.arm not in ("hier_d1","direct_d1") or a.temp!=1 or a.standard_filter
                    or a.stock or a.draft4 or a.short_buffer or a.budget is not None
                    or a.adaptive or a.shortcut or a.prefix_bound is not None
                    or a.screen or a.teacher or a.long or a.panel=="math500"):
        ap.error("routing requires a full-vocabulary one-nat decoder")
    if a.draft4 and not a.arm.startswith("direct"):
        ap.error("INT4 control requires a direct arm")
    if a.standard_filter:
        from tinyml_sglang.presets import PROFILES
        if (a.temp!=PROFILES[a.model][0] or a.panel=="math500" or a.long or a.teacher or a.screen
                or a.draft4 or a.arm not in ("bf16","direct_d0","direct_d1","hier_d1","replica_dflash")):
            ap.error("invalid filtered Standard control")
    elif a.temp == .7:
        ap.error("T=0.7 requires --standard-filter")
    if a.model == "llama31_8b" and (a.long or a.panel == "math500" or (a.temp == 0.6 and not a.standard_filter)):
        ap.error("Llama pilot uses the standard non-thinking panel")
    if a.budget is not None and not (0 <= a.budget < 1000 and a.temp == 1
            and a.arm in ("direct_d1","hier_d1") and not a.stock):
        ap.error("budget control requires full-vocabulary d1 sampling")
    if a.full_draft and (a.arm not in ("direct_d0","direct_d1","hier_d0","hier_d1") or a.temp!=1
                         or (a.arm.startswith("hier") and a.budget is not None)
                         or a.stock or a.teacher or a.long or a.panel=="math500"):
        ap.error("full-draft requires a custom temperature-one arm without an inner budget")
    if a.prefix_bound is not None and not (1.000002<a.prefix_bound<=20. and a.temp==1
            and a.arm in ("direct_d1","hier_d1") and a.budget is None and not a.full_draft):
        ap.error("prefix bound requires full-vocabulary one-nat relaxation")
    if a.score_replay and (not a.teacher or not a.kl or a.native):
        ap.error("scoring requires a shared-prefill teacher run")
    if a.marginal and not (a.teacher and a.temp==0 and a.kl and a.arm=="direct_d1" and not
            (a.native or a.stock or a.draft4 or a.score_replay or a.long or a.screen or a.panel=="math500")):
        ap.error("marginal replay requires a separate direct_d1 Standard teacher run")
    if a.duplex and not (a.teacher and a.temp==0 and a.kl and a.arm in ("hier_d1","direct_d1")
            and not (a.draft4 or a.score_replay or a.marginal or a.screen or a.panel=="math500" or a.long)
            and (not a.native or a.arm=="hier_d1")):
        ap.error("duplex replay requires untruncated one-nat or native reference runs")
    if a.adaptive and (a.arm!="hier_d1" or (a.budget is None and a.prefix_bound is None) or a.short_buffer or a.long):
        ap.error("adaptive requires a 64-token budgeted hierarchy")
    if a.shortcut and a.budget is None:
        ap.error("the exact shortcut requires a budget")
    if a.short_buffer and (a.panel=="math500" or a.temp!=1 or a.long or
            not (a.arm=="hier_d0" or (a.arm=="hier_d1" and a.budget is not None))):
        ap.error("short-buffer requires exact or budgeted temperature-one decoding")
    if a.standard_filter:
        pass
    elif a.temp == 0.6:
        if a.panel != "math500" and not (a.panel == "smoke" and a.long):
            ap.error("Qwen sampling is a separate long-reasoning control")
    else:
        a.temp = int(a.temp)
    if (a.kl or a.native or a.allow_subset) and not a.teacher:
        ap.error("teacher replay needs teacher tokens")
    if a.teacher and a.arm.startswith("direct") and not a.kl:
        ap.error("use direct diagnostic only for KL")
    if a.stock and not (a.temp and a.arm in ("direct_d0", "replica_dflash")):
        ap.error("native sampling needs an exact direct or 4-bit arm")
    return a


if __name__ == "__main__":
    run(arguments())
