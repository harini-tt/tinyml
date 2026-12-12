from pathlib import Path
import json

import pytest


def test_matched_hardware_bootstrap_uses_the_same_prompt_on_all_sides():
    from tools.engaging.hardware_interaction import PAIRS, paired_hardware

    prompts = [
        dict(prompt_id=key, dataset=group)
        for key, group in (("a", "math"), ("b", "code"), ("c", "math"))
    ]

    def device(scale):
        return {
            method: {
                p["prompt_id"]: dict(
                    dataset=p["dataset"],
                    latency_s=(i + 1) * (scale if method.startswith("dflash") else 1),
                    completion_tokens=i + 2,
                    token_ids=[i],
                )
                for i, p in enumerate(prompts)
            }
            for pair in PAIRS.values()
            for method in pair
        }

    metrics = paired_hardware(device(2), device(3), prompts, samples=200)
    for group in metrics.values():
        for policy in group.values():
            assert policy["completion_time_speedup"]["prompt_bootstrap_95"] == [1.5, 1.5]


def test_int8_variant_preserves_all_other_bytes_and_the_parent(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from safetensors.torch import load_file, save_file
    from tools.engaging.head_variant import convert

    parent = tmp_path / "parent"
    parent.mkdir()
    torch.manual_seed(32)
    weight = torch.randn(512, 128, dtype=torch.bfloat16)
    weight[0].zero_()
    decoder = torch.randn(16, 16)
    save_file(
        {"lm_head.weight": weight, "decoder.weight": decoder, "decoder.scale": torch.tensor(0.25)},
        parent / "model.safetensors",
        metadata={"format": "pt"},
    )
    config = {
        "quantization_config": {
            "format": "nvfp4-pack-quantized",
            "ignore": ["lm_head"],
            "config_groups": {},
        }
    }
    (parent / "config.json").write_text(json.dumps(config))
    out = tmp_path / "variant"
    convert(parent, out)
    assert json.loads((parent / "config.json").read_text()) == config
    assert json.loads((out / "head_variant.json").read_text())["unchanged_tensors"] == 2
    var = load_file(out / "model.safetensors")
    assert torch.equal(var["decoder.weight"], decoder)
    assert torch.equal(var["decoder.scale"], torch.tensor(0.25))
    q = var["lm_head.weight_packed"]
    codes = torch.stack([(q >> s) & 255 for s in (0, 8, 16, 24)], dim=-1).reshape_as(weight) - 128
    scales = var["lm_head.weight_scale"].float()
    expected = (weight.float() / scales.clamp_min(1e-30)).round().clamp(-127, 127)
    assert torch.equal(codes, expected)
    with pytest.raises(FileExistsError):
        convert(parent, out)


def test_calibration_additions_are_equal_size_and_preserve_the_base(monkeypatch):
    mix = pytest.importorskip("tools.engaging.calibration_mix")

    def row(pid):
        return {"prompt_id": pid, "prompt": pid}

    base = [row(f"base/{i}") for i in range(276)]
    extended = [
        *base,
        *[row(f"gsm8k/{i}") for i in range(512)],
        *[row(f"mbpp/{i}") for i in range(238, 494)],
    ]

    def read(path):
        return {"quantcal2": extended, "quantcal": base}.get(Path(path).stem, [])

    monkeypatch.setattr(mix, "read_jsonl", read)
    monkeypatch.setattr(mix, "digest", lambda p: Path(p).stem)
    _, result = mix.design(lambda p: range(1788 if p["prompt_id"] == "mbpp/493" else 10))
    panels = result["factors"]
    assert {k: len(v) for k, v in panels.items()} == {
        "q531-math": 531,
        "q531-code": 531,
        "q786-mixed": 786,
        "q1043": 1043,
    }
    assert all(ids[:276] == result["parent"] for ids in panels.values())
    assert set(panels["q531-math"][276:]).isdisjoint(panels["q531-code"][276:])
    assert set(panels["q786-mixed"]) == set(panels["q531-math"]) | set(panels["q531-code"])
    assert result["excluded"] == {"mbpp/493": 1788}


def test_mix_promotion_respects_speed_budget_and_domain_regressions():
    from tools.engaging.mix_pilot import choose

    def score(overall, math, code):
        return {
            "hier-exact": {
                k: {"completion_time_speedup": {"estimate": v}}
                for k, v in zip(("all", "gsm8k", "humaneval"), (overall, math, code))
            }
        }

    scores = {
        "small": score(1.05, 1.08, 0.98),
        "large": score(1.055, 1.08, 1),
        "regresses": score(1.2, 1.3, 0.85),
    }
    assert choose(scores, {"small": 531, "large": 1043, "regresses": 786}) == "small"
    assert choose({"small": score(1.025, 1.03, 1.02)}, {"small": 531}) is None


def test_suffix_overlap_aligns_after_correction_and_stops_at_first_difference():
    from tools.engaging.full_trace import suffix_overlap

    rows = [dict(prompt_id="p", request_ids=["r"], dataset="gsm8k",token_ids=[100,10,20,30,99,88])]
    cycles = [
        dict(request="r", draft_ids=[10,19,30,99,77], drafted=5, accepted=1, emitted=[10,20],
             rejected_token=19,second=True),
        dict(request="r", draft_ids=[30,99,88],drafted=3, accepted=3, emitted=[30,99,88]),
    ]
    got = suffix_overlap(rows,cycles)
    assert got["events"][0]["prefix_match"] == 2
    assert got["unique_matched_positions"] == 2
    assert got["fraction_of_visible_tokens"] == 2/6


def test_flag_attribution_distinguishes_a_correction_from_an_accepted_proposal():
    from tools.engaging.flag_trace import locate
    from tools.engaging.adjudicate import bound

    r = dict(prompt_id="task", token_ids=[4, 6, 7])
    c = dict(committed=2, drafted=3, accepted=1, emitted=[6, 7], rejected_token=9,
             argmax_matches=[True, False, True], stop_mismatches=[False, True, False],
             gaps=[0., 0.5, 0.], delta=1.)
    actual = locate(r, [c], dict(position=2), [4, 6, 7])
    assert actual["decision"] == "bf16_correction"
    assert actual["traced_token"] == 7 and actual["proposed_token"] == 9
    assert bound("hier-relaxed", 7, 9, {9}) == .25
    assert bound("hier-relaxed", 7, 8, {9}) == 1.25
    assert not locate(r, [c], dict(position=2), [4, 5, 7])["same_history"]


def test_nvfp4_head_packing_preserves_group_scales_and_nibble_order():
    torch = pytest.importorskip("torch")
    from tools.engaging.fp4_head import check_rows, pack, reconstruct

    seed = torch.Generator().manual_seed(3023)
    w = torch.randn(17, 64, generator=seed, dtype=torch.bfloat16)
    w[0].zero_()
    packed, scales, divisor = pack(w)
    assert packed.shape == (17, 32) and scales.shape == (17, 4)
    ids = torch.arange(len(w))
    reference = check_rows(w, packed, scales, divisor, ids)
    assert torch.equal(reconstruct(packed, scales, divisor), reference)
    assert reference[0].count_nonzero() == 0


def test_scheduler_controls_change_only_reserve_and_overlap(tmp_path, monkeypatch):
    from tools.engaging.scheduler_control import CONDITIONS, configure
    from sglang_engine.runtime import SGLangRuntime
    from sglang_engine import launch

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    reference=None
    for case,(disabled,length) in CONDITIONS.items():
        study,trial=configure("dflash","confirmation",case,"stock",tmp_path,"L40S",tmp_path)
        rt=SGLangRuntime(trial.experiment,study,check_checkpoints=False)
        spec=rt._server_spec("target_drafted",16)
        args=launch.argv(spec)
        assert ("--disable-overlap-schedule" in args)==disabled
        assert [args[i+1] for i,x in enumerate(args) if x=="--context-length"][-1]==str(length)
        assert study["max_seq_len"]==1024
        normalized=[x for i,x in enumerate(args) if x not in ("--context-length","--disable-overlap-schedule")
                    and not (i and args[i-1]=="--context-length")]
        if reference is None:reference=normalized
        assert normalized==reference
        rt.close()


def test_study_variants_replay_with_native_method_names(monkeypatch):
    from tools.engaging import variant_oracle

    calls = []

    def legacy_oracle(records, oracle, prompts):
        method, values = next(iter(records.items()))
        calls.append((method, values, oracle, prompts))
        return {method: len(values)}

    monkeypatch.setattr(variant_oracle, "oracle_check", legacy_oracle)
    rows = {"first": [1], "second": [2, 3], "third": [4]}
    methods = {"first": "hier-exact", "second": "dflash-relaxed", "third": "hier-exact"}
    assert variant_oracle.check_variants(rows, "engine", "tasks", methods) == {
        "first": 1, "second": 2, "third": 1,
    }
    assert calls == [(methods[key], values, "engine", "tasks") for key, values in rows.items()]


def test_only_adjudicated_evaluation_prompts_enter_trace():
    import pytest
    from tools.engaging.flag_trace import flagged_prompts

    rows = [dict(prompt_id=k, dataset=d, split="evaluation") for k, d in
            (("a", "gsm8k"), ("b", "humaneval"), ("c", "gsm8k"))]
    study = {"evaluation_per_dataset": 128}
    assert flagged_prompts(study, rows, {"a", "c"}) == [rows[0], rows[2]]
    assert study["evaluation_per_dataset"] == {"gsm8k": 2}
    with pytest.raises(ValueError, match="unknown"):
        flagged_prompts(study, rows, {"missing"})


def test_native_fp4_vocab_metadata_and_loaded_projection(monkeypatch):
    import sys
    from types import ModuleType, SimpleNamespace
    import torch
    from tools.engaging.fp4_head import pack, reconstruct
    from tinyml_sglang.fp4_vocab import prepare_vocab

    class ParallelLMHead:
        pass

    module = ModuleType("sglang.srt.layers.vocab_parallel_embedding")
    module.ParallelLMHead = ParallelLMHead
    monkeypatch.setitem(sys.modules, module.__name__, module)
    torch.manual_seed(22)
    weights = torch.randn(128, 64).bfloat16()
    layer = ParallelLMHead()
    layer.weight_packed, layer.weight_scale, layer.weight_global_scale = pack(weights)
    layer.output_size_per_partition, layer.input_size_per_partition = weights.shape
    layer.params_dtype = torch.bfloat16
    original_config = layer.quant_config = object()
    scheme = SimpleNamespace(group_size=16, apply_weights=lambda layer, x: x @ layer.dense.T)

    def native(scheme, layer):
        assert layer.quant_config is scheme
        layer.dense = reconstruct(layer.weight_packed, layer.weight_scale, layer.weight_global_scale)

    prepare_vocab(native, scheme, layer)
    assert layer.quant_config is original_config


def test_promoted_risk_arm_keeps_matched_scheduler(tmp_path, monkeypatch):
    import pytest
    from tools.engaging.scheduler_control import configure
    from tools.engaging_pilot import POLICIES

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    args = ("w8", tmp_path, "fixture", tmp_path)
    fixed, _ = configure("hier-exact", "confirmation", "matched", *args)
    risk, _ = configure("hier-exact", "confirmation", "matched-risk", *args)
    assert risk["sglang"]["extra_args"] == fixed["sglang"]["extra_args"]
    assert risk["sglang"]["extra_env"] == {
        **fixed["sglang"]["extra_env"], **POLICIES["cumulative-risk"],
    }
    with pytest.raises(ValueError, match="W8 exact hierarchy"):
        configure("dflash", "confirmation", "matched-risk", *args)


def test_prefill_arm_is_declared_in_server_options(monkeypatch, tmp_path):
    import os
    import pytest
    from tools.engaging_bench import configuration

    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    for arm, values in (("ordinary", ("0", "0")), ("seeded-checked", ("1", "1")), ("seeded", ("1", "0"))):
        monkeypatch.setenv("TINYML_PREFILL_STUDY_ARM", arm)
        study, _ = configuration("hier-exact", "smoke", tmp_path, "fixture", tmp_path)
        env = study["sglang"]["extra_env"]
        assert (env["TINYML_HIER_SHARED_PREFILL"], env["TINYML_HIER_CHECK_PREFILL_KV"]) == values
        assert "TINYML_HIER_SHARED_PREFILL" not in os.environ
        direct, _ = configuration("dflash", "smoke", tmp_path, "fixture", tmp_path)
        assert "TINYML_HIER_SHARED_PREFILL" not in direct["sglang"]["extra_env"]
    monkeypatch.setenv("TINYML_PREFILL_STUDY_ARM", "typo")
    with pytest.raises(ValueError, match="Unknown"):
        configuration("hier-exact", "smoke", tmp_path, "fixture", tmp_path)


def test_quantize_a_tied_output_leaves_inputs_intact(tmp_path):
    import json
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file, load_file
    from tools.engaging.head_variant import convert

    parent = tmp_path / "tied"
    parent.mkdir()
    embed = torch.arange(512 * 64, dtype=torch.float32).reshape(512,64).cos().bfloat16()
    save_file({"model.embed_tokens.weight":embed}, parent/"model.safetensors")
    cfg = dict(tie_word_embeddings=True, quantization_config=dict(
        format="nvfp4-pack-quantized", ignore=["lm_head"], config_groups={}))
    (parent/"config.json").write_text(json.dumps(cfg))
    out=tmp_path/"untied_output"
    convert(parent,out)
    actual=load_file(out/"model.safetensors")
    assert torch.equal(actual["model.embed_tokens.weight"], embed)
    assert "lm_head.weight_packed" in actual and "lm_head.weight" not in actual
    assert json.loads((out/"config.json").read_text())["tie_word_embeddings"] is False
    assert json.loads((parent/"config.json").read_text())==cfg


def test_backlog_promotion_requires_both_orders_and_first_qualifying_batch(monkeypatch):
    from tools.engaging import backlog
    from tools.engaging.backlog import ordered_tasks, smallest_w8_batch

    def manifest(phase):
        if phase == "confirmation":
            return [
                {"prompt_id": f"{d}/confirm-{i}", "dataset": d}
                for d in ("gsm8k", "mbpp")
                for i in range(128)
            ]
        return [
            {"prompt_id": f"{d}/timing-{i}", "dataset": d}
            for d in ("gsm8k", "humaneval")
            for i in range(16)
        ]

    monkeypatch.setattr(backlog, "panel", manifest)
    tasks = ordered_tasks(True)
    assert len({r["prompt_id"] for r in tasks}) == 64
    assert [r["dataset"] for r in tasks] == ["gsm8k", "mbpp"] * 32
    assert not {p["prompt_id"] for p in tasks} & {p["prompt_id"] for p in ordered_tasks()}
    rows = {"w8-early-hier": {"seconds": 12}, "w8-direct-2": {"seconds": 10},
            "w8-direct-4": {"seconds": 9}, "w8-direct-8": {"seconds": 8}}
    reverse = {**rows, "w8-direct-2": {"seconds": 11.5}}
    assert smallest_w8_batch({"forward": rows, "reverse": reverse}) == 4
    assert smallest_w8_batch({"forward": rows, "reverse": {k: {"seconds": 12} for k in rows}}) is None


def test_open_loop_arrival_lock_and_qualification(monkeypatch):
    from tools.engaging import arrival_load as load
    from tools.engaging import backlog
    from tools.engaging.backlog import ordered_tasks

    confirmation = [
        {"prompt_id": f"{d}/confirm-{i}", "dataset": d}
        for d in ("gsm8k", "mbpp")
        for i in range(128)
    ]
    monkeypatch.setattr(backlog, "panel", lambda phase: list(confirmation))
    monkeypatch.setattr(load, "panel", lambda phase: list(confirmation))
    a,b=load.arrivals(1),load.arrivals(2)
    assert len(a)==64 and a==sorted(a) and all(abs(x/2-y)<1e-10 for x,y in zip(a,b,strict=True))
    assert abs(a[-1]-63)<1e-9 and a[0]==0
    cohort=load.tasks()
    assert sum(r["dataset"]=="gsm8k" for r in cohort)==32 and len({r["prompt_id"] for r in cohort})==64
    assert not {r["prompt_id"] for r in cohort}&{r["prompt_id"] for r in ordered_tasks(True)}
    frame={"w8-hier":{"seconds":20},**{f"dflash-{b}":{"seconds":15} for b in (2,4,8)}}
    assert load.select({"forward":frame,"reverse":{**frame,"dflash-2":{"seconds":19}}})==4



def test_body_precision_transfer_matches_its_gate_and_cohort(monkeypatch):
    from tools.engaging import body_transfer

    def manifest(phase):
        if phase == "confirmation":
            return [{"prompt_id": "previous"}]
        return [{"prompt_id": f"{d}/{i}", "dataset": d} for d in ("gsm8k", "mbpp") for i in range(80)]

    monkeypatch.setattr(body_transfer, "panel", manifest)
    rows = body_transfer.cohort()
    assert [r["dataset"] for r in rows] == ["gsm8k", "mbpp"] * 64
    assert len({r["prompt_id"] for r in rows}) == 128
    monkeypatch.setattr(body_transfer, "panel", lambda phase: list(reversed(manifest(phase))))
    assert body_transfer.cohort() == rows

    gate = lambda r: {"all": {"completion_time_speedup": {"estimate": r}}}
    pairs = {"hier-exact-matched_vs_dflash-default": gate(1.10),
             "hier-relaxed-matched_vs_dflash-relaxed-default": gate(1.11)}
    scheduler = {"development": {"chosen": "default"}, "heldout": {"pairs": pairs}}
    assert body_transfer.qualifies(scheduler)
    pairs["hier-exact-matched_vs_dflash-default"] = gate(1.099)
    assert not body_transfer.qualifies(scheduler)


def test_cache_primer_sets_exact_common_prefix_and_matched_control():
    from tools.engaging.cache_lineage import priming_tokens, select_controls, treatments

    prefix = (3, 17, 42, 44, 42, 6)
    for hit in (2, 3, 4):
        short = priming_tokens(prefix, hit, 32)
        long = priming_tokens(prefix, hit, 512)
        assert short == long[:len(short)]
        assert short[:hit] == prefix[:hit] and short[hit] != prefix[hit]
        assert len(short) == hit + 32 and len(long) == hit + 512
    assert treatments([3, 3]) == [(0,0), (3,32), (3,512)]
    rows = [dict(prompt_id=pid, dataset=d, prompt_tokens=n) for pid,d,n in (
        ("a","math",12),("b","math",15),("c","math",14),("d","math",12),("e","code",12))]
    assert select_controls(["b","a"], rows) == {"a":"d","b":"c"}


def test_combined_prefill_selection_uses_within_policy_baseline():
    from tools.engaging.body_transfer import JOINT_ARMS, joint_selection
    def table(seconds):
        return [dict(prompt_id=ds, dataset=ds, status="ok", correct=None, latency_s=seconds, completion_tokens=20,
                     cap_hit=False, token_ids=[2]*20) for ds in ("gsm8k","humaneval")]
    tables={k:table(v) for k,v in zip(JOINT_ARMS,(1.,.98,1.2,1.04,.995),strict=True)}
    selection=joint_selection(tables)
    assert selection["hierarchy"]=="h4-seeded-fixed"
    tables["h4-fixed"]=table(1.)
    assert not joint_selection(tables)["advance"]


def test_burst_accounting_counts_overlap_and_rejects_stale_prefix():
    from tools.engaging.request_bursts import analyze
    pair=[dict(pair=0,arrival_s=t,dispatch_s=t,return_s=1.+t,cached_tokens=0,
               common_input=3,request_ids=[str(t)]) for t in (0.,.25)]
    assert analyze(pair,expected_pairs=1)["pairs_with_overlapping_requests"]==1
    pair[1]["cached_tokens"]=4
    with pytest.raises(ValueError):
        analyze(pair,expected_pairs=1)
