"""Guard the physical FP8 middle format and the precision varied by the experiment."""

import json

import torch
from safetensors.torch import save_file
import pytest

from sglang_engine.prepare import replica_plan
from sglang_engine.support import kernel
from tools.engaging.middle_precision import fp8_layout
from tools.engaging.team_panel import arms


def test_fp8_middle_policy_and_plan(tmp_path):
    experiment = arms("middle-fp8")
    hierarchy = [a for a in experiment if a.hierarchical]
    assert len(experiment) == 11
    for delta, width in [(0, 48), (1, 64)]:
        assert {
            a.precision for a in hierarchy if (a.delta, a.width) == (delta, width)
        } == {
            "fp8",
            "nvfp4",
            "int4",
            "int8",
        }
    plan = replica_plan(
        {"target": "fixture"},
        "fixture",
        "fp8",
        tmp_path,
        calibration="q276.jsonl",
        algorithm="gptq",
    )
    assert plan.scheme == "FP8_CHANNEL_W8A16" and plan.calibration == "q276.jsonl"
    assert kernel("fp8").activations == kernel("int8").activations
    assert "re:.*lm_head" in plan.ignore


def test_fp8_layout_reads_physical_tensors(tmp_path):
    contents = {
        "num_hidden_layers": 1,
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "tie_word_embeddings": False,
        "quantization_config": {
            "format": "float-quantized",
            "config_groups": {
                "middle": {
                    "weights": {
                        "num_bits": 8,
                        "type": "float",
                        "strategy": "channel",
                        "symmetric": True,
                        "dynamic": False,
                    }
                }
            },
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(contents))
    tensors = {
        k: torch.ones(16, 8, dtype=torch.bfloat16)
        for k in ["lm_head.weight", "model.embed_tokens.weight"]
    }
    for suffix, shape in {
        "self_attn.q_proj": (8, 8),
        "self_attn.k_proj": (4, 8),
        "self_attn.v_proj": (4, 8),
        "self_attn.o_proj": (8, 8),
        "mlp.up_proj": (16, 8),
        "mlp.gate_proj": (16, 8),
        "mlp.down_proj": (8, 16),
    }.items():
        prefix = "model.layers.0." + suffix
        tensors[prefix + ".weight"] = torch.ones(shape).to(torch.float8_e4m3fn)
        tensors[prefix + ".weight_scale"] = torch.ones(shape[0], 1)
    output = tmp_path / "model.safetensors"
    save_file(tensors, output)
    assert fp8_layout(tmp_path)["projections"] == 7
    tensors["model.layers.0.self_attn.k_proj.weight_scale"] = torch.ones(1)
    save_file(tensors, output)
    with pytest.raises(ValueError, match="scales"):
        fp8_layout(tmp_path)


def test_round_timing_filters_warmup_and_requires_every_round():
    import importlib.util
    from pathlib import Path

    path = (
        Path(__file__).resolve().parents[1]
        / "experiments/engaging/a6000-replica-study/analyze_run.py"
    )
    spec = importlib.util.spec_from_file_location("precision_analysis", path)
    analysis = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analysis)
    cycle = dict(
        request="task",
        rounds=2,
        drafted=3,
        argmax_matches=[True, False, True],
        replica_round_ms=[1.0, 3.0],
        bf16_verify_ms=5.0,
    )
    totals = dict(outer_checks=1, proposed=3)
    events = [dict(cycle, request="warmup", replica_round_ms=[91.0, 99.0]), cycle]
    profile = analysis.precision_profile(events, {"task"}, totals, True)
    assert profile["bf16_argmax_agreement"] == pytest.approx(2 / 3)
    assert profile["replica_round"]["mean_ms"] == 2
    assert profile["bf16_verify"]["median_ms"] == 5
    cycle["replica_round_ms"].pop()
    with pytest.raises(ValueError, match="Missing measured"):
        analysis.precision_profile(events, {"task"}, totals, True)
