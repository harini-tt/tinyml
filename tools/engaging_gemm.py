"""Measure the actual pre-Blackwell NVFP4 Marlin and BF16 MLP projections at decode widths."""
import argparse
from itertools import cycle
import json
import os
from pathlib import Path
from statistics import median

import torch
from steve.utils import write_json
from sglang_engine.gemm_bench import SHAPES, timed


def prepare_weight(n, k, packed):
    from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_nvfp4_layer_for_marlin
    layer = torch.nn.Module()
    layer.input_size_per_partition, layer.output_size_per_partition = k, n
    layer.params_dtype = torch.bfloat16
    layer.weight = torch.nn.Parameter(packed, requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(
        torch.ones((n, k // 16), device="cuda").to(torch.float8_e4m3fn), requires_grad=False)
    layer.weight_global_scale = torch.nn.Parameter(torch.ones(1, device="cuda"), requires_grad=False)
    prepare_nvfp4_layer_for_marlin(layer)
    return layer


def marlin(x, layer):
    from sglang.srt.layers.quantization.marlin_utils_fp4 import apply_fp4_marlin_linear
    return apply_fp4_marlin_linear(x, layer.weight, layer.weight_scale, layer.weight_global_scale,
                                   layer.workspace, layer.output_size_per_partition, layer.input_size_per_partition)


def smoke():
    packed = torch.randint(0, 256, (256, 128), dtype=torch.uint8, device="cuda")
    fp4 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], device="cuda")
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(1)
    dense = fp4[codes.long()]
    q = prepare_weight(256, 256, packed)
    errors = {}
    for m in (1, 16, 48, 64):
        x = torch.randn(m, 256, dtype=torch.bfloat16, device="cuda")
        reference = x.float() @ dense.T
        normalized_rms = ((marlin(x, q).float() - reference).norm() / reference.norm()).item()
        if not normalized_rms < .01:
            raise ValueError(f"Marlin numerical control failed for {m} rows: relative RMS {normalized_rms}")
        errors[m] = normalized_rms
    return errors


def benchmark(n, k):
    # Cycle eight separately allocated projections. Even the smallest compressed working
    # set in this experiment exceeds 200 MB, so replay cannot serve a weight from L2.
    count = 8
    dense = [torch.randn(n, k, device="cuda", dtype=torch.bfloat16) for _ in range(count)]
    quant = [prepare_weight(n, k, torch.randint(0, 256, (n, k // 2), device="cuda", dtype=torch.uint8))
             for _ in range(count)]
    rows = []
    for m in (1, 16, 48, 64):
        x = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
        bf_iter, quant_iter = cycle(dense), cycle(quant)
        methods = {"bf16":lambda: torch.nn.functional.linear(x, next(bf_iter)),
                   "marlin":lambda: marlin(x, next(quant_iter))}
        raw = {name:[] for name in methods}
        for repeat in range(6):
            names = list(methods)
            for name in (names if repeat % 2 == 0 else reversed(names)):
                raw[name].append(timed(torch, methods[name], iterations=320) * 1000)
        med = {name:median(values) for name, values in raw.items()}
        rows.append(dict(m=m, n=n, k=k, raw_ms=raw, median_ms=med, bf16_over_marlin=med["bf16"]/med["marlin"]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not os.environ.get("SLURM_JOB_ID") or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one assigned GPU")
    torch.manual_seed(42)
    with torch.inference_mode():
        prop = torch.cuda.get_device_properties(0)
        report = dict(job=os.environ["SLURM_JOB_ID"], gpu=prop.name, uuid=str(prop.uuid),
                      sm=[prop.major,prop.minor], torch=str(torch.__version__), cuda=torch.version.cuda,
                      smoke_relative_rms=smoke(), rows=[])
        for shape, n, k in SHAPES["qwen3_8b"]:
            report["rows"].extend(dict(layer=shape, **row) for row in benchmark(n, k))
            print(json.dumps(report["rows"][-4:]), flush=True)
    write_json(args.output, report)


if __name__ == "__main__":
    main()
