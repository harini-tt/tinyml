"""Screen the dynamic FP8 serving kernel against FP4 Marlin and BF16 on Hopper."""

import argparse
from itertools import cycle
import json
import os
from pathlib import Path
from statistics import median
import torch
from steve.utils import write_json
from sglang_engine.gemm_bench import SHAPES, timed
from tools.engaging_gemm import marlin, prepare_weight, smoke
from tools.engaging_bench import digest


def quant(w):
    scale = w.float().abs().amax(-1, keepdim=True).clamp_min(1e-12) / 448
    return (w.float() / scale).clamp(-448, 448).to(
        torch.float8_e4m3fn
    ).contiguous(), scale


def linear(x, weight):
    from sglang.srt.layers.quantization.fp8_utils import apply_fp8_linear

    q, s = weight
    return apply_fp8_linear(
        input=x,
        weight=q.t(),
        weight_scale=s,
        input_scale=None,
        use_per_token_if_dynamic=True,
        compressed_tensor_quant=True,
    )


def check():
    w = torch.randn(384, 512, device="cuda", dtype=torch.bfloat16)
    q, s = quant(w)
    errors = {}
    for n in (1, 15, 16, 48, 64):
        x = torch.randn(n, 512, device="cuda", dtype=torch.bfloat16)
        qx, sx = quant(x)
        truth = (qx.float() * sx) @ (q.float() * s).T
        actual = linear(x, (q, s))
        rms = float((actual.float() - truth).norm() / truth.norm())
        if not rms < 0.014:
            raise ValueError(f"Dynamic FP8 numerical control failed at {n}: {rms}")
        errors[n] = rms
    return errors


def suite(label, n, k):
    dense = [torch.randn(n, k, dtype=torch.bfloat16, device="cuda") for _ in range(8)]
    fp8 = [quant(w) for w in dense]
    fp4 = [
        prepare_weight(
            n, k, torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device="cuda")
        )
        for _ in range(8)
    ]
    records = []
    for b in (1, 15, 16, 48, 64):
        x = torch.randn(b, k, device="cuda", dtype=torch.bfloat16)
        d, f, e = cycle(dense), cycle(fp4), cycle(fp8)
        fn = {
            "bf16": lambda: torch.nn.functional.linear(x, next(d)),
            "marlin": lambda: marlin(x, next(f)),
            "fp8": lambda: linear(x, next(e)),
        }
        raw = {m: [] for m in fn}
        for rep in range(6):
            order = list(fn)[rep % 3 :] + list(fn)[: rep % 3]
            for m in order if rep < 3 else reversed(order):
                raw[m].append(1000 * timed(torch, fn[m], iterations=192))
        records.append(
            dict(
                layer=label,
                m=b,
                n=n,
                k=k,
                raw_ms=raw,
                median_ms={m: median(v) for m, v in raw.items()},
            )
        )
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    from sglang.srt.layers.quantization.fp8_utils import cutlass_fp8_supported

    if (
        torch.cuda.device_count() != 1
        or torch.cuda.get_device_capability() != (9, 0)
        or not cutlass_fp8_supported()
    ):
        raise ValueError("Expected one Hopper GPU with a supported FP8 backend")
    torch.manual_seed(3741)
    with torch.inference_mode():
        fp8 = check()
        fp4 = smoke()
        rows = []
        for label, n, k in SHAPES["qwen3_8b"]:
            rows += suite(label, n, k)
    working = [r["median_ms"] for r in rows if r["m"] == 16]
    ratio = sum(r["marlin"] for r in working) / sum(r["fp8"] for r in working)
    write_json(
        args.out,
        dict(
            job=os.environ["SLURM_JOB_ID"],
            gpu=torch.cuda.get_device_name(),
            uuid=str(torch.cuda.get_device_properties(0).uuid),
            methods=["BF16", "Marlin NVFP4 W4A16", "CUTLASS dynamic-token FP8 W8A8"],
            fp8_control=fp8,
            marlin_control=fp4,
            rows=rows,
            combined_marlin_over_fp8_at16=ratio,
            advance=ratio >= 1.15 and all(r["fp8"] <= r["marlin"] for r in working),
            script_sha256=digest(Path(__file__)),
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
        ),
    )
    print(json.dumps(dict(combined_marlin_over_fp8_at16=ratio)))


if __name__ == "__main__":
    main()
