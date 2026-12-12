"""Measure row-scaled INT8 Marlin against the actual BF16 Qwen3-8B vocabulary projection."""

import argparse
import os
from pathlib import Path
from statistics import median

import torch
from safetensors import safe_open

from steve.utils import write_json
from sglang_engine.gemm_bench import timed
from tools.engaging_bench import digest


def pack_rows(weight):
    """Encode four K-axis values per int32 in GPTQ input order with the UINT8 bias."""
    rows, columns = weight.shape
    packed = torch.empty((rows, columns // 4), device=weight.device, dtype=torch.int32)
    scales = torch.empty((rows,), device=weight.device, dtype=torch.bfloat16)
    for i in range(0, rows, 512):
        block = weight[i : i + 512].float()
        scale = (block.abs().amax(dim=1) / 127).to(torch.bfloat16)
        q = (block / scale.float()[:, None].clamp_min(1e-30)).round().clamp(-127, 127).int() + 128
        packed[i : i + len(block)] = q[:, 0::4] | q[:, 1::4] << 8 | q[:, 2::4] << 16 | q[:, 3::4] << 24
        scales[i : i + len(block)] = scale
    return packed, scales


def projection(weight):
    from sglang.kernels.ops.quantization.gptq_marlin_repack import gptq_marlin_repack
    from sglang.srt.layers.quantization.marlin_utils import (
        apply_gptq_marlin_linear,
        marlin_make_workspace,
        marlin_permute_scales,
    )
    from sglang.srt.layers.quantization.utils import get_scalar_types

    _, scalar_types = get_scalar_types()
    n, k = weight.shape
    packed, channel_scales = pack_rows(weight)
    empty = torch.empty(0, dtype=torch.int32, device=weight.device)
    q = gptq_marlin_repack(b_q_weight=packed.T.contiguous(), perm=empty, size_k=k, size_n=n, num_bits=8)
    scales = marlin_permute_scales(channel_scales.reshape(1, n), k, n, -1)
    workspace = marlin_make_workspace(weight.device)

    def apply(x):
        return apply_gptq_marlin_linear(
            x, q, scales, empty, empty, empty, workspace, scalar_types.uint8b128, n, k, True
        )

    return apply, channel_scales


def reference(weight, scale):
    s = scale.float()[:, None]
    return ((weight.float() / s.clamp_min(1e-30)).round().clamp(-127, 127) * s).to(weight.dtype)


def error(actual, expected):
    return ((actual.float() - expected.float()).norm() / expected.float().norm()).item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replica", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if torch.cuda.device_count() != 1 or not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Expected one allocated GPU")
    torch.manual_seed(42)
    with torch.inference_mode():
        fixture = torch.randn((512, 256), dtype=torch.bfloat16, device="cuda")
        fixture[0] = 0
        tiny, scale = projection(fixture)
        control = {}
        for m in (1, 16, 48, 64):
            x = torch.randn((m, 256), device="cuda", dtype=torch.bfloat16)
            control[m] = error(tiny(x), x @ reference(fixture, scale).T)
            if not control[m] < 0.01:
                raise ValueError(f"INT8 numerical control failed at {m} rows: {control[m]}")
        checkpoint = args.replica / "model.safetensors"
        with safe_open(checkpoint, framework="pt", device="cpu") as weights:
            W = weights.get_tensor("lm_head.weight").cuda()
        n, k = W.shape
        if (n, k) != (151936, 4096):
            raise ValueError("Expected the intact BF16 vocabulary projection")
        run_int8, scales = projection(W)
        indexes = torch.randperm(n, device="cuda")[:256]
        ref = reference(W[indexes], scales[indexes])
        results = []
        for m in (1, 16, 48, 64):
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            sampled_error = error(run_int8(x)[:, indexes], x @ ref.T)
            if not sampled_error < 0.012:
                raise ValueError(
                    f"Full-size sampled output disagrees with dequantized reference: {sampled_error}"
                )
            calls = {"bf16": lambda: torch.nn.functional.linear(x, W), "int8": lambda: run_int8(x)}
            raw = {name: [] for name in calls}
            for rep in range(6):
                for name in list(calls) if rep % 2 == 0 else reversed(calls):
                    raw[name].append(1000 * timed(torch, calls[name], iterations=192))
            med = {name: median(vals) for name, vals in raw.items()}
            results.append(
                dict(
                    rows=m,
                    sampled_relative_rms=sampled_error,
                    median_ms=med,
                    bf16_over_int8=med["bf16"] / med["int8"],
                    raw_ms=raw,
                )
            )
        prop = torch.cuda.get_device_properties(0)
        write_json(
            args.out,
            dict(
                job=os.environ["SLURM_JOB_ID"],
                gpu=prop.name,
                uuid=str(prop.uuid),
                torch=str(torch.__version__),
                cuda=torch.version.cuda,
                control_relative_rms=control,
                shape=[n, k],
                checkpoint_sha256=digest(checkpoint),
                script_sha256=digest(Path(__file__)),
                results=results,
            ),
        )


if __name__ == "__main__":
    main()
