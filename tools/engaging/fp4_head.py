"""Encode and time a group-16 NVFP4 vocabulary matrix against the existing W8A16 projection."""

import argparse
import os
from pathlib import Path
from statistics import median
import torch

from steve.utils import write_json
from tools.engaging.head_precision import round_fp4
from tools.engaging.head_kernel import error


def multiplier(w):
    s = w.abs().amax().float() / (6 * 448)
    return torch.where(s > 0, s, torch.ones_like(s))


def pack(w):
    n, k = w.shape
    if k % 16:
        raise ValueError("NVFP4 groups require a width divisible by 16")
    s = multiplier(w)
    scales = torch.empty(n, k // 16, device=w.device, dtype=torch.float8_e4m3fn)
    packed = torch.empty(n, k // 2, device=w.device, dtype=torch.uint8)
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=w.device)
    mids = (levels[1:] + levels[:-1]) / 2
    for first in range(0, n, 512):
        z = w[first : first + 512].float().reshape(-1, k // 16, 16)
        local = (z.abs().amax(-1) / (6 * s)).clamp(max=448).to(torch.float8_e4m3fn)
        scales[first : first + len(z)] = local
        v = z / ((local.float() * s).unsqueeze(-1).clamp_min(1e-30))
        mag = v.abs().contiguous()
        lo = torch.bucketize(mag, mids)
        up = (lo < 7) & (lo % 2 == 1) & (mag == mids[lo.clamp(max=6)])
        code = ((lo + up.long()).to(torch.uint8) | ((v < 0).to(torch.uint8) << 3)).reshape(-1, k)
        packed[first : first + len(z)] = code[:, ::2] | (code[:, 1::2] << 4)
    # compressed-tensors persists a divisor. The native loader inverts it before Marlin preparation.
    return packed, scales, s.reciprocal().reshape(1)


def reconstruct(packed, scales, divisor):
    table = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], device=packed.device
    )
    nibble = torch.stack((packed & 15, packed >> 4), -1).reshape(len(packed), -1, 16)
    return (
        (table[nibble.long()] * scales.float().unsqueeze(-1) / divisor)
        .reshape(len(packed), -1)
        .to(torch.bfloat16)
    )


def reference(w, global_scale):
    z = w.float().reshape(len(w), -1, 16)
    local = (z.abs().amax(-1, keepdim=True) / (6 * global_scale)).clamp(max=448).to(
        torch.float8_e4m3fn
    ).float() * global_scale
    return (round_fp4(z / local.clamp_min(1e-30)) * local).reshape_as(w).to(w.dtype)


def check_rows(w, packed, scales, divisor, indexes):
    # Advanced indexing on float8 is unavailable on some torch CPU builds.
    local = scales.view(torch.uint8)[indexes].view(torch.float8_e4m3fn)
    reconstructed = reconstruct(packed[indexes], local, divisor)
    expected = reference(w[indexes], multiplier(w))
    if not torch.equal(reconstructed, expected):
        # Reciprocal roundoff at an FP8 boundary may move a BF16 value by one ULP.
        if not torch.allclose(reconstructed.float(), expected.float(), rtol=0.008, atol=0):
            raise ValueError("NVFP4 nibble/scale reference mismatch")
    return expected


def main():
    from safetensors import safe_open
    from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_nvfp4_layer_for_marlin
    from tools.engaging.head_kernel import projection
    from tools.engaging_bench import digest
    from tools.engaging_gemm import marlin
    from sglang_engine.gemm_bench import timed

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("parent", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    if torch.cuda.device_count() != 1 or not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Expected one allocated GPU")
    torch.manual_seed(42)
    checkpoint = args.parent / "model.safetensors"
    with torch.inference_mode():
        with safe_open(checkpoint, framework="pt", device="cpu") as f:
            w = f.get_tensor("lm_head.weight").cuda()
        n, k = w.shape
        if (n, k) != (151936, 4096):
            raise ValueError("Wrong vocabulary matrix")
        packed, scales, div = pack(w)
        idx = torch.randperm(n, device=w.device)[:256]
        expected = check_rows(w, packed, scales, div, idx)
        layer = torch.nn.Module()
        layer.params_dtype = w.dtype
        layer.input_size_per_partition, layer.output_size_per_partition = k, n
        for key, val in (
            ("weight", packed),
            ("weight_scale", scales),
            ("weight_global_scale", div.reciprocal()),
        ):
            layer.register_parameter(key, torch.nn.Parameter(val, requires_grad=False))
        prepare_nvfp4_layer_for_marlin(layer)
        run8, _ = projection(w)
        results = []
        for rows in (1, 15, 16, 48, 64):
            x = torch.randn(rows, k, dtype=w.dtype, device=w.device)
            rms = error(marlin(x, layer)[:, idx], x @ expected.T)
            if not rms < 0.012:
                raise ValueError(f"NVFP4 sampled Marlin output mismatch: {rms}")
            calls = {"bf16": lambda: x @ w.T, "w8": lambda: run8(x), "w4": lambda: marlin(x, layer)}
            times = {name: [] for name in calls}
            for rep in range(6):
                order = list(calls)
                order = order[rep % 3 :] + order[: rep % 3]
                for name in order if rep < 3 else reversed(order):
                    times[name].append(1000 * timed(torch, calls[name], iterations=192))
            med = {m: median(v) for m, v in times.items()}
            results.append(
                dict(rows=rows, rms=rms, median_ms=med, raw_ms=times, w8_over_w4=med["w8"] / med["w4"])
            )
        prop = torch.cuda.get_device_properties(0)
    write_json(
        args.out,
        dict(
            results=results,
            gpu=prop.name,
            uuid=str(prop.uuid),
            job=os.environ["SLURM_JOB_ID"],
            checkpoint_sha256=digest(checkpoint),
            script_sha256=digest(Path(__file__)),
        ),
    )


if __name__ == "__main__":
    main()
