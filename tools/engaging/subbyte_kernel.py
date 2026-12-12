"""Time truly packed 1- and 2-bit DFlash MLPs against their deployed INT4 Marlin control."""

import argparse
from itertools import cycle
import json
import os
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl
from safetensors import safe_open

from steve.utils import write_json
from steve.quant import Packed, pack, unpack
from sglang_engine.gemm_bench import timed
from tools.engaging_bench import digest

TILES = ((32, 64, 1), (32, 128, 4), (64, 64, 4), (64, 128, 8))
M = 16
ROTATIONS = 16
LAYERS = {
    "fused_gate_up": ("layers.0.mlp.gate_proj", "layers.0.mlp.up_proj"),
    "down": ("layers.0.mlp.down_proj",),
}


@triton.jit
def _mul(
    X,
    Codes,
    Scale,
    Global,
    Out,
    N: tl.constexpr,
    K: tl.constexpr,
    BITS: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    SPLITS: tl.constexpr,
):
    m = tl.arange(0, 16)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    start = tl.program_id(1) * (K // SPLITS)
    k = start + tl.arange(0, BK)
    acc = tl.full((16, BN), 0, tl.float32)
    scale2 = tl.load(Global)
    for _ in range(K // (SPLITS * BK)):
        x = tl.load(X + m[:, None] * K + k[None, :])
        raw = tl.load(
            Codes + n[:, None] * (K // (8 // BITS)) + k[None, :] // (8 // BITS)
        ).to(tl.int32)
        code = (raw >> ((k[None, :] % (8 // BITS)) * BITS)) & ((1 << BITS) - 1)
        level = (2 * code - ((1 << BITS) - 1)).to(tl.float32)
        fp = tl.load(Scale + n[:, None] * (K // 16) + k[None, :] // 16).to(tl.int32)
        # Nonnegative E4M3 scales, including zero and subnormals, work on pre-FP8 GPUs.
        mantissa = fp & 7
        normal = (((fp // 8 + 120) << 23) | (mantissa << 20)).to(
            tl.float32, bitcast=True
        )
        scale = tl.where(fp < 8, fp.to(tl.float32) * (2.0**-9), normal)
        w = (level * scale * scale2).to(tl.bfloat16)
        acc = tl.dot(x, tl.trans(w), acc)
        k += BK
    tl.store(Out + tl.program_id(1) * 16 * N + m[:, None] * N + n[None, :], acc)


@triton.jit
def _reduce(
    Partial, Out, TOTAL: tl.constexpr, SPLITS: tl.constexpr, BLOCK: tl.constexpr
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    s = tl.arange(0, SPLITS)
    values = tl.load(
        Partial + s[:, None] * TOTAL + i[None, :], mask=i[None, :] < TOTAL, other=0.0
    )
    tl.store(Out + i, tl.sum(values, axis=0), mask=i < TOTAL)


def packed_project(x, p, tile):
    n, k = p.shape
    bn, bk, splits = tile
    if x.shape != (M, k) or p.scheme.bits not in (1, 2) or k % (bk * splits) or n % bn:
        raise ValueError("Unsupported packed matrix shape")
    y = torch.empty((M, n), dtype=x.dtype, device=x.device)
    temp = (
        y
        if splits == 1
        else torch.empty((splits, M, n), dtype=torch.float32, device=x.device)
    )
    _mul[(n // bn, splits)](
        x,
        p.codes,
        p.scale.view(torch.uint8),
        p.scale2,
        temp,
        n,
        k,
        p.scheme.bits,
        bn,
        bk,
        splits,
        num_warps=4,
    )
    if splits > 1:
        _reduce[(triton.cdiv(M * n, 256),)](temp, y, M * n, splits, 256)
    return y


def marlin_setup(raw, scales, k, n):
    from sglang.kernels.ops.quantization.gptq_marlin_repack import gptq_marlin_repack
    from sglang.srt.layers.quantization.marlin_utils import (
        apply_gptq_marlin_linear,
        marlin_make_workspace,
        marlin_permute_scales,
    )
    from sglang.srt.layers.quantization.utils import get_scalar_types

    empty = torch.empty(0, dtype=torch.int32, device=raw.device)
    packed = gptq_marlin_repack(
        b_q_weight=raw.T.contiguous(), perm=empty, size_k=k, size_n=n, num_bits=4
    )
    scale = marlin_permute_scales(scales.T.contiguous(), k, n, 128)
    workspace = marlin_make_workspace(raw.device)
    _, types = get_scalar_types()

    def call(x):
        return apply_gptq_marlin_linear(
            x, packed, scale, empty, empty, empty, workspace, types.uint4b8, n, k, True
        )

    return call


def dequant4(raw, scales):
    shift = 4 * torch.arange(8, device=raw.device)
    values = ((raw.to(torch.int64)[:, :, None] >> shift) & 15).flatten(1).float() - 8
    return (values * scales.float().repeat_interleave(128, dim=1)).bfloat16()


def error(y, ref):
    rel = float((y.float() - ref).norm() / ref.norm())
    if not rel < 0.012:
        raise ValueError(f"Independent dequantized output mismatch: {rel}")
    return rel


def sliced(p, rows):
    return Packed(
        p.scheme,
        (len(rows), p.shape[1]),
        p.dtype,
        p.codes[rows].contiguous(),
        p.scale.view(torch.uint8)[rows].contiguous().view(p.scale.dtype),
        p.scale2,
    )


def smoke():
    # Exercise all tiles and subnormal, zero and varying normal group scales.
    w = torch.randn(256, 1024, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(M, 1024, device="cuda", dtype=torch.bfloat16)
    verified = {}
    for bits in (1, 2):
        p = pack(w, "int" + str(bits))
        codes = torch.arange(256 * 64, device="cuda").reshape(256, 64) % 125
        p = Packed(
            p.scheme,
            p.shape,
            p.dtype,
            p.codes,
            codes.to(torch.uint8).view(torch.float8_e4m3fn),
            torch.tensor(0.125, device="cuda"),
        )
        ref = x.float() @ unpack(p).float().T
        verified[str(bits)] = [error(packed_project(x, p, t), ref) for t in TILES]
    q = torch.randint(-(2**31), 2**31 - 1, (256, 128), dtype=torch.int32, device="cuda")
    scale = torch.rand(256, 8, device="cuda", dtype=torch.bfloat16)
    verified["marlin"] = error(
        marlin_setup(q, scale, 1024, 256)(x), x.float() @ dequant4(q, scale).float().T
    )
    return verified


def bank_call(functions, x):
    iterator = cycle(functions)
    return lambda: next(iterator)(x)


def benchmark(source, compressed, names):
    dense = (
        torch.cat([source.get_tensor(m + ".weight") for m in names]).cuda().contiguous()
    )
    n, k = dense.shape
    x = torch.randn(M, k, dtype=torch.bfloat16, device="cuda")
    ids = torch.linspace(0, n - 1, 64, device="cuda").round().long()
    q = (
        torch.cat([compressed.get_tensor(m + ".weight_packed") for m in names])
        .cuda()
        .contiguous()
    )
    scales = (
        torch.cat([compressed.get_tensor(m + ".weight_scale") for m in names])
        .cuda()
        .contiguous()
    )
    if q.shape != (n, k // 8) or scales.shape != (n, k // 128):
        raise ValueError("Unmatched INT4 checkpoint")
    marlins = [marlin_setup(q, scales, k, n) for _ in range(ROTATIONS)]
    controls = {
        "int4": error(
            marlins[0](x)[:, ids], x.float() @ dequant4(q[ids], scales[ids]).float().T
        )
    }
    arms = {"int4": bank_call(marlins, x)}
    tiles = {}
    working = {}
    for bits in (1, 2):
        p = pack(dense, "int" + str(bits))
        ps = [p] + [
            Packed(
                p.scheme,
                p.shape,
                p.dtype,
                p.codes.clone(),
                p.scale.clone(),
                p.scale2.clone(),
            )
            for _ in range(ROTATIONS - 1)
        ]
        if len({a.codes.data_ptr() for a in ps}) != ROTATIONS:
            raise ValueError("Repeated single matrix")
        ref = x.float() @ unpack(sliced(p, ids)).float().T
        controls[str(bits)] = [
            error(packed_project(x, p, t)[:, ids], ref) for t in TILES
        ]

        def run_with(tile):
            return bank_call(
                [lambda x, pv=pv: packed_project(x, pv, tile) for pv in ps], x
            )

        choices = {tile: 1000 * timed(torch, run_with(tile), 96) for tile in TILES}
        fastest = min(choices, key=choices.get)
        tiles["int" + str(bits)] = dict(
            chosen=list(fastest),
            candidates=[dict(tile=list(t), ms=v) for t, v in choices.items()],
        )
        arms["int" + str(bits)] = run_with(fastest)
        working["int" + str(bits)] = ROTATIONS * p.nbytes
    raw = {name: [] for name in arms}
    order = list(arms)
    for rep in range(6):
        seq = order[rep % 3 :] + order[: rep % 3]
        for name in seq if rep < 3 else seq[::-1]:
            raw[name].append(1000 * timed(torch, arms[name], 192))
    return dict(
        n=n,
        k=k,
        rows=M,
        distinct_weights=ROTATIONS,
        packed_working_set_bytes=working,
        relative_rms=controls,
        tiles=tiles,
        raw_ms=raw,
        median_ms={name: median(v) for name, v in raw.items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "compressed", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    a = parser.parse_args()
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA L40S":
        raise ValueError("Require one native L40S")
    torch.manual_seed(30483)
    torch.backends.cuda.matmul.allow_tf32 = False
    a.out.mkdir(parents=True)
    with torch.inference_mode():
        guard = smoke()
        write_json(a.out / "smoke.json", guard)
        book = json.loads((a.compressed.parent / "body-packed.json").read_text())[
            "variants"
        ]["int4"]
        if (
            digest(a.source) != book["source_sha256"]
            or digest(a.compressed / "model.safetensors")
            != book["shards"]["model.safetensors"]
        ):
            raise ValueError("Different learned-drafter weights")
        with (
            safe_open(a.source, framework="pt", device="cpu") as dense,
            safe_open(
                a.compressed / "model.safetensors", framework="pt", device="cpu"
            ) as compressed,
        ):
            results = {k: benchmark(dense, compressed, v) for k, v in LAYERS.items()}
    summed = {
        m: sum(r["median_ms"][m] for r in results.values())
        for m in ("int4", "int2", "int1")
    }
    promoted = [
        m
        for m in ("int2", "int1")
        if summed["int4"] / summed[m] >= 1.15
        and all(r["median_ms"][m] <= r["median_ms"]["int4"] for r in results.values())
    ]
    write_json(
        a.out / "kernel.json",
        dict(
            job=os.environ["SLURM_JOB_ID"],
            device=torch.cuda.get_device_name(),
            uuid=str(torch.cuda.get_device_properties(0).uuid),
            source=book["source_sha256"],
            marlin_weights=book["shards"],
            script=digest(Path(__file__)),
            triton=triton.__version__,
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            rows=results,
            sums_ms=summed,
            promoted=promoted,
        ),
    )


if __name__ == "__main__":
    main()
