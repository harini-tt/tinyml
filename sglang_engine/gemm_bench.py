"""Time one linear layer at decode shapes: BF16 against the two NVFP4 kernels.

A decode step reads every weight once, so its floor is (weight bytes) / (memory
bandwidth). This measures how close each matmul kernel gets to that floor for the
shapes the hierarchy uses: 1 row (a plain decode step), 16 rows (one drafted block
verified by the replica) and 64 rows (a buffer verified by BF16). Weights are random;
only speed is measured.

    python -m sglang_engine.gemm_bench --output runs/gemm_bench/b200.json

Kernels (the same calls SGLang's linear layers make):
  bf16              torch.nn.functional.linear on BF16 weights
  nvfp4_a16         flashinfer.mm_bf16_fp4: 4-bit weights, BF16 activations
  nvfp4_a16_folded  the same kernel on a re-laid-out weight (see fold_tall)
  nvfp4_a4          flashinfer.fp4_quantize + flashinfer.mm_fp4: 4-bit weights and activations
"""

import argparse
import json
import time
from pathlib import Path

# (name, out_features, in_features): the two MLP matmuls, which hold most of the weights.
SHAPES = {
    "qwen3_32b": [("mlp gate+up", 51200, 5120), ("mlp down", 5120, 25600)],
    "qwen3_8b": [("mlp gate+up", 24576, 4096), ("mlp down", 4096, 12288)],
}
ROWS = (1, 16, 64)


def fold_tall(packed, scales, parts: int):
    """Re-lay an [N, K] NVFP4 weight out as [N * parts, K / parts].

    mm_bf16_fp4 was measured at a time proportional to K (the input width) whatever N
    is: it reads the wide gate/up projection at about 5 TB/s but the tall down
    projection (K = 5 x N) at 1.7 TB/s. Column block c of the weight is moved to row
    block c, which turns the tall matrix into a wide one with the same bytes. The
    input is split the same way into `parts` rows per token, the kernel computes every
    row block against every column block, and only the matching pairs are summed
    (unfold). NVFP4 scales cover 16 consecutive inputs, so whole groups move together.
    """
    n, half_k = packed.shape
    weight = packed.view(n, parts, half_k // parts).permute(1, 0, 2).reshape(parts * n, -1)
    scale = scales.view(n, parts, scales.shape[1] // parts).permute(1, 0, 2).reshape(parts * n, -1)
    return weight.contiguous(), scale.contiguous()


def fold_rows(x, parts: int):
    """[rows, K] activations as [rows * parts, K / parts]: one row per column block."""
    return x.reshape(x.shape[0] * parts, x.shape[1] // parts)


def unfold(torch, out, rows: int, parts: int):
    """[rows * parts, parts * N] block products back to the [rows, N] result."""
    blocks = out.view(rows, parts, parts, -1)  # token, input block, weight block, N
    return torch.diagonal(blocks, dim1=1, dim2=2).sum(-1)


def rate(seconds: float, weight_bytes: int) -> dict:
    """Milliseconds per call and the weight bytes read per second at that speed."""
    return {"ms": round(1000 * seconds, 4), "gb_per_s": round(weight_bytes / seconds / 1e9, 1)}


CALLS_PER_GRAPH = 32


def timed(torch, call, iterations: int) -> float:
    """Seconds per call when the calls replay from a CUDA graph, as they do in the server.

    Called one by one from Python, the NVFP4 kernels cost about 0.07 to 0.09 ms each
    whatever the matrix size: that is the wrapper, not the kernel, and a served model
    never pays it. So the calls are captured into one graph and the replay is timed.
    """
    for _ in range(10):  # Warm up: autotuning and lazy compilation.
        call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(CALLS_PER_GRAPH):
            call()
    graph.replay()
    torch.cuda.synchronize()
    replays = max(1, iterations // CALLS_PER_GRAPH)
    began = time.perf_counter()
    for _ in range(replays):
        graph.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - began) / (replays * CALLS_PER_GRAPH)


def bench_shape(torch, out_features: int, in_features: int, rows: int, iterations: int) -> dict:
    device, bf16 = "cuda", torch.bfloat16
    x = torch.randn((rows, in_features), device=device, dtype=bf16)
    results = {}

    weight = torch.randn((out_features, in_features), device=device, dtype=bf16)
    seconds = timed(torch, lambda: torch.nn.functional.linear(x, weight), iterations)
    results["bf16"] = rate(seconds, weight.numel() * 2)

    # NVFP4: two 4-bit weights per byte, one FP8 scale per 16 weights, one global scale.
    packed = torch.randint(0, 256, (out_features, in_features // 2), device=device, dtype=torch.uint8)
    scales = torch.ones((out_features, in_features // 16), device=device).to(torch.float8_e4m3fn)
    fp4_bytes = packed.numel() + scales.numel()
    one = torch.ones((1,), device=device, dtype=torch.float32)
    from sglang.srt.layers.quantization.utils import swizzle_blockscale

    try:
        from flashinfer import mm_bf16_fp4, prepare_bf16_fp4_weights

        w, w_scale, alpha = prepare_bf16_fp4_weights(
            packed, swizzle_blockscale(scales), one, backend="cute-dsl"
        )
        seconds = timed(
            torch,
            lambda: mm_bf16_fp4(x, w, w_scale, alpha, backend="cute-dsl", out_dtype=bf16),
            iterations,
        )
        results["nvfp4_a16"] = rate(seconds, fp4_bytes)
        parts = in_features // out_features
        if parts >= 2 and in_features % parts == 0:  # A tall matrix: try it folded.
            plain = mm_bf16_fp4(x, w, w_scale, alpha, backend="cute-dsl", out_dtype=bf16).float()
            folded_w, folded_scale = fold_tall(packed, scales, parts)
            fw, fw_scale, f_alpha = prepare_bf16_fp4_weights(
                folded_w, swizzle_blockscale(folded_scale), one, backend="cute-dsl"
            )

            def folded():
                out = mm_bf16_fp4(fold_rows(x, parts), fw, fw_scale, f_alpha, backend="cute-dsl", out_dtype=bf16)
                return unfold(torch, out, rows, parts)

            difference = (folded().float() - plain).abs().max() / plain.abs().max().clamp_min(1e-6)
            results["nvfp4_a16_folded"] = rate(timed(torch, folded, iterations), fp4_bytes)
            results["nvfp4_a16_folded"].update(parts=parts, max_relative_difference=round(float(difference), 4))
    except Exception as error:  # A kernel missing on this GPU is a result, not a crash.
        results.setdefault("nvfp4_a16", {})["error"] = f"{type(error).__name__}: {error}"[:300]

    try:
        from flashinfer import mm_fp4
        from sglang.srt.layers.quantization.fp4_utils import fp4_quantize

        w_scale = swizzle_blockscale(scales)
        w_t, w_scale_t = packed.T, w_scale.T
        quantize = lambda: fp4_quantize(x, one)  # noqa: E731
        x_fp4, x_scale = quantize()
        matmul = lambda: mm_fp4(x_fp4, w_t, x_scale, w_scale_t, one, bf16, backend="cute-dsl")  # noqa: E731
        results["nvfp4_a4_matmul"] = rate(timed(torch, matmul, iterations), fp4_bytes)
        results["nvfp4_a4_quantize"] = {"ms": round(1000 * timed(torch, quantize, iterations), 4)}

        def both():
            q, s = fp4_quantize(x, one)
            return mm_fp4(q, w_t, s, w_scale_t, one, bf16, backend="cute-dsl")

        results["nvfp4_a4"] = rate(timed(torch, both, iterations), fp4_bytes)
    except Exception as error:
        results["nvfp4_a4"] = {"error": f"{type(error).__name__}: {error}"[:300]}
    return results


def main(argv=None):  # UNTESTED: needs a GPU with the FlashInfer kernels.
    import torch

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--models", default="qwen3_32b,qwen3_8b")
    parser.add_argument("--iterations", type=int, default=1600)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    report = {"gpu": torch.cuda.get_device_name(0), "iterations": args.iterations, "rows": []}
    for model in args.models.split(","):
        for name, out_features, in_features in SHAPES[model]:
            for rows in ROWS:
                entry = {"model": model, "layer": name, "out": out_features, "in": in_features, "rows": rows}
                entry.update(bench_shape(torch, out_features, in_features, rows, args.iterations))
                report["rows"].append(entry)
                print(json.dumps(entry), flush=True)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
