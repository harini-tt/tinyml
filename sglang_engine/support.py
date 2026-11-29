"""What each precision name means on SGLang + one B200, and what is refused.

Every entry cites the code that decides it (sgl-project/sglang @ a3f0bff5, paths under
python/sglang/srt/). "native" = a kernel that consumes the packed low-bit weights
directly; nothing here is emulated with fake-quantized BF16 weights. Whether a kernel is
fast enough to be *eligible for speedup claims* is an empirical question the profiler
answers; this table only says a real kernel exists.

UNTESTED on hardware: every row. The mapping is read from source, not observed.
"""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Kernel:
    precision: str
    checkpoint_format: str  # What prepare.py writes / config.json quant_method+format.
    quantization_flag: str | None  # --quantization / --speculative-draft-model-quantization
    weights: str
    activations: str
    kernel: str
    evidence: str

    def to_dict(self) -> dict:
        return asdict(self)


# layers/quantization/compressed_tensors/schemes/compressed_tensors_wNa16.py:54-59
# WNA16_SUPPORTED_TYPES_MAP = {4: uint4b8, 8: uint8b128}; any other width raises
# "Unsupported num_bits" (:132-135). There is no 1-, 2- or 3-bit linear scheme anywhere
# under layers/quantization (GGUF aside, which is a CPU-format loader, not a B200 kernel).
NO_KERNEL = {
    "int2": "SGLang has no 2-bit linear kernel: CompressedTensorsWNA16 supports 4 and 8 "
    "bits only (compressed_tensors_wNa16.py:54-59,132-135), and Blackwell has no 2-bit "
    "tensor-core format. compressed-tensors can pack 2-bit checkpoints but nothing here "
    "can run them without dequantizing to BF16, which the proposal excludes.",
    "int1": "SGLang has no 1-bit linear kernel (same evidence as int2).",
}

_BF16 = Kernel(
    "bf16",
    "original safetensors",
    None,
    "BF16",
    "BF16",
    "dense BF16 GEMM (cuBLAS / torch)",
    "layers/quantization/unquant.py (UnquantizedLinearMethod)",
)

_INT = {
    bits: Kernel(
        f"int{bits}",
        "compressed-tensors, format=pack-quantized, INT symmetric group-128",
        "compressed-tensors",
        f"INT{bits} packed, per-group BF16 scales",
        "BF16 (weight-only quantization)",
        "Marlin W{bits}A16 GEMM (CUDA, SM80+; generic, not a Blackwell 4-bit MMA)".format(
            bits=bits
        ),
        "compressed_tensors/compressed_tensors.py:727-745,827-840 -> "
        "CompressedTensorsWNA16 (schemes/compressed_tensors_wNa16.py:111-145)",
    )
    for bits in (4, 8)
}

# Two NVFP4 variants; `activations` in the study's [sglang] table selects one.
_NVFP4 = {
    "fp4": Kernel(
        "nvfp4",
        "compressed-tensors, format=nvfp4-pack-quantized (scheme NVFP4), or ModelOpt "
        "quant_algo=NVFP4",
        "compressed-tensors",
        "NVFP4 (E2M1, 16-element blocks, FP8-E4M3 block scales, FP32 global scale)",
        "NVFP4, quantized online per GEMM with a calibrated static global scale",
        "FlashInfer mm_fp4, CuTe-DSL backend on SM100 (native Blackwell FP4 x FP4 GEMM)",
        "compressed_tensors.py:869-879 -> CompressedTensorsW4A4Fp4 (min capability 100, "
        "schemes/compressed_tensors_w4a4_nvfp4.py:39-40,166-170); ModelOpt layout: "
        "modelopt_quant.py:1795-2188; backend auto -> flashinfer_cutedsl on SM100 "
        "(fp4_utils.py:146-158)",
    ),
    "bf16": Kernel(
        "nvfp4",
        "compressed-tensors, format=nvfp4-pack-quantized (scheme NVFP4A16)",
        "compressed-tensors",
        "NVFP4 (as above)",
        "BF16 (weight-only quantization)",
        "FlashInfer mm_bf16_fp4, CuTe-DSL backend on SM100 (native BF16 x FP4 GEMM); "
        "Marlin FP4 on SM80-SM90",
        "compressed_tensors.py:866-867 -> CompressedTensorsW4A16Fp4 "
        "(schemes/compressed_tensors_w4a16_nvfp4.py:65-100,110-137,216-227)",
    ),
}


def kernel(precision: str, nvfp4_activations: str = "fp4") -> Kernel:
    """The kernel a precision resolves to, or NotImplementedError with the reason."""
    if precision in NO_KERNEL:
        raise NotImplementedError(NO_KERNEL[precision])
    if precision == "bf16":
        return _BF16
    if precision == "fp8":
        return Kernel(
            "fp8",
            "compressed-tensors, per-channel E4M3 weight-only",
            "compressed-tensors",
            "FP8 E4M3FN, one scale per output channel",
            "BF16 (weight-only quantization)",
            "FP8 Marlin W8A16 GEMM on CUDA SM80+",
            "CompressedTensorsW8A16Fp8.process_weights_after_loading and apply_weights",
        )
    if precision == "nvfp4":
        if nvfp4_activations not in _NVFP4:
            raise ValueError("nvfp4 activations must be 'fp4' (W4A4) or 'bf16' (W4A16)")
        return _NVFP4[nvfp4_activations]
    if precision in {"int4", "int8"}:
        return _INT[int(precision[3:])]
    raise NotImplementedError(f"No SGLang mapping for precision {precision!r}")


def head_kernel(precision: str) -> Kernel:
    """Drafter kernels. The drafter is weight-only quantized (BF16 activations).

    models/dflash.py:1167-1270: the plain DFlashDraftModel hands the loader's quant
    config to its decoder layers (qkv_proj, o_proj, gate_up_proj, down_proj) but builds
    `fc` as a plain nn.Linear, so `fc` and the norms must stay BF16 in the checkpoint.
    A quantized qkv_proj is accepted but disables the fused context-KV fast path
    (speculative/dflash_utils.py:889-910, models/dflash.py:619-645), so prepare.py
    leaves q/k/v in BF16 unless asked otherwise.
    """
    if precision == "fp8":
        raise NotImplementedError("The FP8 study export covers the middle replica only")
    return kernel(precision, "bf16")


# KV / recurrent state. The study pins cache_dtype = bfloat16, and it has to:
#   * --kv-cache-dtype nvfp4 exists (SM100, trtllm_mha) but is rejected together with
#     DFLASH: arg_groups/kv_cache_hook.py:207-217 ("SM100 native NVFP4 speculative
#     decoding does not yet support DFLASH").
#   * fp8_e4m3 KV is available and composes with DFLASH; it is lossy, so it may only be
#     used on the replica, never on the BF16 verifier.
#   * Qwen3.5's GDN recurrent/conv state has its own pool (--mamba-ssm-dtype); it is not
#     covered by any FP4 KV recipe.
KV_CACHE = {
    "bf16": "supported everywhere; the only choice for the BF16 verifier",
    "fp8_e4m3": "supported, composes with DFLASH; replica only (lossy)",
    "nvfp4": "refused with DFLASH on SM100 at this commit (kv_cache_hook.py:207-217)",
    "int2/int1": "no such KV cache format in SGLang",
}
