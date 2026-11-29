"""Restore the native NVFP4 scheme metadata while Marlin prepares a vocabulary head."""

import logging

SCHEME = (
    "sglang.srt.layers.quantization.compressed_tensors.schemes."
    "compressed_tensors_w4a16_nvfp4.CompressedTensorsW4A16Fp4.process_weights_after_loading"
)
logger = logging.getLogger(__name__)


def prepare_vocab(original, scheme, layer):
    from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead

    if not isinstance(layer, ParallelLMHead):
        return original(scheme, layer)
    import torch

    n = layer.output_size_per_partition
    k = layer.input_size_per_partition
    if (scheme.group_size != 16 or k % 16 or layer.weight_scale.shape != (n, k // 16)
            or layer.weight_packed.shape != (n, k // 2)):
        raise ValueError("Unexpected packed NVFP4 vocabulary shape")
    # Save sampled reference rows before the native loader permutes the packed weights.
    idx = torch.linspace(0, n - 1, min(n, 128), device=layer.weight_packed.device).round().long()
    packed = layer.weight_packed.index_select(0, idx)
    scales = layer.weight_scale.view(torch.uint8).index_select(0, idx).view(torch.float8_e4m3fn)
    codes = torch.stack((packed & 15, packed >> 4), -1).reshape(len(idx), -1, 16)
    table = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6],
                         device=idx.device)
    reference = (table[codes.long()] * scales.float().unsqueeze(-1) /
                 layer.weight_global_scale.flatten()[0]).reshape(len(idx), k).to(layer.params_dtype)
    x = torch.arange(3 * k, device=idx.device, dtype=torch.float32).sin().reshape(3, k).to(layer.params_dtype)
    # ParallelLMHead reinstalls its top-level config after the scheme creates weights.
    saved = layer.quant_config
    try:
        layer.quant_config = scheme
        result = original(scheme, layer)
    finally:
        layer.quant_config = saved
    actual = scheme.apply_weights(layer, x).index_select(-1, idx).float()
    expected = (x @ reference.T).float()
    rms = ((actual - expected).square().mean() / expected.square().mean()).sqrt().item()
    if not rms < 0.012:
        raise ValueError(f"Native NVFP4 vocabulary loader failed its projection check: {rms}")
    logger.warning("tinyml NVFP4 vocabulary checked %d rows, relative RMS %.5f", len(idx), rms)
    return result
