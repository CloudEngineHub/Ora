"""Normalize Qwen vision patch tensors on the inference device."""

import torch


def normalize_uint8_pixels(
    pixel_values: torch.Tensor,
    target_dtype: torch.dtype,
    image_mean: tuple[float, ...],
    image_std: tuple[float, ...],
) -> torch.Tensor:
    """Normalize uint8 pixel values on GPU.

    Converts uint8 to target_dtype, divides by 255, and applies per-channel
    mean/std normalization. The channel layout follows Qwen3-VL's blocked
    patch format where channels are the outermost dimension within each patch.

    The mean/std are Python tuples, constructed into small tensors inline.
    Dynamo specializes the tuple as a constant and bakes the resulting tensor
    into the compiled graph — no graph break, no persistent buffer required.

    Args:
        pixel_values: (num_patches, patch_dim) uint8 tensor.
        target_dtype: Target compute dtype (e.g., torch.bfloat16).
        image_mean: (num_channels,) mean values as a Python tuple.
        image_std: (num_channels,) std values as a Python tuple.

    Returns:
        Normalized pixel_values in target_dtype.
    """
    pixel_values = pixel_values.to(dtype=target_dtype) / 255.0
    mean_t = torch.tensor(image_mean, dtype=target_dtype, device=pixel_values.device)
    std_t = torch.tensor(image_std, dtype=target_dtype, device=pixel_values.device)
    num_channels = mean_t.shape[0]
    pixels_per_channel = pixel_values.shape[-1] // num_channels
    shape = pixel_values.shape
    pixel_values = pixel_values.view(*shape[:-1], num_channels, pixels_per_channel)
    pixel_values = (pixel_values - mean_t[:, None]) / std_t[:, None]
    pixel_values = pixel_values.view(shape)
    return pixel_values
