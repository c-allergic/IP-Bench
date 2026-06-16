"""Tensor <-> PIL image conversion helpers shared across the eval engine.

Lives at the repo root (not under data/) because these are generic image ops,
unrelated to dataset loading. Imported as `from image_utils import pt_to_pil, transform`.
"""

import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image


def pt_to_pil(tensor: torch.Tensor, video: bool = False):
    """Convert a float tensor in [0,1] to PIL. Supports 1-channel [1,H,W] and
    3-channel [3,H,W]; with video=True, a [T,C,H,W] tensor -> list of frames."""
    def _arr_to_pil(arr):
        if arr.shape[-1] == 1:
            return Image.fromarray(arr.squeeze(-1), mode="L")
        return Image.fromarray(arr)

    if video:
        frames = []
        for t in range(tensor.size(0)):
            arr = (tensor[t].cpu().permute(1, 2, 0) * 255).clamp(0, 255).numpy().astype(np.uint8)
            frames.append(_arr_to_pil(arr))
        return frames
    arr = (tensor.cpu().permute(1, 2, 0) * 255).clamp(0, 255).numpy().astype(np.uint8)
    return _arr_to_pil(arr)


def transform(image: Image.Image) -> torch.Tensor:
    """PIL image -> [C,H,W] float tensor in [0,1]."""
    return transforms.ToTensor()(image)
