"""Vision-LLM description / video-prompt generation for VID-Shield.

Image tensor<->PIL helpers moved to the top-level image_utils module; the old
dataset loaders were removed (v2 reads flat sources/ folders directly).
"""

from .description_generation import DescriptionGenerator

__all__ = ["DescriptionGenerator"]
