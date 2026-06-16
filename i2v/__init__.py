"""
VID-Shield Image-to-Video Model Wrappers.

Selected models (see MODEL_SELECTION.md for rationale):
- Wan2.2-TI2V-5B: Flow matching, 5B, Alibaba 2025
- CogVideoX-5B-I2V: Diffusion Transformer, 5B, Tsinghua 2024
- SVD (Stable Video Diffusion): Latent Diffusion, 1.5B, Stability AI 2023
- SkyReels-V2-I2V-1.3B: Efficient Flow, 1.3B, Skywork 2024

Architecture diversity: Flow Matching + DiT + LDM
Parameter range: 1.3B - 5B
"""

from .base import I2VModelBase, SkyreelModel, WAN22Model, SVDModel, CogVideoXModel

__all__ = ['I2VModelBase', 'SkyreelModel', 'WAN22Model', 'SVDModel', 'CogVideoXModel']
