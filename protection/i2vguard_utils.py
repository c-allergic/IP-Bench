"""
I2VGuard helper functions and predefined classes.
Ported from I2VGuard/attack.py and I2VGuard/modules.py.
"""
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureHook:
    """
    Collects attention maps (softmax(QK^T/sqrt(d))) from temporal self-attention layers.
    Used by AttnProcessorWithMapCapture; .features is a list of tensors (one per temporal attn1 layer).
    """
    def __init__(self):
        self.features = []

    def clear(self):
        self.features = []


class AttnProcessorWithMapCapture:
    """
    Attention processor that replicates AttnProcessor2_0 but saves the attention
    weight map (softmax(QK^T/sqrt(d))) to collector.features before applying to value.
    Used only on temporal self-attention (attn1) to capture attention maps.
    """
    def __init__(self, collector: FeatureHook):
        self.collector = collector

    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        temb: Optional[torch.Tensor] = None,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        residual = hidden_states
        if getattr(attn, "spatial_norm", None) is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim

        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )

        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)
            attention_mask = attention_mask.view(batch_size, attn.heads, -1, attention_mask.shape[-1])

        if getattr(attn, "group_norm", None) is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states)

        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif getattr(attn, "norm_cross", None):
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)

        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads
        scale = head_dim ** -0.5

        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        if getattr(attn, "norm_q", None) is not None:
            query = attn.norm_q(query)
        if getattr(attn, "norm_k", None) is not None:
            key = attn.norm_k(key)

        attn_scores = torch.matmul(query, key.transpose(-2, -1)) * scale
        if attention_mask is not None:
            attn_scores = attn_scores + attention_mask
        attn_map = F.softmax(attn_scores, dim=-1)
        self.collector.features.append(attn_map)

        hidden_states = torch.matmul(attn_map, value)
        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        hidden_states = hidden_states.to(query.dtype)

        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)

        if getattr(attn, "residual_connection", False):
            hidden_states = hidden_states + residual

        hidden_states = hidden_states / getattr(attn, "rescale_output_factor", 1.0)

        return hidden_states


def register_temporal_hooks(unet):
    """
    Injects custom attention processors on temporal self-attention (attn1) so that
    attention maps (softmax(QK^T/sqrt(d))) are captured into handler.features.
    Returns (handler, []) for API compatibility; no forward hooks are used.
    """
    handler = FeatureHook()
    processors = unet.attn_processors
    new_processors = {}
    count = 0
    for name, proc in processors.items():
        if "temporal_transformer_blocks" in name and "attn1" in name:
            new_processors[name] = AttnProcessorWithMapCapture(handler)
            count += 1
        else:
            new_processors[name] = proc
    if count == 0:
        raise RuntimeError("No temporal attn1 processors found. Check UNet architecture.")
    unet.set_attn_processor(new_processors)
    return handler, []


def encode_video_to_latents(vae, video_tensor, dtype):
    """Encode video tensor (B, F, C, H, W) to latents (B, F, C, H_l, W_l)."""
    b, f, c, h, w = video_tensor.shape
    video_tensor_reshaped = video_tensor.view(b * f, c, h, w)
    with torch.no_grad():
        dist = vae.encode(video_tensor_reshaped).latent_dist
        latents = dist.mode()
        latents = latents * vae.config.scaling_factor
    latents = latents.view(b, f, -1, latents.shape[2], latents.shape[3])
    return latents.to(dtype=dtype)


def preprocess_image(image_tensor):
    """SVD expects images in range [-1, 1]. Input: [0, 1] -> Output: [-1, 1]"""
    return 2.0 * image_tensor - 1.0


def load_target_latents(vae, batch_size, height, width, dtype, device):
    """Creates the target (black) latents for the spatial attack."""
    black_img = torch.zeros((batch_size, 3, height, width), dtype=dtype, device=device)
    black_img = preprocess_image(black_img)
    with torch.no_grad():
        latents = vae.encode(black_img).latent_dist.mode()
    return latents * vae.config.scaling_factor


class I2VGuardLoss(nn.Module):
    """
    Composite loss for I2VGuard: L = L_img + alpha*L_enc + beta*L_con + gamma*L_att.
    L_att uses mean squared difference between attention maps (in [0,1]); tau2 in (0,1] is recommended.
    """
    def __init__(self, alpha=1.0, beta=1.0, gamma=1.0, tau1=1.0, tau2=1):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.tau1 = tau1
        self.tau2 = tau2

    def forward(
        self,
        img_adv,
        img_src,
        latents_adv,
        latents_tgt,
        pred_x0_adv_video,
        latents_video_tgt,
        latents_video_src,
        attn_adv_list,
        attn_src_list,
    ):
        loss_img = F.mse_loss(img_adv, img_src)
        loss_enc = F.mse_loss(latents_adv, latents_tgt)

        loss_con = F.mse_loss(pred_x0_adv_video, latents_video_tgt) + F.relu(self.tau1 - F.mse_loss(pred_x0_adv_video, latents_video_src))

        loss_att = 0.0
        if len(attn_adv_list) > 0:
            for feat_adv, feat_src in zip(attn_adv_list, attn_src_list):
                feat_adv_f32 = feat_adv.float()
                feat_src_f32 = feat_src.float()
                dist_sq = torch.sum((feat_adv_f32 - feat_src_f32) ** 2) / feat_adv_f32.shape[0]
                loss_att += F.relu(self.tau2 - dist_sq)
            loss_att /= len(attn_adv_list)
        else:
            raise ValueError("No attention features found")

        img_balance_factor = 1e3
        total_loss = (
            (img_balance_factor * loss_img)
            + (self.alpha * loss_enc)
            + (self.beta * loss_con)
            + (self.gamma * loss_att)
        )
        return total_loss, {
            "l_img": (img_balance_factor * loss_img).item(),
            "l_enc": (self.alpha * loss_enc).item(),
            "l_con": (self.beta * loss_con).item(),
            "l_att": (self.gamma * loss_att).item() if isinstance(loss_att, torch.Tensor) else loss_att,
        }
