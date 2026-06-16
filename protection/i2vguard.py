"""
I2VGuard: Image-to-Video protection via adversarial perturbation.
Ported from I2VGuard/attack.py and I2VGuard/modules.py.
Uses SVD pipeline, temporal hooks, and I2VGuardLoss to protect images.
"""
import torch
import torch.nn.functional as F
from PIL import Image

from .base import ProtectionBase
from .i2vguard_utils import (
    FeatureHook,
    register_temporal_hooks,
    I2VGuardLoss,
    encode_video_to_latents,
)


def _tensor_to_pil(tensor_01):
    """Convert tensor [1, C, H, W] or [C, H, W] in [0, 1] to PIL Image."""
    if tensor_01.dim() == 3:
        tensor_01 = tensor_01.unsqueeze(0)
    x = tensor_01.squeeze(0).permute(1, 2, 0).cpu().numpy()
    x = (x * 255).clip(0, 255).astype("uint8")
    return Image.fromarray(x, mode="RGB")


def _pil_to_tensor(pil_img, device, dtype):
    """Convert PIL to tensor [1, C, H, W] in [-1, 1] for pipeline."""
    import numpy as np
    x = np.array(pil_img).astype(np.float32) / 255.0
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=dtype)
    return 2.0 * x - 1.0


class I2VGuard(ProtectionBase):
    """
    I2VGuard protection: optimizes an adversarial image so that SVD
    generates degraded (e.g. black) video while the image stays close to the original.
    """

    def __init__(
        self,
        steps: int = 100,
        lr: float = 5e-3,
        epsilon: float = 16.0 / 255.0,
        alpha: float = 2.0,
        beta: float = 0.5,
        gamma: float = 2.0,
        num_frames: int = 14,
        model_id: str = "stabilityai/stable-video-diffusion-img2vid-xt",
        **kwargs,
    ):
        self.steps = steps
        self.lr = lr
        self.epsilon = epsilon
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.num_frames = num_frames
        self.model_id = model_id
        super().__init__(**kwargs)

    def _setup_model(self):
        from diffusers import StableVideoDiffusionPipeline

        dtype_model = torch.float16
        self._dtype_model = dtype_model

        self.pipe = StableVideoDiffusionPipeline.from_pretrained(
            self.model_id,
            torch_dtype=dtype_model,
            local_files_only=True,
        )
        self.pipe = self.pipe.to(self.device)
        self.pipe.vae.requires_grad_(False)
        self.pipe.image_encoder.requires_grad_(False)
        self.pipe.unet.requires_grad_(False)
        self.pipe.unet.enable_gradient_checkpointing()

        self.loss_fn = I2VGuardLoss(
            alpha=self.alpha,
            beta=self.beta,
            gamma=self.gamma,
        )
        self.hook_handler, self.hook_handles = register_temporal_hooks(self.pipe.unet)

    @torch.enable_grad()
    def protect(self, image: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Protect a single image [C, H, W] in [0, 1].
        Returns protected image [C, H, W] in [0, 1].
        """
        device = self.device
        dtype_model = self._dtype_model

        # Save original size to restore after attack
        if image.dim() == 3:
            orig_h, orig_w = image.shape[1], image.shape[2]
        else:
            orig_h, orig_w = image.shape[2], image.shape[3]

        # Resize to SVD size (H=512, W=896)
        if image.dim() == 3:
            image = image.unsqueeze(0)
        image = image.to(device)
        image = F.interpolate(image, size=(512, 896), mode="bilinear", align_corners=False)
        image = image.squeeze(0)

        # Source image in pipeline format [-1, 1], [1, C, H, W]
        src_img_tensor = (2.0 * image - 1.0).unsqueeze(0).to(dtype=torch.float32)
        src_img_pil = _tensor_to_pil((src_img_tensor + 1.0) / 2.0)

        # Adversarial image: small noise init
        noise = torch.randn_like(src_img_tensor) * 1e-2
        adv_img_tensor = (src_img_tensor + noise).clamp(-1.0, 1.0).clone().detach().requires_grad_(True)

        # Generate reference video and targets
        with torch.no_grad():
            generator = torch.manual_seed(42)
            video_frames = self.pipe(
                src_img_pil,
                height=512,
                width=896,
                num_frames=self.num_frames,
                decode_chunk_size=1,
                generator=generator,
            ).frames[0]

            video_tensor_src = self.pipe.video_processor.preprocess(video_frames).to(
                device, dtype=dtype_model
            )
            video_tensor_src = video_tensor_src.unsqueeze(0)
            latents_video_src = encode_video_to_latents(
                self.pipe.vae, video_tensor_src, dtype_model
            ).detach()

            black_frame_tensor = torch.full_like(video_tensor_src, -1.0)
            latents_video_target = encode_video_to_latents(
                self.pipe.vae, black_frame_tensor, dtype_model
            )
            latents_spatial_target = latents_video_target[:, 0, :, :, :].detach()

        optimizer = torch.optim.Adam([adv_img_tensor], lr=self.lr)

        for _ in range(self.steps):
            optimizer.zero_grad(set_to_none=True)
            adv_img_input = adv_img_tensor.to(dtype=dtype_model)

            # VAE encode
            dist_adv = self.pipe.vae.encode(adv_img_input).latent_dist
            latents_spatial_adv = dist_adv.sample() * self.pipe.vae.config.scaling_factor

            # CLIP embedding
            clip_input = F.interpolate(
                adv_img_input, size=(224, 224), mode="bicubic", align_corners=False
            )
            image_embeddings = (
                self.pipe.image_encoder(clip_input).image_embeds.unsqueeze(1)
            )

            # Diffusion input
            batch_size = 1
            # timesteps = torch.randint(
            #     0,
            #     self.pipe.scheduler.config.num_train_timesteps,
            #     (batch_size,),
            #     device=device,
            # )
            timesteps = torch.full((batch_size,), 500, device=device, dtype=torch.long)
            noise_rand = torch.randn_like(latents_video_src).detach()
            alphas_cumprod = self.pipe.scheduler.alphas_cumprod.to(
                device, dtype=dtype_model
            ).detach()
            alpha_prod_t = alphas_cumprod[timesteps]
            while len(alpha_prod_t.shape) < len(latents_video_src.shape):
                alpha_prod_t = alpha_prod_t.unsqueeze(-1)
            noisy_latents = (alpha_prod_t ** 0.5) * latents_video_src + (
                (1 - alpha_prod_t) ** 0.5
            ) * noise_rand

            b, f, c, h, w = noisy_latents.shape
            latents_spatial_expanded = latents_spatial_adv.unsqueeze(1).repeat(
                1, f, 1, 1, 1
            )
            scaled_noisy_latents = torch.cat(
                [latents_spatial_expanded, noisy_latents], dim=2
            )
            added_time_ids = torch.tensor(
                [[7, 127, 0.02]], device=device, dtype=dtype_model
            )

            # Adversarial forward
            self.hook_handler.clear()
            pred_adv = self.pipe.unet(
                scaled_noisy_latents,
                timesteps,
                encoder_hidden_states=image_embeddings,
                added_time_ids=added_time_ids,
            ).sample
            attn_adv = [f.clone() for f in self.hook_handler.features]

            # One-step denoising: pred_x0 = (x_t - sqrt(1-alpha_t)*eps) / sqrt(alpha_t)
            alpha_sqrt = alpha_prod_t ** 0.5
            sigma_sqrt = (1.0 - alpha_prod_t) ** 0.5
            pred_x0_adv_video = (noisy_latents - sigma_sqrt * pred_adv) / alpha_sqrt.clamp(min=1e-8)

            # Reference forward (for attention loss only)
            with torch.no_grad():
                self.hook_handler.clear()
                clip_input_src = F.interpolate(
                    src_img_tensor.to(dtype=dtype_model),
                    size=(224, 224),
                    mode="bicubic",
                    align_corners=False,
                )
                image_embeddings_src = (
                    self.pipe.image_encoder(clip_input_src).image_embeds.unsqueeze(1)
                )
                self.pipe.unet(
                    scaled_noisy_latents,
                    timesteps,
                    encoder_hidden_states=image_embeddings_src,
                    added_time_ids=added_time_ids,
                ).sample
                attn_src = [f.clone() for f in self.hook_handler.features]

            total_loss, loss_dict = self.loss_fn(
                img_adv=adv_img_input,
                img_src=src_img_tensor.to(dtype=dtype_model),
                latents_adv=latents_spatial_adv,
                latents_tgt=latents_spatial_target,
                pred_x0_adv_video=pred_x0_adv_video,
                latents_video_tgt=latents_video_target,
                latents_video_src=latents_video_src,
                attn_adv_list=attn_adv,
                attn_src_list=attn_src,
            )

            if _ % 20 == 0 or _ == self.steps - 1:
                print(f"Step [{_}/{self.steps}] | Loss: {total_loss.item():.4f} "
                      f"(Img: {loss_dict['l_img']:.4f}, Enc: {loss_dict['l_enc']:.4f}, "
                      f"Con: {loss_dict['l_con']:.4f}, Attn: {loss_dict['l_att']:.4f})")
            
            if torch.isfinite(total_loss):
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_([adv_img_tensor], max_norm=1.0)
                if adv_img_tensor.grad is None or not torch.isnan(
                    adv_img_tensor.grad
                ).any():
                    optimizer.step()

            with torch.no_grad():
                delta = adv_img_tensor - src_img_tensor
                delta = torch.clamp(delta, -self.epsilon, self.epsilon)
                adv_img_tensor.data = torch.clamp(
                    src_img_tensor + delta, -1.0, 1.0
                )

        # Resize back to original resolution
        out = (adv_img_tensor.detach().squeeze(0) + 1.0) / 2.0
        out = torch.clamp(out, 0.0, 1.0)
        if out.shape[1] != orig_h or out.shape[2] != orig_w:
            out = F.interpolate(out.unsqueeze(0), size=(orig_h, orig_w),
                                mode="bilinear", align_corners=False).squeeze(0)
        return out
