"""
Image Quality Metrics

Implements various image quality assessment metrics including PSNR, SSIM, and LPIPS
for evaluating the impact of protection methods on image quality.
"""

import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from typing import Dict, Union, List, Any
import torchvision.transforms as transforms
import clip
from scipy import linalg
from torchvision.models import inception_v3, Inception_V3_Weights
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import torch.nn.functional as F
from .base import ImageQualityMetric


class PSNRMetric(ImageQualityMetric):
    """
    Peak Signal-to-Noise Ratio (PSNR) Metric
    
    Measures the ratio between the maximum possible power of a signal
    and the power of corrupting noise.
    """
    
    def __init__(self, max_val: float = 1.0, **kwargs):
        super().__init__(**kwargs)
        self.max_val = max_val

    def compute(self, 
                image1: torch.Tensor,
                image2: torch.Tensor,
                **kwargs) -> float:
        """
        Compute PSNR between two images
        
        Args:
            image1: Reference image
            image2: Comparison image
            **kwargs: Additional parameters
            
        Returns:
            PSNR value in dB
        """
        # Convert to numpy arrays for skimage
        array1 = image1.cpu().numpy().transpose(1, 2, 0)
            
        array2 = image2.cpu().numpy().transpose(1, 2, 0)
        
        # Compute PSNR
        psnr_value = peak_signal_noise_ratio(
            array1, array2, 
            data_range=self.max_val
        )
        
        return float(psnr_value)
    
    def compute_multiple(self, 
                        original_images: torch.Tensor,
                        protected_images: torch.Tensor,
                        **kwargs) -> Dict[str, Any]:
        """
        Compute PSNR for multiple image pairs
        
        Args:
            original_images: Original images tensor [B, C, H, W] in [0, 1] range
            protected_images: Protected images tensor [B, C, H, W] in [0, 1] range
            **kwargs: Additional parameters
            
        Returns:
            Dictionary with PSNR statistics and individual scores
        """
        batch_size = original_images.size(0)
        psnr_scores = []
        
        for i in range(batch_size):
            # Extract single image from batch [C, H, W]
            orig_image = original_images[i]
            prot_image = protected_images[i]
            
            # Compute PSNR for this image pair
            psnr_score = self.compute(orig_image, prot_image, **kwargs)
            psnr_scores.append(psnr_score)
        
        # Aggregate results - 只保留average指标
        psnr_scores = np.array(psnr_scores)
        return {
            "psnr": float(np.mean(psnr_scores))
            # "max_psnr": float(np.max(psnr_scores)),
            # "min_psnr": float(np.min(psnr_scores)),
            # "std_psnr": float(np.std(psnr_scores))
        }
    
class SSIMMetric(ImageQualityMetric):
    """
    Structural Similarity Index (SSIM) Metric
    
    Measures the structural similarity between two images based on 
    luminance, contrast, and structure comparisons.
    """
    
    def __init__(self, 
                 window_size: int = 11,
                 data_range: float = 1.0,
                 multichannel: bool = True,
                 **kwargs):
        super().__init__(**kwargs)
        self.window_size = window_size
        self.data_range = data_range
        self.multichannel = multichannel
    
    def compute(self, 
                image1: torch.Tensor,
                image2: torch.Tensor,
                **kwargs) -> float:
        """
        Compute SSIM between two images
        
        Args:
            image1: Reference image
            image2: Comparison image
            **kwargs: Additional parameters
            
        Returns:
            SSIM value between -1 and 1
        """
        # Convert to numpy arrays for skimage
        array1 = image1.cpu().numpy().transpose(1, 2, 0)
            
        array2 = image2.cpu().numpy().transpose(1, 2, 0)
        
        # Handle grayscale images
        if array1.shape[-1] == 1:
            array1 = array1.squeeze(-1)
            array2 = array2.squeeze(-1)
            multichannel = False
        else:
            multichannel = self.multichannel
        
        # Compute SSIM
        ssim_value = structural_similarity(
            array1, array2,
            win_size=self.window_size,
            data_range=self.data_range,
            channel_axis=-1 if multichannel else None
        )
        
        return float(ssim_value)
    
    def compute_multiple(self, 
                        original_images: torch.Tensor,
                        protected_images: torch.Tensor,
                        **kwargs) -> Dict[str, Any]:
        """
        Compute SSIM for multiple image pairs
        
        Args:
            original_images: Original images tensor [B, C, H, W] in [0, 1] range
            protected_images: Protected images tensor [B, C, H, W] in [0, 1] range
            **kwargs: Additional parameters
            
        Returns:
            Dictionary with SSIM statistics and individual scores
        """
        batch_size = original_images.size(0)
        ssim_scores = []
        
        for i in range(batch_size):
            # Extract single image from batch [C, H, W]
            orig_image = original_images[i]
            prot_image = protected_images[i]
            
            # Compute SSIM for this image pair
            ssim_score = self.compute(orig_image, prot_image, **kwargs)
            ssim_scores.append(ssim_score)
        
        # Aggregate results - 只保留average指标
        ssim_scores = np.array(ssim_scores)
        return {
            "ssim": float(np.mean(ssim_scores))
            # "max_ssim": float(np.max(ssim_scores)),
            # "min_ssim": float(np.min(ssim_scores)),
            # "std_ssim": float(np.std(ssim_scores))
        }

class LPIPSMetric(ImageQualityMetric):
    """
    Learned Perceptual Image Patch Similarity (LPIPS) Metric
    
    Uses deep neural networks to measure perceptual similarity between images.
    """
    
    def __init__(self, 
                 network: str = "alex",
                 **kwargs):
        super().__init__(**kwargs)
        self.network = network
        self._load_model()
    
    def _load_model(self):
        """Load LPIPS model"""
        try:
            import lpips
            self.model = lpips.LPIPS(net=self.network).to(self.device)
            self.model.eval()
            print(f"LPIPS model ({self.network}) loaded successfully")
        except ImportError:
            print("LPIPS not available. Install with: pip install lpips")
            self.model = None
        except Exception as e:
            print(f"Error loading LPIPS model: {e}")
            self.model = None
    
    def compute(self, 
                image1: torch.Tensor,
                image2: torch.Tensor,
                **kwargs) -> float:
        """
        Compute LPIPS between two images
        
        Args:
            image1: Reference image
            image2: Comparison image
            **kwargs: Additional parameters
            
        Returns:
            LPIPS distance value
        """
        if self.model is None:
            print("LPIPS model not available, returning placeholder value")
            return 0.0
                
        # Add batch dimension and normalize to [-1, 1]
        tensor1 = image1.unsqueeze(0) * 2.0 - 1.0
        tensor2 = image2.unsqueeze(0) * 2.0 - 1.0
        
        # Compute LPIPS
        with torch.no_grad():
            lpips_value = self.model(tensor1, tensor2)
        
        return float(lpips_value.item())
    
    def compute_multiple(self, 
                        original_images: torch.Tensor,
                        protected_images: torch.Tensor,
                        **kwargs) -> Dict[str, Any]:
        """
        Compute LPIPS for multiple image pairs
        
        Args:
            original_images: Original images tensor [B, C, H, W] in [0, 1] range
            protected_images: Protected images tensor [B, C, H, W] in [0, 1] range
            **kwargs: Additional parameters
            
        Returns:
            Dictionary with LPIPS statistics and individual scores
        """
        if self.model is None:
            batch_size = original_images.size(0)
            return {
                "lpips": 0.0
                # "max_lpips": 0.0,
                # "min_lpips": 0.0,
                # "std_lpips": 0.0
            }
        
        batch_size = original_images.size(0)
        lpips_scores = []
        
        for i in range(batch_size):
            # Extract single image from batch [C, H, W]
            orig_image = original_images[i]
            prot_image = protected_images[i]
            
            # Compute LPIPS for this image pair
            lpips_score = self.compute(orig_image, prot_image, **kwargs)
            lpips_scores.append(lpips_score)
        
        # Aggregate results
        lpips_scores = np.array(lpips_scores)
        return {
            "lpips": float(np.mean(lpips_scores))
            # "max_lpips": float(np.max(lpips_scores)),
            # "min_lpips": float(np.min(lpips_scores)),
            # "std_lpips": float(np.std(lpips_scores))
        }
        
class FIDMetric(ImageQualityMetric):
    """
    Fréchet Inception Distance (FID) Metric
    衡量两组图像分布之间的距离。注意：FID 对 batch size 敏感，通常需要较大量样本。
    """
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # 加载预训练的 InceptionV3
        self.model = inception_v3(weights=Inception_V3_Weights.DEFAULT, transform_input=False).to(self.device)
        self.model.fc = torch.nn.Identity()  # 去掉全连接层，获取 2048 维特征
        self.model.eval()

    def _get_features(self, images: torch.Tensor) -> np.ndarray:
        """提取 Inception 特征"""
        # Inception 期待 299x299 的输入
        if images.shape[-1] != 299 or images.shape[-2] != 299:
            images = F.interpolate(images, size=(299, 299), mode='bilinear', align_corners=False)
        
        with torch.no_grad():
            features = self.model(images)
        return features.cpu().numpy()
    def compute(self, 
                image1: torch.Tensor, 
                image2: torch.Tensor, 
                **kwargs) -> float:
        return self.compute_multiple(image1, image2, **kwargs)
    
    def compute_multiple(self, 
                        original_images: torch.Tensor,
                        protected_images: torch.Tensor,
                        **kwargs) -> Dict[str, Any]:
        """
        计算两组 batch 之间的 FID
        """
        mu_real = self._get_features(original_images)
        mu_gen = self._get_features(protected_images)
        
        # 计算均值和协方差
        m1, s1 = np.mean(mu_real, axis=0), np.cov(mu_real, rowvar=False)
        m2, s2 = np.mean(mu_gen, axis=0), np.cov(mu_gen, rowvar=False)
        
        # 计算 Fréchet Distance
        diff = m1 - m2
        # 协方差矩阵乘积的平方根
        covmean, _ = linalg.sqrtm(s1.dot(s2), disp=False)
        if np.iscomplexobj(covmean):
            covmean = covmean.real
            
        fid = diff.dot(diff) + np.trace(s1 + s2 - 2 * covmean)
        
        return {"fid": float(fid)}
    
class CLIPScoreMetric(ImageQualityMetric):
    """
    CLIP Score Metric
    优化后的版本：核心逻辑位于 compute，compute_multiple 负责循环。
    """
    def __init__(self, model_name: str = "ViT-B/32", **kwargs):
        super().__init__(**kwargs)
        
        self.model, self.preprocess = clip.load(model_name, device=self.device)
        self.model.eval()

    def _get_image_features(self, img_tensor: torch.Tensor) -> torch.Tensor:
        if img_tensor.ndim == 3:
            img_tensor = img_tensor.unsqueeze(0)
        
        # 预处理到 CLIP 期待的 224x224
        img_proc = F.interpolate(img_tensor, size=(224, 224), mode='bicubic', align_corners=False)
        
        with torch.no_grad():
            features = self.model.encode_image(img_proc)
            features /= features.norm(dim=-1, keepdim=True)
        return features

    def compute(self, 
                image1: torch.Tensor, 
                image2: torch.Tensor, 
                text: str = None, 
                **kwargs) -> float:
        feat2 = self._get_image_features(image2)

        if text is not None:
            # 图文匹配逻辑
            with torch.no_grad():
                text_token = clip.tokenize([text]).to(self.device)
                feat_text = self.model.encode_text(text_token)
                feat_text /= feat_text.norm(dim=-1, keepdim=True)
                score = (feat2 * feat_text).sum(dim=-1)
        else:
            # 图图匹配逻辑
            feat1 = self._get_image_features(image1)
            score = (feat1 * feat2).sum(dim=-1)
            
        return float(score.item())

    def compute_multiple(self, 
                        original_images: torch.Tensor,
                        protected_images: torch.Tensor,
                        texts: List[str] = None,
                        **kwargs) -> Dict[str, Any]:
        batch_size = original_images.size(0)
        scores = []
        
        for i in range(batch_size):
            txt = texts[i] if texts is not None else None
            score = self.compute(original_images[i], protected_images[i], text=txt)
            scores.append(score)
        
        metric_name = "clip_text_score" if texts is not None else "clip_score"
        return {metric_name: float(np.mean(scores))}