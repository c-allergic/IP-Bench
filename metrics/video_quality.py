"""
Video Quality Metrics

Implements various video quality assessment metrics including VBench, FVD,
and temporal consistency for evaluating generated video quality.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from typing import Dict, Union, List, Any, Optional
import torchvision.transforms as transforms
from scipy import linalg

from .base import VideoQualityMetric

# I3D input format for FVD: [B, C, T, H, W], C=3, T=16, H=W=224, values in [0, 1]
I3D_NUM_FRAMES = 16
I3D_SPATIAL_SIZE = 224


class VBenchMetric(VideoQualityMetric):
    """
    VBench Video Quality Metric
    
    Comprehensive video generation benchmark that evaluates multiple aspects
    of video quality using the standard VBench evaluation framework.
    """
    
    def __init__(self, 
                 vbench_info_path: str = "./metrics/vbench/VBench_full_info.json",
                 output_dir: str = "evaluation_results",
                 dimensions: List[str] = None,
                 **kwargs):
        super().__init__(**kwargs)
        self.vbench_info_path = vbench_info_path
        self.output_dir = output_dir
        self.dimensions = dimensions or [
            "subject_consistency", 
            "motion_smoothness",
            "aesthetic_quality",
            "imaging_quality"
        ]
        self._load_vbench()
    
    def _load_vbench(self):
        """Initialize VBench instance"""
        try:
            # Import VBench from local module
            from .vbench import VBench
            
            # Initialize VBench with custom_input mode
            self.vbench = VBench(
                device=self.device, 
                full_info_dir=self.vbench_info_path, 
                output_path=self.output_dir
            )
            print(f"VBench initialized successfully with dimensions: {self.dimensions}")
        except Exception as e:
            print(f"Error initializing VBench: {e}")
            print("VBench evaluation will be disabled")
            self.vbench = None
    
    def _get_placeholder_scores(self) -> Dict[str, float]:
        """返回placeholder分数"""
        scores = {}
        for dim in self.dimensions:
            scores[f'original_{dim}'] = 0.0
            scores[f'protected_{dim}'] = 0.0
            scores[f'diff_{dim}'] = 0.0
        return scores
    
    def compute(self, 
                original_video_path: str,
                protected_video_path: str,
                video_name: str = None,
                **kwargs) -> Dict[str, float]:
        """
        Compute VBench scores for original and protected video pair
        
        Args:
            original_video_path: Path to the original mp4 video file
            protected_video_path: Path to the protected mp4 video file
            video_name: Name for the evaluation (optional, will extract from path)
            **kwargs: Additional parameters
            
        Returns:
            Dictionary of VBench scores including original scores, protected scores, and differences
        """
        if self.vbench is None:
            print("VBench not available, returning placeholder scores")
            return self._get_placeholder_scores()
        
        import os
        import tempfile
        import shutil
        
        # 检查文件是否存在
        if not os.path.exists(original_video_path):
            print(f"警告: 原始视频文件不存在: {original_video_path}")
            return self._get_placeholder_scores()
        
        if not os.path.exists(protected_video_path):
            print(f"警告: 保护视频文件不存在: {protected_video_path}")
            return self._get_placeholder_scores()
        
        # 检查文件大小
        orig_size = os.path.getsize(original_video_path)
        prot_size = os.path.getsize(protected_video_path)
        print(f"视频文件大小 - 原始: {orig_size} bytes, 保护: {prot_size} bytes")
        
        if orig_size == 0:
            print(f"警告: 原始视频文件为空: {original_video_path}")
            return self._get_placeholder_scores()
        
        if prot_size == 0:
            print(f"警告: 保护视频文件为空: {protected_video_path}")
            return self._get_placeholder_scores()
        
        # Extract video name if not provided
        if video_name is None:
            video_name = os.path.splitext(os.path.basename(protected_video_path))[0]
        
        print(f"开始VBench评估 - 视频名称: {video_name}")
        print(f"评估维度: {self.dimensions}")
        
        # 创建临时目录来避免VBench缓存冲突
        with tempfile.TemporaryDirectory() as temp_dir:
            # 为原始视频创建临时目录
            orig_temp_dir = os.path.join(temp_dir, "original")
            os.makedirs(orig_temp_dir, exist_ok=True)
            
            # 为保护视频创建临时目录
            prot_temp_dir = os.path.join(temp_dir, "protected")
            os.makedirs(prot_temp_dir, exist_ok=True)
            
            # 复制视频文件到临时目录，使用不同的文件名
            orig_filename = f"{video_name}_original.mp4"
            prot_filename = f"{video_name}_protected.mp4"
            
            orig_temp_path = os.path.join(orig_temp_dir, orig_filename)
            prot_temp_path = os.path.join(prot_temp_dir, prot_filename)
            
            shutil.copy2(original_video_path, orig_temp_path)
            shutil.copy2(protected_video_path, prot_temp_path)
            
            print(f"临时文件创建完成:")
            print(f"  原始视频临时路径: {orig_temp_path}")
            print(f"  保护视频临时路径: {prot_temp_path}")
            
            # Run VBench evaluation for original video
            print(f"运行VBench评估原始视频: {orig_temp_path}")
            print(f"视频目录: {orig_temp_dir}")
            print(f"视频名称: {video_name}_original")
            
            # 使用单个文件路径而不是目录，避免VBench扫描整个目录
            # 为原始视频提供独特的prompt
            orig_prompt = f"{video_name}_original_video"
            orig_results = self.vbench.evaluate(
                videos_path=orig_temp_path,  # 直接传入文件路径
                name=f"{video_name}_original", 
                mode="custom_input",
                dimension_list=self.dimensions,
                save_results=False,
                prompt_list=[orig_prompt]  # 提供独特的prompt
            )
            
            print(f"原始视频VBench结果: {orig_results}")
            
            # Run VBench evaluation for protected video
            print(f"运行VBench评估保护视频: {prot_temp_path}")
            print(f"视频目录: {prot_temp_dir}")
            print(f"视频名称: {video_name}_protected")
            
            # 使用单个文件路径而不是目录，避免VBench扫描整个目录
            # 为保护视频提供独特的prompt
            prot_prompt = f"{video_name}_protected_video"
            prot_results = self.vbench.evaluate(
                videos_path=prot_temp_path,  # 直接传入文件路径
                name=f"{video_name}_protected", 
                mode="custom_input",
                dimension_list=self.dimensions,
                save_results=False,
                prompt_list=[prot_prompt]  # 提供独特的prompt
            )
            
            print(f"保护视频VBench结果: {prot_results}")
        
        # Extract and compare scores
        scores = {}
        if isinstance(orig_results, dict) and isinstance(prot_results, dict):
            for dim in self.dimensions:
                # Extract original scores
                if dim in orig_results:
                    if isinstance(orig_results[dim], tuple):
                        orig_score = float(orig_results[dim][0])
                    else:
                        orig_score = float(orig_results[dim])
                    print(f"原始视频 {dim} 分数: {orig_score}")
                else:
                    orig_score = 0.0
                    print(f"警告: {dim} 在原始VBench结果中未找到")
                
                # Extract protected scores
                if dim in prot_results:
                    if isinstance(prot_results[dim], tuple):
                        prot_score = float(prot_results[dim][0])
                    else:
                        prot_score = float(prot_results[dim])
                    print(f"保护视频 {dim} 分数: {prot_score}")
                else:
                    prot_score = 0.0
                    print(f"警告: {dim} 在保护VBench结果中未找到")
                
                # Calculate difference
                diff_score = orig_score - prot_score
                
                # Store all scores
                scores[f'original_{dim}'] = orig_score
                scores[f'protected_{dim}'] = prot_score
                scores[f'diff_{dim}'] = diff_score
        else:
            print("警告: VBench返回了意外的结果格式")
            print(f"原始结果类型: {type(orig_results)}")
            print(f"保护结果类型: {type(prot_results)}")
            return self._get_placeholder_scores()
        
        print(f"最终VBench评分: {scores}")
        return scores

    def compute_multiple(self, 
                        video_paths: List[Dict[str, str]],
                        **kwargs) -> Dict[str, Any]:
        """
        Compute VBench scores for multiple video pairs using saved file paths

        Args:
            video_paths: List of dictionaries containing 'original_path' and 'protected_path'
            **kwargs: Additional parameters

        Returns:
            Dictionary with aggregated VBench scores (average) for original, protected, and differences
        """
        print(f"开始批量VBench评估，共 {len(video_paths)} 个视频对")

        all_scores = {}

        # 初始化每个维度的分数列表
        for dim in self.dimensions:
            all_scores[f'original_{dim}'] = []
            all_scores[f'protected_{dim}'] = []
            all_scores[f'diff_{dim}'] = []
            # 如果有攻击数据，也初始化攻击相关的分数列表
            if any('attacked_path' in path_pair for path_pair in video_paths):
                all_scores[f'attacked_{dim}'] = []
                all_scores[f'attacked_diff_{dim}'] = []

        batch_size = len(video_paths)

        for i, path_pair in enumerate(video_paths):
            print(f"\n处理第 {i+1}/{batch_size} 个视频对...")

            original_path = path_pair['original_path']
            protected_path = path_pair['protected_path']
            attacked_path = path_pair.get('attacked_path', None)
            video_name = f"video_{i}"

            print(f"原始视频路径: {original_path}")
            print(f"保护视频路径: {protected_path}")
            if attacked_path:
                print(f"攻击视频路径: {attacked_path}")

            # 计算VBench分数（原始 vs 保护）
            video_scores = self.compute(
                original_video_path=original_path,
                protected_video_path=protected_path,
                video_name=video_name,
                **kwargs
            )
            
            # 如果有攻击视频，也计算攻击视频的分数
            if attacked_path:
                attacked_scores = self.compute(
                    original_video_path=original_path,
                    protected_video_path=attacked_path,
                    video_name=f"{video_name}_attacked",
                    **kwargs
                )
                # 将攻击分数合并到主分数字典中，使用"attacked"前缀
                for dim in self.dimensions:
                    if f'protected_{dim}' in attacked_scores:
                        video_scores[f'attacked_{dim}'] = attacked_scores[f'protected_{dim}']
                        video_scores[f'attacked_diff_{dim}'] = attacked_scores[f'diff_{dim}']

            # 检查是否为placeholder分数（即所有分数均为0.0）
            is_placeholder = True
            for dim in self.dimensions:
                if video_scores.get(f'original_{dim}', 0.0) != 0.0 or \
                   video_scores.get(f'protected_{dim}', 0.0) != 0.0 or \
                   video_scores.get(f'diff_{dim}', 0.0) != 0.0:
                    is_placeholder = False
                    break

            if is_placeholder:
                print(f"警告: 视频 {i} 的VBench分数为占位符（全为0.0），请检查VBench配置或输入文件。")

            print(f"视频 {i} 的评分结果: {video_scores}")

            # 存储每个维度的分数
            for dim in self.dimensions:
                orig_score = video_scores.get(f'original_{dim}', 0.0)
                prot_score = video_scores.get(f'protected_{dim}', 0.0)
                diff_score = video_scores.get(f'diff_{dim}', 0.0)

                all_scores[f'original_{dim}'].append(orig_score)
                all_scores[f'protected_{dim}'].append(prot_score)
                all_scores[f'diff_{dim}'].append(diff_score)

                print(f"  {dim}: 原始={orig_score:.4f}, 保护={prot_score:.4f}, 差值={diff_score:.4f}")
                
                # 如果有攻击分数，也存储
                if f'attacked_{dim}' in video_scores:
                    attack_score = video_scores.get(f'attacked_{dim}', 0.0)
                    attack_diff = video_scores.get(f'attacked_diff_{dim}', 0.0)
                    
                    all_scores[f'attacked_{dim}'].append(attack_score)
                    all_scores[f'attacked_diff_{dim}'].append(attack_diff)
                    
                    print(f"    攻击后={attack_score:.4f}, 攻击差值={attack_diff:.4f}")

        # 计算聚合统计
        aggregated = {}
        print(f"\n计算聚合统计...")

        # 处理基本分数类型
        for score_type in ['original', 'protected', 'diff']:
            for dim in self.dimensions:
                key = f'{score_type}_{dim}'
                if key in all_scores:
                    scores = all_scores[key]
                    if scores:
                        avg_score = float(np.mean(scores))
                        aggregated[f'{key}'] = avg_score
                        print(f"  {key}: 平均={avg_score:.4f}")

                        # 检查聚合后是否全为0.0（即批量全为placeholder）
                        if all(s == 0.0 for s in scores):
                            print(f"警告: {key} 的所有分数均为0.0，可能为占位符结果。")
                    else:
                        aggregated[f'{key}'] = 0.0
                        print(f"  {key}: 无有效数据")
        
        # 处理攻击相关分数（如果存在）
        for score_type in ['attacked', 'attacked_diff']:
            for dim in self.dimensions:
                key = f'{score_type}_{dim}'
                if key in all_scores:
                    scores = all_scores[key]
                    if scores:
                        avg_score = float(np.mean(scores))
                        aggregated[f'{key}'] = avg_score
                        print(f"  {key}: 平均={avg_score:.4f}")
                    else:
                        aggregated[f'{key}'] = 0.0
                        print(f"  {key}: 无有效数据")

        print(f"VBench批量评估完成，返回 {len(aggregated)} 个聚合指标")
        return aggregated


class FVDMetric(VideoQualityMetric):
    """
    Fréchet Video Distance (FVD) Metric

    Measures the distance between distributions of real and generated videos
    using I3D (Inflated 3D ConvNet) features. Uses the same Fréchet formula as FID:
    FVD = ||mu_r - mu_g||^2 + Tr(Sigma_r + Sigma_g - 2*sqrt(Sigma_r @ Sigma_g)).

    Expects video tensors in [0, 1], shape [T, C, H, W] or [B, T, C, H, W].
    I3D is loaded from HuggingFace (flateon/FVD-I3D-torchscript) or from local path.
    """

    def __init__(self, i3d_model_path: Optional[str] = None, i3d_batch_size: int = 16, **kwargs):
        super().__init__(**kwargs)
        self.i3d_model_path = i3d_model_path
        self.i3d_batch_size = i3d_batch_size
        self.feature_extractor = None
        self._load_model()

    def _load_model(self):
        """Load I3D feature extractor from local path or HuggingFace."""
        print("Loading FVD I3D feature extractor...")
        model_path = self.i3d_model_path
        if not model_path or not os.path.isfile(model_path):
            try:
                from huggingface_hub import hf_hub_download
                model_path = hf_hub_download(
                    repo_id="flateon/FVD-I3D-torchscript",
                    filename="i3d_torchscript.pt",
                )
            except ImportError:
                print("FVD requires either: (1) pip install huggingface_hub, or (2) set i3d_model_path to local i3d_torchscript.pt")
                self.feature_extractor = None
                return
        if not os.path.isfile(model_path):
            print("FVD I3D model file not found: " + str(model_path))
            self.feature_extractor = None
            return
        self.feature_extractor = torch.jit.load(model_path, map_location=self.device).eval().to(self.device)
        print("FVD I3D model loaded successfully")

    def _preprocess_for_i3d(self, video: torch.Tensor) -> torch.Tensor:
        """Convert video to I3D input: [B, 3, I3D_NUM_FRAMES, I3D_SPATIAL_SIZE, I3D_SPATIAL_SIZE] in [0,1]."""
        if video.dim() == 4:
            video = video.unsqueeze(0)
        # Input is [B, T, C, H, W]; I3D needs [B, C, T, H, W]
        video = video.permute(0, 2, 1, 3, 4)
        B, C, T, H, W = video.shape
        if C != 3:
            print("FVD expects 3 channels; got " + str(C) + ", using first 3 or padding")
            video = video[:, :3] if C >= 3 else F.pad(video, (0, 0, 0, 0, 0, 0, 0, 3 - C))
        # Sample or pad to I3D_NUM_FRAMES
        if T != I3D_NUM_FRAMES:
            if T >= I3D_NUM_FRAMES:
                indices = torch.linspace(0, T - 1, I3D_NUM_FRAMES, device=video.device).long()
                video = video[:, :, indices, :, :]
            else:
                repeat = (I3D_NUM_FRAMES + T - 1) // T
                video = video.repeat(1, 1, repeat, 1, 1)[:, :, :I3D_NUM_FRAMES]
        # Resize to 224x224 (trilinear for 5D)
        if H != I3D_SPATIAL_SIZE or W != I3D_SPATIAL_SIZE:
            video = F.interpolate(
                video, size=(I3D_NUM_FRAMES, I3D_SPATIAL_SIZE, I3D_SPATIAL_SIZE),
                mode="trilinear", align_corners=False,
            )
        video = video.clamp(0.0, 1.0).to(self.device)
        return video

    def _extract_features(self, video_tensor: torch.Tensor) -> torch.Tensor:
        """Extract I3D features for one or more videos. Returns [N, 400]."""
        if self.feature_extractor is None:
            raise RuntimeError("FVD I3D model not loaded; cannot extract features")
        x = self._preprocess_for_i3d(video_tensor)
        with torch.no_grad():
            features = self.feature_extractor(x, rescale=True, resize=True, return_features=True)
        return features

    def _extract_features_batched(self, video_tensor: torch.Tensor) -> np.ndarray:
        """Extract I3D features in batches to avoid OOM. video_tensor [B, T, C, H, W] -> [B, 400] numpy."""
        B = video_tensor.size(0)
        all_feats = []
        for start in range(0, B, self.i3d_batch_size):
            end = min(start + self.i3d_batch_size, B)
            batch = video_tensor[start:end]
            feats = self._extract_features(batch)
            all_feats.append(feats.cpu().numpy())
        return np.concatenate(all_feats, axis=0)

    def _compute_fvd_from_stats(
        self,
        mu_real: np.ndarray,
        sigma_real: np.ndarray,
        mu_gen: np.ndarray,
        sigma_gen: np.ndarray,
    ) -> float:
        """Fréchet distance: ||mu_r - mu_g||^2 + Tr(Sigma_r + Sigma_g - 2*sqrt(Sigma_r @ Sigma_g))."""
        diff = mu_real - mu_gen
        term1 = np.sum(diff ** 2)
        covprod = sigma_real @ sigma_gen
        covmean, _ = linalg.sqrtm(covprod, disp=False)
        if np.iscomplexobj(covmean):
            covmean = covmean.real
        term2 = np.trace(sigma_real + sigma_gen - 2 * covmean)
        return float(term1 + term2)

    def _compute_fvd(self, real_features: np.ndarray, gen_features: np.ndarray) -> float:
        """Compute FVD between two feature matrices [N, D] and [M, D]."""
        mu_real = np.mean(real_features, axis=0)
        mu_gen = np.mean(gen_features, axis=0)
        sigma_real = np.cov(real_features, rowvar=False)
        sigma_gen = np.cov(gen_features, rowvar=False)
        n_r, n_g = real_features.shape[0], gen_features.shape[0]
        if n_r < 2 or n_g < 2:
            return float(np.sum((mu_real - mu_gen) ** 2))
        eps = 1e-6
        sigma_real += np.eye(sigma_real.shape[0]) * eps
        sigma_gen += np.eye(sigma_gen.shape[0]) * eps
        return self._compute_fvd_from_stats(mu_real, sigma_real, mu_gen, sigma_gen)

    def compute(
        self,
        original_video: torch.Tensor,
        protected_video: torch.Tensor,
        **kwargs,
    ) -> float:
        """
        FVD for a single video pair. With one sample per distribution, covariance is
        degenerate; returns squared L2 distance between I3D feature vectors.
        """
        if self.feature_extractor is None:
            print("FVD I3D model not loaded; cannot compute FVD")
            return float("nan")
        orig_f = self._extract_features(original_video).cpu().numpy()
        prot_f = self._extract_features(protected_video).cpu().numpy()
        return self._compute_fvd(orig_f, prot_f)

    def _extract_features_from_list(self, video_list: List[torch.Tensor]) -> np.ndarray:
        """Extract I3D features from a list of videos [T, C, H, W] each; returns [N, 400] numpy. Uses i3d_batch_size per batch."""
        all_feats = []
        for start in range(0, len(video_list), self.i3d_batch_size):
            end = min(start + self.i3d_batch_size, len(video_list))
            batch = video_list[start:end]
            preprocessed = []
            for v in batch:
                if v.dim() == 4:
                    v = v.unsqueeze(0)
                preprocessed.append(self._preprocess_for_i3d(v))
            stacked = torch.cat(preprocessed, dim=0)
            with torch.no_grad():
                feats = self.feature_extractor(stacked, rescale=True, resize=True, return_features=True)
            all_feats.append(feats.cpu().numpy())
        return np.concatenate(all_feats, axis=0)

    def compute_multiple(
        self,
        original_videos: Union[torch.Tensor, List[torch.Tensor]],
        protected_videos: Union[torch.Tensor, List[torch.Tensor]],
        **kwargs,
    ) -> Dict[str, Any]:
        """
        FVD between two sets of videos. Accepts either batched tensor [B, T, C, H, W]
        or list of tensors each [T, C, H, W] (for videos with different sizes).
        """
        if self.feature_extractor is None:
            print("FVD I3D model not loaded; cannot compute FVD")
            return {"fvd": float("nan"), "average_fvd": float("nan")}
        if isinstance(original_videos, (list, tuple)):
            orig_feats = self._extract_features_from_list(list(original_videos))
            prot_feats = self._extract_features_from_list(list(protected_videos))
        else:
            orig_feats = self._extract_features_batched(original_videos)
            prot_feats = self._extract_features_batched(protected_videos)
        fvd = self._compute_fvd(orig_feats, prot_feats)
        return {
            "fvd": fvd,
            "average_fvd": fvd,
        }

class TemporalConsistencyMetric(VideoQualityMetric):
    """
    Temporal Consistency Metric
    
    Measures the consistency of objects and features across video frames.
    """
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def compute(self, 
                original_video: torch.Tensor,
                protected_video: torch.Tensor,
                **kwargs) -> Dict[str, float]:
        """
        Compute temporal consistency metrics
        
        Args:
            original_video: Original video tensor [T, C, H, W]
            protected_video: Protected video tensor [T, C, H, W]
            **kwargs: Additional parameters
            
        Returns:
            Dictionary of temporal consistency scores
        """
        
        # Compute scores for both videos and compare
        orig_scores = {
            "pixel_consistency": self._compute_pixel_consistency(original_video),
            "feature_consistency": self._compute_feature_consistency(original_video),
            "warping_error": self._compute_warping_error(original_video)
        }
        
        prot_scores = {
            "pixel_consistency": self._compute_pixel_consistency(protected_video),
            "feature_consistency": self._compute_feature_consistency(protected_video),
            "warping_error": self._compute_warping_error(protected_video)
        }
        
        # Return comparison scores
        scores = {}
        for key in orig_scores:
            scores[f'original_{key}'] = orig_scores[key]
            scores[f'protected_{key}'] = prot_scores[key]
            scores[f'difference_{key}'] = orig_scores[key] - prot_scores[key]
        
        return scores
    
    def compute_multiple(self, 
                        original_videos: torch.Tensor,
                        protected_videos: torch.Tensor,
                        **kwargs) -> Dict[str, Any]:
        """
        Compute temporal consistency metrics for multiple video pairs
        
        Args:
            original_videos: Original videos tensor [B, T, C, H, W] in [0, 1] range
            protected_videos: Protected videos tensor [B, T, C, H, W] in [0, 1] range
            **kwargs: Additional parameters
            
        Returns:
            Dictionary with aggregated temporal consistency scores
        """
        batch_size = original_videos.size(0)
        all_scores = []
        
        for i in range(batch_size):
            # Extract single video from batch [T, C, H, W]
            orig_video = original_videos[i]
            prot_video = protected_videos[i]
            
            # Compute temporal consistency scores for this video pair
            scores = self.compute(orig_video, prot_video, **kwargs)
            all_scores.append(scores)
        
        # Aggregate results
        aggregated = {}
        if all_scores:
            for key in all_scores[0].keys():
                values = [score[key] for score in all_scores]
                aggregated[key] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values))
                }
        
        return aggregated
    
    def _compute_pixel_consistency(self, video_tensor: torch.Tensor) -> float:
        """Compute pixel-level temporal consistency"""
        with torch.no_grad():
            pixel_diffs = []
            for i in range(len(video_tensor) - 1):
                diff = torch.mean((video_tensor[i] - video_tensor[i+1])**2)
                pixel_diffs.append(diff.item())
            
            consistency = 1.0 - np.mean(pixel_diffs)
            return max(0.0, consistency)
    
    def _compute_feature_consistency(self, video_tensor: torch.Tensor) -> float:
        """Compute feature-level temporal consistency"""
        # Placeholder implementation using simple features
        with torch.no_grad():
            feature_diffs = []
            for i in range(len(video_tensor) - 1):
                # Use mean and std as simple features
                feat1 = torch.cat([
                    torch.mean(video_tensor[i], dim=[1, 2]),
                    torch.std(video_tensor[i], dim=[1, 2])
                ])
                feat2 = torch.cat([
                    torch.mean(video_tensor[i+1], dim=[1, 2]),
                    torch.std(video_tensor[i+1], dim=[1, 2])
                ])
                
                diff = torch.mean((feat1 - feat2)**2)
                feature_diffs.append(diff.item())
            
            consistency = 1.0 - np.mean(feature_diffs)
            return max(0.0, consistency)
    
    def _compute_warping_error(self, video_tensor: torch.Tensor) -> float:
        """Compute warping error (motion compensation error)"""
        # Simplified optical flow-based warping error
        with torch.no_grad():
            warping_errors = []
            for i in range(len(video_tensor) - 1):
                # Simple frame difference as proxy for warping error
                error = torch.mean(torch.abs(video_tensor[i] - video_tensor[i+1]))
                warping_errors.append(error.item())
            
            # Lower error is better, so we invert it
            avg_error = np.mean(warping_errors)
            return max(0.0, 1.0 - avg_error)