from abc import ABC, abstractmethod
import torch
import torch.nn as nn
from typing import Dict, Any, Optional, List, Tuple, Union
import numpy as np
from PIL import Image
import os
import sys
import time
from contextlib import nullcontext
from diffusers.utils import export_to_video
from image_utils import pt_to_pil



class I2VModelBase(ABC):
    """图像到视频模型基类 - 简化版本"""
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = "cuda",
        **kwargs
    ):
        """
        Args:
            model_path: 模型路径或HuggingFace模型ID
            device: 计算设备
            **kwargs: 其他配置参数
        """
        self.model_path = model_path
        self.device = device
        
        # 基础配置
        self.frame_rate = kwargs.get('frame_rate', 12)
        self.num_frames = kwargs.get('num_frames', 60)
        self.height = kwargs.get('height', 480)
        self.width = kwargs.get('width', 832)
        
        # 生成参数
        self.prompt = kwargs.get('prompt', '')
        self.negative_prompt = kwargs.get('negative_prompt', '')
        self.guidance_scale = kwargs.get('guidance_scale', 7.0)
        self.num_inference_steps = kwargs.get('num_inference_steps', 40)
        self.seed = kwargs.get('seed', 42)
        
        # 保存其他配置参数
        self.config = kwargs
        self.pipeline = None
        self.is_loaded = False
        
        self._setup_model()
    
    @abstractmethod
    def _setup_model(self):
        """设置和加载模型pipeline"""
        pass
    
    @abstractmethod
    def generate_video(
        self,
        images: torch.Tensor,
        **kwargs
    ) -> torch.Tensor:
        """
        从图像张量生成视频张量
        
        Args:
            images: 输入图像张量 [B, C, H, W]，范围[0,1]
            **kwargs: 可覆盖初始化时设置的参数
            
        Returns:
            生成的视频张量 [B, T, C, H, W]，范围[0,1]
        """
        pass

class SkyreelModel(I2VModelBase):
    """SkyReels模型实现，直接使用本地SkyReels-V2官方代码"""
    
    def __init__(self, **kwargs):
        # SkyReels模型特定配置
        model_path = kwargs.get('model_path')
        if model_path is None or model_path == "":
            # 使用本地可用的模型
            self.model_id = "Skywork/SkyReels-V2-I2V-1.3B-540P"
        else:
            self.model_id = model_path
            
        # 根据模型ID自动设置分辨率
        if "720P" in self.model_id:
            self.height, self.width = 720, 1280
        else:  # 540P
            self.height, self.width = 544, 960
            
        # 设置SkyReels模型默认参数
        kwargs.setdefault('frame_rate', 20)
        kwargs.setdefault('num_frames', 49)
        kwargs.setdefault('height', self.height)
        kwargs.setdefault('width', self.width)
        kwargs.setdefault('guidance_scale', 6.0)
        kwargs.setdefault('num_inference_steps', 30)
        kwargs.setdefault('shift', 8.0)
        kwargs.setdefault('prompt', '')
        kwargs.setdefault('seed', 42)
        
        # SkyReels特有参数
        self.use_usp = kwargs.get('use_usp', False)
        self.offload = kwargs.get('offload', True)
        self.prompt_enhancer_enabled = kwargs.get('prompt_enhancer', False)
        
        # 默认负面提示词
        self.default_negative_prompt = "Bright tones, overexposed, static, blurred details, subtitles, style, works, paintings, images, static, overall gray, worst quality, low quality, JPEG compression residue, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn faces, deformed, disfigured, misshapen limbs, fused fingers, still picture, messy background, three legs, many people in the background, walking backwards"
        
        super().__init__(**kwargs)
    
    def _setup_model(self):
        """设置SkyReels模型pipeline - 使用本地SkyReels-V2实现"""
        import sys
        import os
        
        # 添加SkyReels-V2路径到Python路径
        skyreels_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'SkyReels-V2')
        absolute_skyreels_path = os.path.abspath(skyreels_path)
        if not os.path.exists(absolute_skyreels_path):
            print(f"❌ SkyReels-V2路径不存在: {absolute_skyreels_path}")
            self.is_loaded = False
            return
            
        sys.path.insert(0, absolute_skyreels_path)
        print(f"✅ SkyReels-V2路径已添加: {absolute_skyreels_path}")
        
        print(f"正在加载SkyReels模型: {self.model_id}")
        
        # 导入SkyReels-V2模块
        from skyreels_v2_infer.modules import download_model
        from skyreels_v2_infer.pipelines import Image2VideoPipeline
        
        # 下载并获取模型路径
        model_path = download_model(self.model_id)
        print(f"✅ 模型路径: {model_path}")
        
        # 初始化pipeline
        self.pipeline = Image2VideoPipeline(
            model_path=model_path,
            dit_path=model_path,
            use_usp=self.use_usp,
            offload=self.offload
        )
        
        self.is_loaded = True
        print(f"✅ SkyReels Pipeline初始化成功")
    
    def generate_video(
        self,
        images: torch.Tensor,
        **kwargs
    ) -> torch.Tensor:
        """使用SkyReels pipeline生成视频"""
        
        if not self.is_loaded or self.pipeline is None:
            raise RuntimeError("SkyReels模型未正确加载")
            
        return self._generate_with_pipeline(images, **kwargs)
    
    def _generate_with_pipeline(self, images: torch.Tensor, **kwargs) -> torch.Tensor:
        """使用SkyReels-V2 pipeline生成视频"""
        prompt = kwargs.get('prompt', self.prompt)
        negative_prompt = kwargs.get('negative_prompt', self.negative_prompt)
        guidance_scale = kwargs.get('guidance_scale', self.guidance_scale)
        num_inference_steps = kwargs.get('num_inference_steps', self.num_inference_steps)
        shift = kwargs.get('shift', self.config.get('shift', 8.0))
        seed = kwargs.get('seed', self.seed)
        num_frames = kwargs.get('num_frames', self.num_frames)
        
        batch_size = images.size(0)
        all_videos = []
        
        for b in range(batch_size):
            # 转换为PIL图像
            pil_image = pt_to_pil(images[b]).convert("RGB")
            
            # 使用SkyReels-V2官方参数生成视频
            generation_kwargs = {
                "prompt": prompt,
                "negative_prompt": negative_prompt,
                "image": pil_image,
                "num_frames": num_frames,
                "num_inference_steps": num_inference_steps,
                "guidance_scale": guidance_scale,
                "shift": shift,
                "generator": torch.Generator(device="cuda" if torch.cuda.is_available() else "cpu").manual_seed(seed + b),
                "height": self.height,
                "width": self.width,
            }
            
            print(f"正在生成视频 {b+1}/{batch_size}...")
            start_time = time.time()
            
            # 确保图像格式正确
            if pil_image.mode != 'RGB':
                pil_image = pil_image.convert('RGB')
            
            generation_kwargs["image"] = pil_image
            
            # 生成视频
            with torch.no_grad():
                video_frames = self.pipeline(**generation_kwargs)[0]
                    
            print(f"✅ 视频 {b+1} 生成完成，用时: {time.time() - start_time:.1f}秒")
            
            # 转换回张量
            frames_tensor = []
            for frame in video_frames:
                if isinstance(frame, np.ndarray):
                    frame_tensor = torch.from_numpy(frame).permute(2, 0, 1).float() / 255.0
                else:
                    # PIL Image
                    frame_array = np.array(frame)
                    frame_tensor = torch.from_numpy(frame_array).permute(2, 0, 1).float() / 255.0
                frames_tensor.append(frame_tensor)
            
            video_tensor = torch.stack(frames_tensor)
            all_videos.append(video_tensor)
            
            # Clear GPU cache after each video generation
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        return torch.stack(all_videos).to(self.device)


class WAN22Model(I2VModelBase):
    """Wan2.2 TI2V本地模型实现，使用本地Wan2.2代码"""
    
    def __init__(self, **kwargs):
        # Wan2.2模型特定配置
        model_path = kwargs.get('model_path')
        if model_path is None or model_path == "":
            self.checkpoint_dir = "/data_sde/lxf/Wan2.2/Wan2.2-TI2V-5B"
        else:
            self.checkpoint_dir = model_path
            
        # 设置Wan2.2模型默认参数
        kwargs.setdefault('frame_rate', 16)
        kwargs.setdefault('num_frames', 41)
        kwargs.setdefault('height', 704)
        kwargs.setdefault('width', 1280)
        kwargs.setdefault('guidance_scale', 5.0)
        kwargs.setdefault('num_inference_steps', 30)
        kwargs.setdefault('sample_shift', 5.0)
        kwargs.setdefault('prompt', '')
        kwargs.setdefault('seed', 42)
        
        # 保存高级参数
        self.sample_shift = kwargs.get('sample_shift', 5.0)
        self.max_area = kwargs.get('max_area', 704 * 1280)
        
        # 设备配置
        self.device_id = kwargs.get('device_id', 0)
        
        super().__init__(**kwargs)
    
    def _setup_model(self):
        """设置Wan2.2 TI2V模型pipeline"""
        # 添加Wan2.2路径到Python路径
        absolute_wan_path = "/data_sde/lxf/Wan2.2"
        
        if not os.path.exists(absolute_wan_path):
            print(f"错误: Wan2.2路径不存在: {absolute_wan_path}")
            self.is_loaded = False
            return
            
        if absolute_wan_path not in sys.path:
            sys.path.insert(0, absolute_wan_path)
        print(f"Wan2.2路径: {absolute_wan_path}")
        
        # 检查checkpoint目录
        if not os.path.exists(self.checkpoint_dir):
            print(f"错误: 模型权重目录不存在: {self.checkpoint_dir}")
            self.is_loaded = False
            return
        
        print(f"正在加载Wan2.2 TI2V模型: {self.checkpoint_dir}")
        
        # 导入Wan2.2模块
        import wan
        from wan.configs import WAN_CONFIGS, SIZE_CONFIGS, MAX_AREA_CONFIGS
        
        # 获取配置
        task = "ti2v-5B"
        cfg = WAN_CONFIGS[task]
        
        # 创建WanTI2V pipeline
        self.pipeline = wan.WanTI2V(
            config=cfg,
            checkpoint_dir=self.checkpoint_dir,
            device_id=self.device_id,
            rank=0,
            t5_fsdp=False,
            dit_fsdp=False,
            use_sp=False,
            t5_cpu=False,
            init_on_cpu=False,  # 将DiT模型加载到GPU
            convert_model_dtype=True,  # 转换模型dtype为bfloat16，确保bias也是bfloat16
        )
        
        # 保存配置信息
        self.SIZE_CONFIGS = SIZE_CONFIGS
        self.MAX_AREA_CONFIGS = MAX_AREA_CONFIGS
        
        self.is_loaded = True
        print(f"✅ Wan2.2 TI2V模型加载成功")
    
    def generate_video(
        self,
        images: torch.Tensor,
        **kwargs
    ) -> torch.Tensor:
        """使用Wan2.2 TI2V生成视频
        
        Args:
            images: 输入图像张量 [B, C, H, W]，范围[0,1]
            **kwargs: 可选参数
            
        Returns:
            生成的视频张量 [B, T, C, H, W]，范围[0,1]
        """
        
        if not self.is_loaded or self.pipeline is None:
            raise RuntimeError("Wan2.2模型未正确加载")
        
        prompt = kwargs.get('prompt', self.prompt)
        guidance_scale = kwargs.get('guidance_scale', self.guidance_scale)
        num_inference_steps = kwargs.get('num_inference_steps', self.num_inference_steps)
        num_frames = kwargs.get('num_frames', self.num_frames)
        sample_shift = kwargs.get('sample_shift', self.sample_shift)
        seed = kwargs.get('seed', self.seed)
        
        batch_size = images.size(0)
        all_videos = []
        
        for b in range(batch_size):
            # 转换为PIL图像
            pil_image = pt_to_pil(images[b])
            
            print(f"正在生成视频 {b+1}/{batch_size}...")
            start_time = time.time()
            
            # 准备尺寸配置
            size_key = f"{self.width}*{self.height}"
            if size_key not in self.SIZE_CONFIGS:
                size_key = "1280*704"
                print(f"警告: 尺寸 {self.width}*{self.height} 不支持，使用默认 {size_key}")
            
            # 使用Wan2.2 pipeline生成视频
            with torch.no_grad():
                video_tensor = self.pipeline.generate(
                    input_prompt=prompt,
                    img=pil_image,
                    size=self.SIZE_CONFIGS[size_key],
                    max_area=self.max_area,
                    frame_num=num_frames,
                    shift=sample_shift,
                    sample_solver='unipc',
                    sampling_steps=num_inference_steps,
                    guide_scale=guidance_scale,
                    seed=seed + b,
                    offload_model=True
                )
            
            # video_tensor 的形状是 [C, T, H, W]，需要转换为 [T, C, H, W]
            # 范围 [-1, 1]，需要转换到 [0, 1]
            video_tensor = video_tensor.permute(1, 0, 2, 3)  # [C, T, H, W] -> [T, C, H, W]
            video_tensor = (video_tensor + 1.0) / 2.0
            video_tensor = video_tensor.clamp(0, 1)
            
            all_videos.append(video_tensor)
            
            print(f"✅ 视频 {b+1} 生成完成，用时: {time.time() - start_time:.1f}秒，形状: {video_tensor.shape}")
            
            # Clear GPU cache after each video generation
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        # 返回 [B, T, C, H, W]
        return torch.stack(all_videos).to(self.device)


class SVDModel(I2VModelBase):
    """Stable Video Diffusion (SVD)，diffusers StableVideoDiffusionPipeline，无文本仅图像条件。"""

    def __init__(self, **kwargs):
        self.model_path = kwargs.get("model_path")
        kwargs.setdefault("frame_rate", 7)
        kwargs.setdefault("num_frames", 25)
        kwargs.setdefault("height", 576)
        kwargs.setdefault("width", 1024)
        kwargs.setdefault("num_inference_steps", 30)
        kwargs.setdefault("guidance_scale", 1.0)
        kwargs.setdefault("prompt", "")
        kwargs.setdefault("negative_prompt", "")
        super().__init__(**kwargs)

    def _setup_model(self):
        from diffusers import StableVideoDiffusionPipeline
        hub_id = "stabilityai/stable-video-diffusion-img2vid-xt"
        model_id = hub_id
        use_local = False
        if self.model_path and isinstance(self.model_path, str) and os.path.exists(self.model_path):
            model_id = self.model_path
            if model_id.endswith(".safetensors"):
                use_local = True
            elif os.path.isdir(model_id):
                snapshots_dir = os.path.join(model_id, "snapshots")
                if os.path.isdir(snapshots_dir):
                    revs = sorted(os.listdir(snapshots_dir))
                    if revs:
                        model_id = os.path.join(snapshots_dir, revs[0])
                    use_local = True
                else:
                    use_local = os.path.isfile(os.path.join(model_id, "model_index.json"))
        else:
            hub_dir = os.environ.get("HF_HOME") or os.path.expanduser(os.path.join("~", ".cache", "huggingface", "hub"))
            cache_dir = os.path.join(hub_dir, "models--stabilityai--stable-video-diffusion-img2vid-xt")
            snapshots_dir = os.path.join(cache_dir, "snapshots")
            if os.path.isdir(snapshots_dir):
                revs = sorted(os.listdir(snapshots_dir))
                if revs:
                    model_id = os.path.join(snapshots_dir, revs[0])
                    use_local = True
        kwargs = {"torch_dtype": torch.float16, "variant": "fp16"}
        if use_local:
            kwargs["local_files_only"] = True
        self.pipeline = StableVideoDiffusionPipeline.from_pretrained(model_id, **kwargs)
        self.pipeline = self.pipeline.to(self.device)
        if torch.cuda.is_available():
            self.pipeline.enable_model_cpu_offload()
        self.is_loaded = True

    def generate_video(self, images: torch.Tensor, **kwargs) -> torch.Tensor:
        if not self.is_loaded or self.pipeline is None:
            raise RuntimeError("SVD 模型未正确加载")
        nf = kwargs.get("num_frames", self.num_frames)
        seed = kwargs.get("seed", self.seed)
        all_videos = []
        for b in range(images.size(0)):
            pil = pt_to_pil(images[b]).convert("RGB").resize((self.width, self.height))
            gen = torch.Generator(device=self.device).manual_seed(seed + b)
            with torch.no_grad():
                out = self.pipeline(
                    pil, height=self.height, width=self.width, num_frames=nf,
                    decode_chunk_size=8, generator=gen
                )
            frames = out.frames[0]
            tensors = []
            for f in frames:
                arr = np.array(f)
                if arr.ndim == 2:
                    arr = np.stack([arr] * 3, axis=-1)
                tensors.append(torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0)
            all_videos.append(torch.stack(tensors))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return torch.stack(all_videos).to(self.device)


class CogVideoXModel(I2VModelBase):
    """CogVideoX 图生视频，diffusers CogVideoXImageToVideoPipeline (THUDM/CogVideoX1.5-5b-I2V)。"""

    def __init__(self, **kwargs):
        self.model_path = kwargs.get("model_path")
        kwargs.setdefault("frame_rate", 16)
        kwargs.setdefault("num_frames", 33)
        kwargs.setdefault("guidance_scale", 6.0)
        kwargs.setdefault("num_inference_steps", 40)
        kwargs.setdefault("negative_prompt", "")
        super().__init__(**kwargs)

    def _setup_model(self):
        from diffusers import CogVideoXImageToVideoPipeline
        model_id = "checkpoints/cogvideox1.5-5b-i2v"
        use_local = True

        kwargs = {"torch_dtype": torch.bfloat16}
        if use_local:
            kwargs["local_files_only"] = True
        self.pipeline = CogVideoXImageToVideoPipeline.from_pretrained(model_id, **kwargs)
        self.pipeline = self.pipeline.to(self.device)
        # self.pipeline.vae.to(dtype=torch.float32)
        self.pipeline.vae.enable_tiling()
        self.pipeline.vae.enable_slicing()
        if torch.cuda.is_available():
            self.pipeline.enable_model_cpu_offload()
        self.is_loaded = True

    def generate_video(self, images: torch.Tensor, **kwargs) -> torch.Tensor:
        if not self.is_loaded or self.pipeline is None:
            raise RuntimeError("CogVideoX 模型未正确加载")
        prompt = kwargs.get("prompt", self.prompt)
        neg = kwargs.get("negative_prompt", self.negative_prompt)
        nf = kwargs.get("num_frames", self.num_frames)
        nsteps = kwargs.get("num_inference_steps", self.num_inference_steps)
        gs = kwargs.get("guidance_scale", self.guidance_scale)
        seed = kwargs.get("seed", self.seed)
        all_videos = []
        for b in range(images.size(0)):
            pil = pt_to_pil(images[b]).convert("RGB")
            gen = torch.Generator(device=self.device).manual_seed(seed + b)
            with torch.no_grad():
                out = self.pipeline(
                    image=pil, prompt=prompt, negative_prompt=neg,
                    num_frames=nf,
                    num_inference_steps=nsteps, guidance_scale=gs, generator=gen
                )
            frames = out.frames[0]
            tensors = []
            for f in frames:
                arr = np.array(f)
                if arr.ndim == 2:
                    arr = np.stack([arr] * 3, axis=-1)
                tensors.append(torch.from_numpy(arr).permute(2, 0, 1).float() / 255.0)
            all_videos.append(torch.stack(tensors))
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return torch.stack(all_videos).to(self.device)


