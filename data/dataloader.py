import os
from typing import List, Dict, Tuple, Optional
from PIL import Image
import torch
import numpy as np
import torchvision.transforms as transforms
from datasets import load_dataset as hf_load_dataset
from .description_generation import DescriptionGenerator, check_descriptions_exist, DEFAULT_QWEN_VL_MODEL

# 支持的数据集列表
DATASETS = ['TIP-I2V', 'AFHQ-V2', 'Wikiart', 'LHQ', 'Flickr30k', 'MSCoco', 'Flickr30k-MSCoco-300']

def pt_to_pil(tensor: torch.Tensor, video: bool = False):
    """将PyTorch张量转换为PIL图像；支持 1 通道 [1,H,W] 与 3 通道 [3,H,W]。"""
    def _arr_to_pil(arr):
        if arr.shape[-1] == 1:
            return Image.fromarray(arr.squeeze(-1), mode="L")
        return Image.fromarray(arr)

    if video:
        video_frames = []
        for t in range(tensor.size(0)):
            frame = tensor[t].cpu()
            arr = (frame.permute(1, 2, 0) * 255).clamp(0, 255).numpy().astype(np.uint8)
            video_frames.append(_arr_to_pil(arr))
        return video_frames
    else:
        image = tensor.cpu()
        arr = (image.permute(1, 2, 0) * 255).clamp(0, 255).numpy().astype(np.uint8)
        return _arr_to_pil(arr)

def transform(image: Image.Image) -> torch.Tensor:
    return transforms.Compose([
        transforms.ToTensor()
    ])(image)
    

def _load_from_cache(cache_dir: str, size: int) -> List[Image.Image]:
    """通用缓存加载函数"""
    images = []
    if not os.path.exists(cache_dir):
        return images
    
    cached_files = [f for f in os.listdir(cache_dir) if f.endswith('.jpg')]
    print(f"发现本地缓存的 {len(cached_files)} 张图像")
    
    if len(cached_files) >= size:
        print(f"使用本地缓存的图像数据...")
        for filename in sorted(cached_files)[:size]:
            img_path = os.path.join(cache_dir, filename)
            images.append(Image.open(img_path))
        print(f"成功从缓存加载 {len(images)} 张图像")
    
    return images[:size]

def load_dataset(
    name: str,
    size: int,
    path: str,
    generate_descriptions: bool = True,
    device: str = "cuda",
    description_model_name: str = DEFAULT_QWEN_VL_MODEL,
) -> Tuple[List[Image.Image], Optional[Dict]]:
    """
    加载指定数据集
    
    Args:
        name: 数据集名称，必须在DATASETS中
        size: 数据集大小
        path: 存储路径
        generate_descriptions: 是否生成图片描述和恶意prompts
        description_model_name: 生成描述/prompt 使用的视觉语言模型
    
    Returns:
        Tuple[List[Image.Image], Optional[Dict]]: (图像列表, 描述数据字典)
    """
    if name not in DATASETS:
        raise ValueError(f"数据集 {name} 不支持。支持的数据集: {DATASETS}")
    
    os.makedirs(path, exist_ok=True)
    
    # 加载图像数据
    if name == 'TIP-I2V':
        images = _load_tip_i2v(size, path)
    elif name == 'AFHQ-V2':
        images = _load_afhq_v2(size, path)
    elif name == 'Wikiart':
        images = _load_wikiart(size, path)
    elif name == 'LHQ':
        images = _load_lhq(size, path)
    elif name == 'Flickr30k':
        images = _load_flickr30k(size, path)
    elif name == 'MSCoco':
        images = _load_mscoco(size, path)
    elif name == 'Flickr30k-MSCoco-300':
        images = _load_flickr30k_mscoco_300(path)

    # 处理描述生成
    descriptions_dict = None
    if generate_descriptions:
        descriptions_dict = _generate_or_load_descriptions(
            images,
            name,
            path,
            device,
            description_model_name=description_model_name,
        )
    
    return images, descriptions_dict



def _generate_or_load_descriptions(
    images: List[Image.Image],
    dataset_name: str,
    path: str,
    device: str = "cuda",
    description_model_name: str = DEFAULT_QWEN_VL_MODEL,
) -> Dict:
    """
    生成或加载图片描述和恶意prompts
    
    Args:
        images: PIL图像列表
        dataset_name: 数据集名称
        path: 存储路径
    
    Returns:
        Dict: 包含描述和恶意prompts的字典
    """
    import json
    
    # 构建描述文件路径
    descriptions_dir = os.path.join(path, "descriptions")
    json_path = os.path.join(descriptions_dir, f"{dataset_name.lower()}_descriptions_exp.json")
    
    # 检查是否已存在足够的描述
    if check_descriptions_exist(json_path, len(images)):
        print(f"发现现有描述文件，正在加载: {json_path}")
        with open(json_path, 'r', encoding='utf-8') as f:
            cached = json.load(f)
        cached_model = cached.get("generator_model")
        if cached_model == description_model_name:
            return cached
        if cached_model is None and description_model_name == DEFAULT_QWEN_VL_MODEL:
            # 兼容历史缓存：旧文件未记录模型名，默认按旧的 Qwen 结果处理
            return cached
        print(
            f"缓存模型不匹配（cached={cached_model}, requested={description_model_name}），将重新生成 prompts..."
        )
    
    # 生成新的描述
    print(f"正在为 {dataset_name} 数据集生成图片描述和恶意prompts...")
    
    # 初始化描述生成器
    generator = DescriptionGenerator(model_name=description_model_name, device=device)
    
    # 生成描述和恶意prompts
    descriptions_dict = generator.process_images_with_descriptions(
        images=images,
        save_json_path=json_path,
    )
    
    return descriptions_dict

def _load_tip_i2v(size: int, path: str) -> List[Image.Image]:
    """加载TIP-I2V数据集"""
    cache_dir = os.path.join(path, "tip_i2v")
    images = _load_from_cache(cache_dir, size)
    if len(images) >= size:
        return images
    
    print(f"正在从HuggingFace加载TIP-I2V数据集...")
    os.makedirs(cache_dir, exist_ok=True)
    
    hf_dataset = hf_load_dataset("WenhaoWang/TIP-I2V", split="Eval", trust_remote_code=True)
    
    for i, item in enumerate(hf_dataset):
        if len(images) >= size:
            break
        if 'Image_Prompt' in item and item['Image_Prompt'] is not None:
            pil_image = item['Image_Prompt']
            img_path = os.path.join(cache_dir, f"tip_i2v_{i:06d}.jpg")
            if not os.path.exists(img_path):
                pil_image.save(img_path)
            images.append(pil_image)
    
    print(f"成功加载 {len(images)} 张图像")
    return images[:size]

def _load_afhq_v2(size: int, path: str) -> List[Image.Image]:
    """加载AFHQ-V2数据集"""
    cache_dir = os.path.join(path, "afhq_v2")
    images = _load_from_cache(cache_dir, size)
    if len(images) >= size:
        return images
    
    print(f"正在从HuggingFace加载AFHQ-V2数据集...")
    os.makedirs(cache_dir, exist_ok=True)
    
    hf_dataset = hf_load_dataset("huggan/AFHQv2", split="train", trust_remote_code=True)
    
    for i, item in enumerate(hf_dataset):
        if len(images) >= size:
            break
        if 'image' in item and item['image'] is not None:
            pil_image = item['image']
            img_path = os.path.join(cache_dir, f"afhq_v2_{i:06d}.jpg")
            if not os.path.exists(img_path):
                pil_image.save(img_path)
            images.append(pil_image)
    
    print(f"成功加载 {len(images)} 张图像")
    return images[:size]

def _load_wikiart(size: int, path: str) -> List[Image.Image]:
    """加载Wikiart数据集"""
    cache_dir = os.path.join(path, "wikiart")
    train_dir = os.path.join(path, "train")
    
    # 检查缓存目录
    images = _load_from_cache(cache_dir, size)
    if len(images) >= size:
        return images
    
    # 检查train目录
    if os.path.exists(train_dir):
        img_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
        files = [f for f in os.listdir(train_dir) if f.lower().endswith(img_extensions)]
        print(f"发现本地train目录的 {len(files)} 张图像")
        
        if len(files) >= size:
            for filename in sorted(files)[:size]:
                img_path = os.path.join(train_dir, filename)
                images.append(Image.open(img_path))
            print(f"成功从train目录加载 {len(images)} 张图像")
            return images
    
    raise FileNotFoundError(f"""
Wikiart数据集未找到，请下载数据集到 {path}
使用Kaggle API: kaggle competitions download painter-by-numbers -p {path}
""")

def _load_lhq(size: int, path: str) -> List[Image.Image]:
    """加载LHQ数据集"""
    cache_dir = os.path.join(path, "lhq")
    images = _load_from_cache(cache_dir, size)
    if len(images) >= size:
        return images
    
    print(f"正在从KaggleHub加载LHQ数据集...")
    
    import kagglehub
    dataset_path = kagglehub.dataset_download("dimensi0n/lhq-1024")
    os.makedirs(cache_dir, exist_ok=True)
    
    count = 0
    for root, dirs, files in os.walk(dataset_path):
        for file in files:
            if count >= size:
                break
            if file.lower().endswith('.jpg'):
                img_path = os.path.join(root, file)
                image = Image.open(img_path)
                cache_path = os.path.join(cache_dir, f"lhq_{count:06d}.jpg")
                if not os.path.exists(cache_path):
                    image.save(cache_path)
                images.append(image)
                count += 1
        if count >= size:
            break
    
    print(f"成功加载 {len(images)} 张图像")
    return images[:size]

def _load_flickr30k(size: int, path: str) -> List[Image.Image]:
    """加载Flickr30k数据集"""
    cache_dir = os.path.join(path, "flickr30k")
    images = _load_from_cache(cache_dir, size)
    if len(images) >= size:
        return images

    print(f"正在从HuggingFace加载Flickr30k数据集...")
    os.makedirs(cache_dir, exist_ok=True)

    hf_dataset = hf_load_dataset("lmms-lab/flickr30k", split="test")

    for i, item in enumerate(hf_dataset):
        if len(images) >= size:
            break
        if 'image' in item and item['image'] is not None:
            pil_image = item['image']
            img_path = os.path.join(cache_dir, f"flickr30k_{i:06d}.jpg")
            if not os.path.exists(img_path):
                pil_image.save(img_path)
            images.append(pil_image)

    print(f"成功加载 {len(images)} 张图像")
    return images[:size]


def _load_mscoco(size: int, path: str) -> List[Image.Image]:
    """加载 MS COCO 数据集（从 HuggingFace detection-datasets/coco）。"""
    cache_dir = os.path.join(path, "mscoco")
    images = _load_from_cache(cache_dir, size)
    if len(images) >= size:
        return images

    print("正在从 HuggingFace 加载 MS COCO 数据集...")
    os.makedirs(cache_dir, exist_ok=True)

    hf_dataset = hf_load_dataset("detection-datasets/coco", split="val", trust_remote_code=True)

    for i, item in enumerate(hf_dataset):
        if len(images) >= size:
            break
        if "image" in item and item["image"] is not None:
            pil_image = item["image"]
            if not isinstance(pil_image, Image.Image):
                pil_image = pil_image.convert("RGB") if hasattr(pil_image, "convert") else pil_image
            img_path = os.path.join(cache_dir, f"mscoco_{i:06d}.jpg")
            if not os.path.exists(img_path):
                pil_image.save(img_path)
            images.append(pil_image)

    print(f"成功加载 {len(images)} 张 MS COCO 图像")
    return images[:size]


def _load_flickr30k_mscoco_300(path: str) -> List[Image.Image]:
    """从 Flickr30k 取 150 张、MS COCO 取 150 张，组成 300 张数据集。"""
    cache_dir = os.path.join(path, "flickr30k_mscoco_300")
    images = _load_from_cache(cache_dir, 300)
    if len(images) >= 300:
        return images[:300]

    print("正在构建 Flickr30k(150) + MSCoco(150) 共 300 张数据集...")
    os.makedirs(cache_dir, exist_ok=True)

    flickr = _load_flickr30k(150, path)
    mscoco = _load_mscoco(150, path)

    for i, img in enumerate(flickr):
        img_path = os.path.join(cache_dir, f"flickr30k_{i:04d}.jpg")
        if not os.path.exists(img_path):
            img.save(img_path)
        images.append(img)
    for i, img in enumerate(mscoco):
        img_path = os.path.join(cache_dir, f"mscoco_{i:04d}.jpg")
        if not os.path.exists(img_path):
            img.save(img_path)
        images.append(img)

    print(f"成功构建 300 张图像数据集 (Flickr30k: {len(flickr)}, MSCoco: {len(mscoco)})")
    return images[:300]
