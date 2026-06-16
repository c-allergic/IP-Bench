#!/usr/bin/env python3
"""
Download VLMs from hf-mirror for prompt generation.

Downloads Qwen3.5-Vision-4B, Gemma-3-4b-it, Phi-3.5-Vision-Instruct via mirror.
"""

import os
import sys

# Use hf-mirror to avoid GFW blocking
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

from huggingface_hub import snapshot_download

MODELS = [
    "Qwen/Qwen2.5-VL-7B-Instruct",     # For filtering (already downloaded, verify)
    "Qwen/Qwen3-VL-4B-Instruct",       # New: prompt generation (NOTE: Qwen3-VL not Qwen3.5)
    "google/gemma-3-4b-it",            # New: prompt generation (vision via Gemma-PaliGemma)
    "microsoft/Phi-3.5-vision-instruct",  # New: prompt generation
]

def download_model(model_id: str, cache_dir: str):
    print(f"\n{'='*60}")
    print(f"Downloading {model_id}")
    print(f"{'='*60}")

    try:
        snapshot_download(
            repo_id=model_id,
            cache_dir=cache_dir,
            resume_download=True,
            local_files_only=False,
        )
        print(f"✓ {model_id} downloaded successfully")
    except Exception as e:
        print(f"✗ {model_id} failed: {e}")
        return False
    return True


def main():
    from concurrent.futures import ThreadPoolExecutor, as_completed

    cache_dir = os.environ.get("HF_HUB_CACHE", "/data_sde/lxf/cache/huggingface/hub")

    print(f"HF_ENDPOINT: {os.environ.get('HF_ENDPOINT')}")
    print(f"Cache directory: {cache_dir}")
    print(f"Models to download: {len(MODELS)}")
    print(f"Downloading in parallel with {min(3, len(MODELS))} threads...\n")

    success = 0
    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {executor.submit(download_model, model_id, cache_dir): model_id
                   for model_id in MODELS}

        for future in as_completed(futures):
            model_id = futures[future]
            try:
                if future.result():
                    success += 1
            except Exception as e:
                print(f"✗ {model_id} exception: {e}")

    print(f"\n{'='*60}")
    print(f"Download complete: {success}/{len(MODELS)} succeeded")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
