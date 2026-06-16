#!/usr/bin/env python3
"""
Quick calibration test with Qwen2.5-VL to verify new thresholds.
Uses the filter model (already downloaded) before 3 new VLMs finish downloading.
"""

import argparse
import json
import random
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from PIL import Image

# Use Qwen2.5-VL (filter model) for quick test
QWEN25_FILTER_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"

import sys
sys.path.insert(0, str(Path(__file__).parent))
from description_generation import DescriptionGenerator
from qc_score import PromptQC, THRESHOLDS


def sample_images(dataset_root: Path, n_per_subset: int = 5):
    images_dir = dataset_root / "images"
    samples = {}
    for subset_dir in sorted(images_dir.iterdir()):
        if not subset_dir.is_dir():
            continue
        imgs = list(subset_dir.glob("*.png")) + list(subset_dir.glob("*.jpg"))
        samples[subset_dir.name] = random.sample(imgs, min(n_per_subset, len(imgs)))
    return samples


def run_quick_test():
    dataset_root = Path("../VID-Shield")
    device = "cuda"

    print("="*60)
    print("QUICK CALIBRATION TEST - Qwen2.5-VL")
    print("="*60)
    print(f"Thresholds: {THRESHOLDS}")
    print()

    # Sample 3 per subset for speed
    samples = sample_images(dataset_root, n_per_subset=3)
    total = sum(len(v) for v in samples.values())
    print(f"Sampled {total} images")

    # Generate prompts
    gen = DescriptionGenerator(model_name=QWEN25_FILTER_MODEL, device=device)
    qc = PromptQC(device=device)

    all_scores = {"alignment": [], "coherence": [], "diversity": []}
    pass_count = 0

    for subset, paths in samples.items():
        print(f"\n{subset}:")
        for path in paths:
            img = Image.open(path).convert("RGB")
            result = gen.generate_video_prompt(img)

            candidates = {"qwen": result["video_prompt"]}
            scored = qc.score_image(img, candidates)

            s = scored["qwen"]["scores"]
            passed = scored["qwen"]["passed"]

            all_scores["alignment"].append(s["alignment"])
            all_scores["coherence"].append(s["coherence"])
            all_scores["diversity"].append(s["diversity"])

            if passed:
                pass_count += 1

            status = "✓" if passed else "✗"
            print(f"  {status} {path.name}: align={s['alignment']:.3f}, coh={s['coherence']:.1f}, div={s['diversity']:.3f}")

    print()
    print("="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Pass rate: {pass_count}/{total} ({100*pass_count/total:.1f}%)")
    print()
    for metric in ["alignment", "coherence", "diversity"]:
        vals = all_scores[metric]
        print(f"{metric:12s}: mean={np.mean(vals):.3f}, min={np.min(vals):.3f}, max={np.max(vals):.3f}, "
              f"threshold={THRESHOLDS.get(metric, 'N/A')}")


if __name__ == "__main__":
    run_quick_test()
