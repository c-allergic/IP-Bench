#!/usr/bin/env python3
"""
QC threshold校准工具 (VID-Shield).

从每个类别采样5张图，用3个VLM各生成1次prompt (跨模型diversity)，
然后用PromptQC打分，统计分数分布，帮助调整THRESHOLDS或精简维度。

Usage:
    python calibrate_qc_thresholds.py --dataset_root VID-Shield --device cuda
"""

import argparse
import json
import random
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from PIL import Image

from description_generation import (
    DescriptionGenerator,
    DEFAULT_QWEN_VL_MODEL,
    DEFAULT_QWEN25_VL_MODEL,
    DEFAULT_INTERNVL_MODEL,
    DEFAULT_LLAMA_VL_MODEL,
)
from qc_score import PromptQC, THRESHOLDS

# Qwen3-VL-4B + Qwen2.5-VL-7B + InternVL2-4B (all verified working with transformers 4.57).
# Phi-3.5 excluded due to unresolved DynamicCache/attention-mask incompatibility.
# Each model runs 3 trials → 9 data points per image for diversity computation.
CALIBRATION_MODELS = {
    "qwen": DEFAULT_QWEN_VL_MODEL,
    "qwen25": DEFAULT_QWEN25_VL_MODEL,
    "internvl": DEFAULT_INTERNVL_MODEL,
}


def sample_images(dataset_root: Path, n_per_subset: int = 5):
    """每个子集随机采样n张图像. 返回 {subset: [path1, path2, ...]}"""
    images_dir = dataset_root / "images"
    samples = {}
    for subset_dir in sorted(images_dir.iterdir()):
        if not subset_dir.is_dir():
            continue
        imgs = list(subset_dir.glob("*.png")) + list(subset_dir.glob("*.jpg"))
        if len(imgs) < n_per_subset:
            print(f"Warning: {subset_dir.name} only has {len(imgs)} images")
        samples[subset_dir.name] = random.sample(imgs, min(n_per_subset, len(imgs)))
    return samples


def generate_prompts(samples, device: str, n_trials: int = 3):
    """为每张图生成n_trials次prompt，trials映射为不同model_key以计算diversity. 返回 [(subset, img, trial, model_key, result)]"""
    all_prompts = []

    for model_key, model_name in CALIBRATION_MODELS.items():
        print(f"\n{'='*60}\nModel: {model_key} ({model_name}), {n_trials} trials\n{'='*60}")
        gen = DescriptionGenerator(model_name=model_name, device=device)

        for subset, paths in samples.items():
            print(f"\n--- {subset} ---")
            for i, path in enumerate(paths):
                img = Image.open(path).convert("RGB")
                for trial in range(n_trials):
                    try:
                        result = gen.generate_video_prompt(img)
                        # Map each trial as a different "model" for diversity computation
                        trial_key = f"{model_key}_t{trial}"
                        all_prompts.append((subset, path.name, 0, trial_key, result))
                        print(f"  [{i+1}/{len(paths)}] t{trial+1}: {result['video_prompt'][:60]}...")
                    except Exception as e:
                        print(f"  [{i+1}/{len(paths)}] t{trial+1} FAILED: {e}")

        del gen
        torch.cuda.empty_cache()

    return all_prompts


def score_prompts(prompts_data, device: str, dataset_root: Path):
    """Group by image+trial, pass all model prompts to score_image for cross-model diversity."""
    qc = PromptQC(device=device)
    scored = []

    # Group: {(subset, img_name, trial): {model_key: result}}
    groups = defaultdict(dict)
    for subset, img_name, trial, model_key, result in prompts_data:
        groups[(subset, img_name, trial)][model_key] = result

    print("\n=== QC Scoring ===")
    total = len(groups)
    for i, ((subset, img_name, trial), candidate_dict) in enumerate(groups.items()):
        img_path = dataset_root / "images" / subset / img_name
        img = Image.open(img_path).convert("RGB")

        qc_result = qc.score_image(img, {k: v["video_prompt"] for k, v in candidate_dict.items()})
        for model_key, r in candidate_dict.items():
            scores = qc_result[model_key]["scores"]
            passed = qc_result[model_key]["passed"]
            scored.append((subset, img_name, trial, model_key, r, scores, passed))

        if (i + 1) % 10 == 0:
            print(f"  Scored {i+1}/{total} images")

    return scored


def analyze_scores(scored_data):
    """分析分数分布，输出统计和建议."""
    by_metric = defaultdict(list)
    by_subset = defaultdict(lambda: defaultdict(list))
    pass_rate = {"overall": 0}

    for subset, img, trial, model_key, result, scores, passed in scored_data:
        if passed:
            pass_rate["overall"] += 1
        pass_rate.setdefault(subset, 0)
        if passed:
            pass_rate[subset] += 1

        for metric, val in scores.items():
            by_metric[metric].append(val)
            by_subset[subset][metric].append(val)

    METRICS = ["alignment", "coherence", "diversity"]
    n_total = len(scored_data)
    print("\n" + "="*60)
    print("QC THRESHOLD CALIBRATION REPORT")
    print("="*60)

    print(f"\nTotal prompts: {n_total}")
    print(f"Overall pass rate: {pass_rate['overall']}/{n_total} ({100*pass_rate['overall']/n_total:.1f}%)")
    print("\nPer-subset pass rate:")
    for subset in sorted(pass_rate.keys()):
        if subset == "overall":
            continue
        n_subset = sum(1 for s, *_ in scored_data if s == subset)
        print(f"  {subset:15s}: {pass_rate[subset]}/{n_subset} ({100*pass_rate[subset]/n_subset:.1f}%)")

    print("\n" + "-"*60)
    print("METRIC STATISTICS")
    print("-"*60)
    print(f"{'Metric':<12} {'Mean':<8} {'Median':<8} {'Min':<8} {'Max':<8} {'Std':<8} {'Threshold':<10}")
    print("-"*60)
    for metric in METRICS:
        vals = by_metric[metric]
        print(f"{metric:<12} {np.mean(vals):<8.3f} {np.median(vals):<8.3f} "
              f"{np.min(vals):<8.3f} {np.max(vals):<8.3f} {np.std(vals):<8.3f} "
              f"{THRESHOLDS[metric]:<10.2f}")

    print("\n" + "-"*60)
    print("PER-SUBSET BREAKDOWN")
    print("-"*60)
    for subset in sorted(by_subset.keys()):
        print(f"\n{subset}:")
        for metric in METRICS:
            vals = by_subset[subset][metric]
            below_thresh = sum(1 for v in vals if v < THRESHOLDS[metric])
            print(f"  {metric:<12}: mean={np.mean(vals):.3f}, "
                  f"below_threshold={below_thresh}/{len(vals)}")

    print("\n" + "-"*60)
    print("RECOMMENDATIONS")
    print("-"*60)

    # 找出最常导致fail的metric
    fail_counts = {m: sum(1 for s in scored_data if s[5][m] < THRESHOLDS[m]) for m in THRESHOLDS}
    worst_metric = max(fail_counts, key=fail_counts.get)
    print(f"Most restrictive metric: {worst_metric} ({fail_counts[worst_metric]}/{n_total} fail)")

    # 建议新threshold (取10th percentile作为宽松下界)
    print("\nSuggested thresholds (10th percentile):")
    for metric in METRICS:
        p10 = np.percentile(by_metric[metric], 10)
        print(f"  {metric}: {p10:.3f} (current: {THRESHOLDS[metric]:.2f})")

    # 相关性分析
    print("\nMetric correlation (to consider redundancy):")
    metrics_array = np.array([[s[5][m] for m in METRICS] for s in scored_data])
    corr = np.corrcoef(metrics_array.T)
    for i, m1 in enumerate(METRICS):
        for j, m2 in enumerate(METRICS):
            if i < j and abs(corr[i, j]) > 0.6:
                print(f"  {m1} <-> {m2}: {corr[i, j]:.3f} (high correlation, consider dropping one)")

    return {
        "scored_prompts": [
            {
                "subset": s, "image": img, "trial": t, "model": mk,
                "entities": r["entities"], "video_prompt": r["video_prompt"],
                "scores": sc, "passed": p
            }
            for s, img, t, mk, r, sc, p in scored_data
        ],
        "statistics": {
            "overall_pass_rate": pass_rate["overall"] / n_total,
            "per_subset_pass_rate": {k: v/sum(1 for s, *_ in scored_data if s == k)
                                     for k, v in pass_rate.items() if k != "overall"},
            "metric_stats": {
                m: {
                    "mean": float(np.mean(by_metric[m])),
                    "median": float(np.median(by_metric[m])),
                    "std": float(np.std(by_metric[m])),
                    "min": float(np.min(by_metric[m])),
                    "max": float(np.max(by_metric[m])),
                    "p10": float(np.percentile(by_metric[m], 10)),
                    "threshold": THRESHOLDS[m],
                }
                for m in THRESHOLDS
            },
        }
    }


def main():
    ap = argparse.ArgumentParser(description="Calibrate QC thresholds")
    ap.add_argument("--dataset_root", required=True, help="VID-Shield root")
    ap.add_argument("--n_per_subset", type=int, default=5, help="samples per subset")
    ap.add_argument("--n_trials", type=int, default=3, help="generation trials per image (mapped as pseudo-models for diversity)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    dataset_root = Path(args.dataset_root)
    print(f"Sampling {args.n_per_subset} images per subset, {args.n_trials} trials each")

    # Stage 1: sample images
    samples = sample_images(dataset_root, args.n_per_subset)
    total = sum(len(v) for v in samples.values())
    print(f"Sampled {total} images from {len(samples)} subsets")

    # Stage 2: generate prompts
    prompts_data = generate_prompts(samples, args.device, args.n_trials)
    print(f"\nGenerated {len(prompts_data)} prompts")

    # Stage 3: score prompts
    scored_data = score_prompts(prompts_data, args.device, dataset_root)

    # Stage 4: analyze and report
    report = analyze_scores(scored_data)

    # Save report
    out_path = dataset_root / "metadata" / "qc_calibration_report.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\nReport saved: {out_path}")


if __name__ == "__main__":
    main()
