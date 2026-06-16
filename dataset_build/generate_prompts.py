#!/usr/bin/env python3
"""
Multi-LLM video-prompt generation + auto-QC (VID-Shield spec 4.1-4.4).

For every image in the dataset, generate an adversary-style image-to-video prompt
from THREE vision-LLMs (Qwen3-VL, InternVL2, Phi-3.5-Vision). Each model now
returns a structured result {entities, video_prompt, raw}: the salient entities it
fixated on plus the animation prompt it composed for them (spec 4.1). We score the
prompt texts with PromptQC and write prompt_manifest.json with full provenance --
including the per-model entities, which double as grounding signal for QC review.
Prompts passing all QC thresholds are CANDIDATEs; the rest are FLAGGED (spec 4.3).

Models are processed one at a time (load -> generate all -> free) to fit VRAM.
"""

import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import argparse
import gc
import json
import sys
from pathlib import Path

import torch
from PIL import Image

from description_generation import (
    DescriptionGenerator, DEFAULT_QWEN_VL_MODEL, DEFAULT_QWEN25_VL_MODEL,
    DEFAULT_INTERNVL_MODEL, DEFAULT_LLAMA_VL_MODEL,
)

MODELS = {
    "qwen": DEFAULT_QWEN_VL_MODEL,       # Qwen3-VL-4B-Instruct (Alibaba)
    "qwen25": DEFAULT_QWEN25_VL_MODEL,   # Qwen2.5-VL-7B-Instruct (Alibaba)
    "internvl": DEFAULT_INTERNVL_MODEL,  # InternVL2-4B (Shanghai AI Lab, replaces Gemma-3)
    # phi excluded: intractable DynamicCache/attention-mask incompatibility with transformers>=4.50
}

IMG_EXTS = ("*.png", "*.jpg", "*.jpeg")

# Shape returned for an image a model failed on, so downstream code can treat
# every candidate uniformly without None-checks.
_EMPTY_RESULT = {"entities": [], "video_prompt": "", "raw": ""}


def collect_images(dataset_root: Path):
    """Return [(image_id, path)] across images/<subset>/*.png."""
    items = []
    images_dir = dataset_root / "images"
    for sub in sorted(p for p in images_dir.iterdir() if p.is_dir()):
        for ext in IMG_EXTS:
            for f in sorted(sub.glob(ext)):
                items.append((f"{sub.name}_{f.stem}", f))
    return items


def generate_for_model(model_key: str, items, device: str):
    """Load one VLM, generate a structured prompt per image, free it.

    Returns {image_id: {entities, video_prompt, raw}}.
    """
    print(f"\n=== Generating with {model_key} ({MODELS[model_key]}) ===")
    gen = DescriptionGenerator(model_name=MODELS[model_key], device=device)
    out = {}
    for i, (image_id, path) in enumerate(items):
        img = Image.open(path).convert("RGB")
        try:
            out[image_id] = gen.generate_video_prompt(img)
        except Exception as e:
            out[image_id] = dict(_EMPTY_RESULT)
            print(f"  [{model_key}] {image_id} FAILED: {e}")
        if (i + 1) % 25 == 0:
            print(f"  [{model_key}] {i+1}/{len(items)}")
    del gen
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser(description="VID-Shield multi-LLM prompt generation + QC")
    ap.add_argument("--dataset_root", required=True, help="VID-Shield root (contains images/)")
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--no_qc", action="store_true", help="skip auto-QC scoring")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    dataset_root = Path(args.dataset_root)
    items = collect_images(dataset_root)
    if not items:
        raise SystemExit(f"No images under {dataset_root/'images'}")
    print(f"Found {len(items)} images across subsets.")

    # Stage 1: generate candidates model-by-model.
    raw = {key: generate_for_model(key, items, args.device) for key in args.models}

    # Stage 2: optional auto-QC.
    qc = None
    if not args.no_qc:
        from qc_score import PromptQC
        print("\nLoading PromptQC (CLIP)...")
        qc = PromptQC(device=args.device)

    # Stage 3: assemble manifest with provenance (spec 4.4).
    records = []
    for image_id, path in items:
        # Full structured result per model (entities + prompt + raw reply).
        candidates = {k: raw[k].get(image_id, dict(_EMPTY_RESULT)) for k in args.models}
        # Text-only view the QC scorer and selection logic operate on.
        candidate_texts = {k: c.get("video_prompt", "") for k, c in candidates.items()}
        rec = {
            "image_id": image_id,
            "candidates": candidates,          # {model: {entities, video_prompt, raw}}
            "video_prompt": None,              # filled during human refinement
            "entities": None,                  # entities of the selected candidate
            "source": "pending_review",
            "selected_from": None,
            "qc": None,
            "status": "FLAGGED",
        }
        if qc is not None:
            scored = qc.score_image(Image.open(path).convert("RGB"), candidate_texts)
            rec["qc"] = scored
            n_pass = sum(1 for v in scored.values() if v["passed"])
            rec["status"] = "CANDIDATE" if n_pass >= 1 else "FLAGGED"
            # provisional auto-pick: weighted score among passing candidates
            # 0.5 alignment + 0.3 coherence + 0.2 diversity (human can override)
            passing = [(k, v["scores"]) for k, v in scored.items() if v["passed"]]
            if passing:
                def _weighted(s):
                    return 0.5 * s["alignment"] + 0.3 * (s["coherence"]/100.0) + 0.2 * s["diversity"]
                best = max(passing, key=lambda kv: _weighted(kv[1]))[0]
                rec["selected_from"] = best
                rec["video_prompt"] = candidate_texts[best]
                rec["entities"] = candidates[best].get("entities", [])
                rec["source"] = "auto_candidate"
        records.append(rec)

    meta_dir = dataset_root / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)
    out_path = meta_dir / "prompt_manifest.json"
    n_cand = sum(1 for r in records if r["status"] == "CANDIDATE")
    manifest = {
        "models": args.models,
        "num_images": len(records),
        "num_candidate": n_cand,
        "num_flagged": len(records) - n_cand,
        "qc_thresholds": (None if qc is None else __import__("qc_score").THRESHOLDS),
        "data": records,
    }
    with open(out_path, "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(f"\nDone. {len(records)} images, {n_cand} CANDIDATE / "
          f"{len(records)-n_cand} FLAGGED for review.")
    print(f"Manifest: {out_path}")


if __name__ == "__main__":
    main()
