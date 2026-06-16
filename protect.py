#!/usr/bin/env python3
"""
IP-Bench v2 protection runner with EXTERNAL budget enforcement (spec 3.1).

The benchmark — not the protection method — enforces the L-inf perturbation
budget. Whatever a method emits is projected back into the eps-ball around the
original image:

    protected_raw = method.protect(image)
    protected     = clip(protected_raw, image - eps, image + eps)
    protected     = clip(protected, 0, 1)

This makes cross-method comparison fair: every method is held to the same eps,
regardless of what budget it optimizes for internally.

Input is a flat folder of images (e.g. VID-Shield/images/animals). Outputs go
to <output_dir>/{protected,attacked}/<idx:03d>.png plus an enforcement report.
"""

import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import argparse
import datetime
import json
import time
from pathlib import Path

import torch
from PIL import Image

from image_utils import transform, pt_to_pil
from protection import (PhotoGuard, EditShield, Mist, I2VGuard, VGMShield)
                        RandomNoise, ExpGuard, MPGAP)
from attacks import NoiseAttack, CompressionAttack

PROTECTION = {
    "PhotoGuard": PhotoGuard, "EditShield": EditShield, "Mist": Mist,
    "I2VGuard": I2VGuard, "VGMShield": VGMShield,
}
    "PhotoGuard": PhotoGuard, "EditShield": EditShield, "Mist": Mist,
    "I2VGuard": I2VGuard, "VGMShield": VGMShield, "RandomNoise": RandomNoise,
    "ExpGuard": ExpGuard, "MPGAP": MPGAP,
}

IMG_EXTS = ("*.png", "*.jpg", "*.jpeg")


def list_images(folder: Path):
    files = []
    for ext in IMG_EXTS:
        files.extend(folder.glob(ext))
    return sorted(set(files))


def enforce_budget(protected_raw: torch.Tensor, original: torch.Tensor, eps: float):
    """Project protected_raw into the L-inf eps-ball around original, then [0,1]."""
    lo = original - eps
    hi = original + eps
    protected = torch.clamp(protected_raw, min=lo, max=hi)
    protected = torch.clamp(protected, 0.0, 1.0)
    return protected


def apply_attack(tensor: torch.Tensor, attack: str, device: str):
    """Image-domain robustness attacks (spec 3.4) on a single [C,H,W] tensor.
    H.264 is applied in the video stage. Returns a [C,H,W] tensor."""
    if attack in (None, "none"):
        return None
    if attack == "jpeg":
        return CompressionAttack(quality=75, device=device).attack(tensor)
    if attack == "gaussian":
        return NoiseAttack(std=0.01, device=device).attack(tensor)
    if attack == "combo":  # JPEG then Gaussian (spec combo: QF=75 + sigma=0.01)
        t = CompressionAttack(quality=75, device=device).attack(tensor)
        return NoiseAttack(std=0.01, device=device).attack(t)
    raise ValueError(f"Unknown attack: {attack}")


def main():
    ap = argparse.ArgumentParser(description="IP-Bench v2 protection with budget enforcement")
    ap.add_argument("--input_dir", required=True, help="folder of source images (a subset)")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--protection_method", required=True, choices=list(PROTECTION))
    ap.add_argument("--epsilon", type=float, default=8.0,
                    help="L-inf budget in /255 units (e.g. 8 => 8/255). Set <=0 to disable.")
    ap.add_argument("--attack", default="none",
                    choices=["none", "jpeg", "gaussian", "combo"])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    eps = args.epsilon / 255.0 if args.epsilon and args.epsilon > 0 else None

    out_dir = Path(args.output_dir)
    prot_dir = out_dir / "protected"
    atk_dir = out_dir / "attacked"
    prot_dir.mkdir(parents=True, exist_ok=True)
    if args.attack != "none":
        atk_dir.mkdir(parents=True, exist_ok=True)

    images = list_images(Path(args.input_dir))
    if not images:
        raise SystemExit(f"No images in {args.input_dir}")
    print(f"Loaded {len(images)} images from {args.input_dir}")
    print(f"Method={args.protection_method}  epsilon={args.epsilon}/255"
          f"{' (disabled)' if eps is None else ''}  attack={args.attack}")

    method = PROTECTION[args.protection_method](device=device)

    report = []
    t0 = time.time()
    for i, path in enumerate(images):
        img = Image.open(path).convert("RGB")
        orig = transform(img).to(device)  # [C,H,W] in [0,1]

        if isinstance(method, ExpGuard):
            # ExpGuard expects PIL to avoid double-resize; it returns a [1,C,H,W] tensor.
            protected_raw = method.protect_multiple([img]).to(device)[0]
        else:
            protected_raw = method.protect(orig)

        if eps is not None:
            protected = enforce_budget(protected_raw, orig, eps)
        else:
            protected = torch.clamp(protected_raw, 0.0, 1.0)

        achieved = (protected - orig).abs().max().item()
        report.append({"image": path.name,
                       "achieved_linf_255": round(achieved * 255, 3),
                       "clipped": eps is not None and (protected_raw - orig).abs().max().item() > eps})

        pt_to_pil(protected.cpu()).save(prot_dir / f"{i:03d}.png")

        if args.attack != "none":
            attacked = apply_attack(protected, args.attack, device)
            pt_to_pil(attacked.cpu()).save(atk_dir / f"{i:03d}.png")

        if i < 3 or (i + 1) % 25 == 0:
            print(f"  [{i+1}/{len(images)}] {path.name} linf={achieved*255:.2f}/255")

    elapsed = time.time() - t0
    summary = {
        "method": args.protection_method,
        "epsilon_255": args.epsilon,
        "attack": args.attack,
        "num_images": len(images),
        "total_time_s": round(elapsed, 2),
        "time_per_image_s": round(elapsed / len(images), 3),
        "n_clipped": sum(1 for r in report if r["clipped"]),
        "timestamp": datetime.datetime.now().isoformat(),
    }
    with open(out_dir / "enforcement_report.json", "w") as f:
        json.dump({"summary": summary, "per_image": report}, f, indent=2)

    print(f"\nDone. {len(images)} protected in {elapsed:.1f}s "
          f"({summary['time_per_image_s']}s/img). "
          f"{summary['n_clipped']} images required clipping.")
    print(f"Report: {out_dir/'enforcement_report.json'}")


if __name__ == "__main__":
    main()
