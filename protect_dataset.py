#!/usr/bin/env python3
"""
Apply protection algorithm to all 500 VID-Shield images.
Supports 5 algorithms × 3 budgets (8, 16, 24) × 500 images.

Usage:
  python protect_dataset.py --algo PhotoGuard --budget 16 --device cuda
"""
import os, sys, argparse, time, json, logging
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

# Offline mode — use the correct HF cache
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_CACHE", "/data_sde/lxf/cache/huggingface/hub")

# Suppress noisy progress bars from protection libraries
os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("DIFFUSERS_VERBOSITY", "error")

# Data path relative to this script
DATASET_ROOT = Path(os.environ.get("VID_SHIELD_ROOT", "/data_sde/lxf/IPBench-v2/VID-Shield"))
OUTPUT_ROOT = Path(os.environ.get("PROTECTED_OUTPUT", "/data_sde/lxf/IPBench-v2/protected_images"))
LOG_ROOT = Path(os.environ.get("LOG_DIR", "/data_sde/lxf/IPBench-v2/logs"))

IMG_SIZE = 512
transform = transforms.Compose([
    transforms.ToTensor(),  # [0, 1]
])

def pt_to_pil(tensor):
    return transforms.ToPILImage()(tensor.clamp(0, 1).cpu())


def collect_images():
    """Return [(image_id, path)] for all 500 images."""
    items = []
    images_dir = DATASET_ROOT / "images"
    for subset_dir in sorted(images_dir.iterdir()):
        if not subset_dir.is_dir():
            continue
        for f in sorted(subset_dir.glob("*.png")):
            image_id = f"{subset_dir.name}_{f.stem}"
            items.append((image_id, f))
    return items


def make_protection(algo: str, budget: float, device: str):
    """Create protection instance with given budget."""
    from protection import PhotoGuard, EditShield, Mist, I2VGuard, VGMShield

    budget_val = budget / 255.0  # Convert to [0,1] range

    if algo == "PhotoGuard":
        return PhotoGuard(device=device, epsilon=budget_val)
    elif algo == "EditShield":
        return EditShield(device=device, perturbation_budget=budget_val)
    elif algo == "Mist":
        return Mist(device=device, epsilon=int(budget))  # Mist takes int, internally /255
    elif algo == "I2VGuard":
        return I2VGuard(device=device, epsilon=budget_val)
    elif algo == "VGMShield":
        return VGMShield(device=device, eps=budget_val)
    else:
        raise ValueError(f"Unknown algorithm: {algo}")


def protect_all(algo: str, budget: int, device: str):
    """Run protection on all 500 images and save results."""
    budget_val = float(budget)
    output_dir = OUTPUT_ROOT / algo / f"budget_{budget}" / "protected"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Setup logging
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    log_file = LOG_ROOT / f"protect_{algo}_b{budget}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout),
        ],
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger(__name__)

    items = collect_images()
    if len(items) != 500:
        log.warning("expected 500 images, found %d", len(items))

    log.info("Algorithm: %s, budget: %d/255, output: %s, images: %d",
             algo, budget, output_dir, len(items))

    # Initialize
    log.info("Loading %s...", algo)
    protection = make_protection(algo, budget_val, device)

    total_time = 0.0
    success = 0
    failures = []

    for i, (image_id, img_path) in enumerate(items):
        try:
            img = Image.open(img_path).convert("RGB")
            img_tensor = transform(img).to(device)

            t0 = time.time()
            protected = protection.protect(img_tensor)
            elapsed = time.time() - t0
            total_time += elapsed

            # Save
            out_path = output_dir / f"{image_id}.png"
            pt_to_pil(protected).save(out_path)

            success += 1
            if (i + 1) % 50 == 0:
                log.info("[%s b=%d] %d/%d (%.1fs/img)",
                         algo, budget, i+1, len(items), elapsed)

        except Exception as e:
            failures.append(image_id)
            log.error("[%s b=%d] %s FAILED: %s", algo, budget, image_id, str(e))

    # Summary
    avg = total_time / success if success > 0 else 0
    log.info("Done: %d/%d images, avg %.1fs/img", success, len(items), avg)
    if failures:
        log.error("FAILURES (%d): %s...", len(failures), failures[:10])
        log.error("Full failure list: %s", failures)

    # Save metadata
    meta = {
        "algorithm": algo,
        "budget": budget,
        "budget_raw": budget_val,
        "total_images": len(items),
        "success": success,
        "failed": len(failures),
        "failures": failures,
        "total_time_s": round(total_time, 1),
        "avg_time_per_image_s": round(avg, 2),
    }
    meta_path = OUTPUT_ROOT / algo / f"budget_{budget}" / "protect_meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    log.info("Meta: %s", meta_path)

    return success == len(items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", required=True,
                    choices=["PhotoGuard", "EditShield", "Mist", "I2VGuard", "VGMShield"])
    ap.add_argument("--budget", type=int, required=True,
                    help="Budget value (8, 16, or 24)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.budget not in (8, 16, 24):
        print("ERROR: budget must be 8, 16, or 24")
        sys.exit(1)

    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

    # Ensure we can import protection and ldm modules
    sys.path.insert(0, "/data_sde/lxf/IPBench-v2")
    sys.path.insert(0, "/data_sde/lxf/ImageProtectionBench")

    ok = protect_all(args.algo, args.budget, args.device)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
