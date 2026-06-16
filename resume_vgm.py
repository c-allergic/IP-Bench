"""Resume VGMShield from saved meta.json, process only missing images."""
import os, sys, time, json, logging
from pathlib import Path
import torch
from PIL import Image
from torchvision import transforms

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_CACHE", "/data_sde/lxf/cache/huggingface/hub")
os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("DIFFUSERS_VERBOSITY", "error")

sys.path.insert(0, "/data_sde/lxf/IPBench-v2")

DATASET_ROOT = Path("/data_sde/lxf/IPBench-v2/VID-Shield")
OUTPUT_ROOT = Path("/data_sde/lxf/IPBench-v2/protected_images")

transform = transforms.Compose([transforms.ToTensor()])

def pt_to_pil(tensor):
    return transforms.ToPILImage()(tensor.clamp(0, 1).cpu())

def find_image(image_id):
    subset, stem = image_id.rsplit("_", 1)
    for ext in [".png", ".jpg", ".jpeg"]:
        p = DATASET_ROOT / "images" / subset / f"{stem}{ext}"
        if p.exists():
            return p
    return None

def main():
    algo, budget = sys.argv[1], int(sys.argv[2])
    device = sys.argv[3] if len(sys.argv) > 3 else "cuda"

    budget_val = budget / 255.0
    output_dir = OUTPUT_ROOT / algo / f"budget_{budget}" / "protected"

    # Read meta to get missing images
    meta_path = OUTPUT_ROOT / algo / f"budget_{budget}" / "protect_meta.json"
    with open(meta_path) as f:
        meta = json.load(f)
    missing = meta["failures"]

    log_file = Path("/data_sde/lxf/IPBench-v2/logs") / f"resume_{algo}_b{budget}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                        handlers=[logging.FileHandler(log_file), logging.StreamHandler(sys.stdout)],
                        datefmt="%H:%M:%S")
    log = logging.getLogger(__name__)

    log.info("Resuming %s b%d: %d images remaining", algo, budget, len(missing))

    # Load protection
    from protection import VGMShield
    protection = VGMShield(device=device, eps=budget_val)
    log.info("Model loaded")

    success = meta["success"]
    failures = list(meta["failures"])
    new_failures = []
    total_time = 0.0

    for i, image_id in enumerate(missing):
        img_path = find_image(image_id)
        if img_path is None:
            log.error("Cannot find image: %s", image_id)
            new_failures.append(image_id)
            continue

        try:
            img = Image.open(img_path).convert("RGB")
            img_tensor = transform(img).to(device)

            t0 = time.time()
            protected = protection.protect(img_tensor)
            elapsed = time.time() - t0
            total_time += elapsed

            out_path = output_dir / f"{image_id}.png"
            pt_to_pil(protected).save(out_path)

            success += 1
            failures.remove(image_id)

            if (i + 1) % 10 == 0:
                avg = total_time / (i + 1)
                remaining = (len(missing) - i - 1) * avg / 60
                log.info("[%d/%d] %s done (%.1fs, ~%.0fm left)", i+1, len(missing), image_id, elapsed, remaining)

        except Exception as e:
            log.error("FAILED %s: %s", image_id, str(e))
            new_failures.append(image_id)
            try:
                failures.remove(image_id)
            except ValueError:
                pass

    # Update meta
    meta["success"] = success
    meta["failed"] = len(new_failures)
    meta["failures"] = new_failures
    meta["total_time_s"] = round(total_time, 1)
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    log.info("DONE: %d/%d success, %d failed", success, 500, len(meta["failures"]))

if __name__ == "__main__":
    main()
