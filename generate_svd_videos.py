"""Generate SVD videos from original or protected images."""
import os, sys, time, json, subprocess, tempfile
from pathlib import Path
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_CACHE", "/data_sde/lxf/cache/huggingface/hub")
os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("DIFFUSERS_VERBOSITY", "error")

import torch
from PIL import Image
from diffusers import StableVideoDiffusionPipeline

DATASET_ROOT = Path("/data_sde/lxf/IPBench-v2/VID-Shield")
PROTECTED_ROOT = Path("/data_sde/lxf/IPBench-v2/protected_images")
OUTPUT_ROOT = Path("/data_sde/lxf/IPBench-v2/generated_videos")
NUM_FRAMES = 25
DECODE_CHUNK = 2


def collect_items(source, budget):
    """Return list of (image_id, path). source='original' or algo name."""
    items = []
    if source == "original":
        for subset_dir in sorted(DATASET_ROOT.glob("images/*")):
            if subset_dir.is_dir():
                for p in sorted(subset_dir.glob("*.png")):
                    image_id = "{}_{}".format(subset_dir.name, p.stem)
                    items.append((image_id, p))
    else:
        input_dir = PROTECTED_ROOT / source / "budget_{}".format(budget) / "protected"
        for p in sorted(input_dir.glob("*.png")):
            items.append((p.stem, p))
    return items


def generate_videos(pipe, items, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    success, failures, total_time = 0, [], 0.0
    for i, (image_id, img_path) in enumerate(items):
        try:
            img = Image.open(img_path).convert("RGB")
            t0 = time.time()
            with torch.no_grad():
                frames = pipe(img, num_frames=NUM_FRAMES, decode_chunk_size=DECODE_CHUNK,
                              min_guidance_scale=1.0, max_guidance_scale=3.0,
                              height=512, width=896).frames[0]
            elapsed = time.time() - t0
            total_time += elapsed

            out_path = output_dir / "{}.mp4".format(image_id)
            with tempfile.TemporaryDirectory() as tmpdir:
                for fi, frame in enumerate(frames):
                    frame.save(os.path.join(tmpdir, "{:04d}.png".format(fi)))
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error",
                                "-framerate", "8", "-i", os.path.join(tmpdir, "%04d.png"),
                                "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p",
                                str(out_path)], check=True)
            success += 1
            if (i + 1) % 10 == 0:
                avg = total_time / (i + 1)
                remaining = (len(items) - i - 1) * avg / 60
                print("[{}/{}] {} done ({:.1f}s, ~{:.0f}m left)".format(
                    i + 1, len(items), image_id, elapsed, remaining))
        except Exception as e:
            print("FAILED {}: {}".format(image_id, str(e)))
            failures.append(image_id)
    return success, failures, total_time


def main():
    source = sys.argv[1]  # "original" or algo name
    budget = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "?")

    print("GPU={} source={} budget={}".format(gpu, source, budget))
    pipe = StableVideoDiffusionPipeline.from_pretrained(
        "stabilityai/stable-video-diffusion-img2vid-xt",
        torch_dtype=torch.float16, local_files_only=True,
    ).to("cuda")

    items = collect_items(source, budget)
    total = len(items)
    print("{} images to process".format(total))

    output_dir = OUTPUT_ROOT / "SVD" / source / "budget_{}".format(budget)
    success, failures, total_time = generate_videos(pipe, items, output_dir)

    meta = {
        "model": "SVD", "source": source, "budget": budget,
        "gpu": gpu, "total": total, "success": success,
        "failed": len(failures), "failures": failures,
        "total_time_s": round(total_time, 1),
    }
    with open(output_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print("DONE: {}/{} success, {} failed, {:.1f}s".format(success, total, len(failures), total_time))


if __name__ == "__main__":
    main()
