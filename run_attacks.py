"""Apply Gaussian noise, JPEG compression, and H.264 compression to protected images."""
import os, sys, json, io, time, subprocess, tempfile
from pathlib import Path
import torch
from PIL import Image
from torchvision import transforms

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TQDM_DISABLE", "1")

PROTECTED_ROOT = Path("/data_sde/lxf/IPBench-v2/protected_images")
OUTPUT_ROOT = Path("/data_sde/lxf/IPBench-v2/attacked_images")

JPEG_Q = {8: 85, 16: 75, 24: 65}
H264_CRF = {8: 28, 16: 32, 24: 36}

to_tensor = transforms.ToTensor()
to_pil = transforms.ToPILImage()


def gaussian_noise(tensor, sigma):
    noise = torch.randn_like(tensor) * sigma
    return torch.clamp(tensor + noise, 0, 1)


def jpeg_compress(tensor, quality):
    pil = to_pil(tensor.clamp(0, 1).cpu())
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return to_tensor(Image.open(buf).convert("RGB"))


def h264_compress(tensor, crf):
    pil_img = to_pil(tensor.clamp(0, 1).cpu())
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        fname_in = f.name
    fname_mp4 = fname_in + ".mp4"
    fname_out = fname_in + "_out.png"
    pil_img.save(fname_in)
    try:
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", fname_in,
            "-c:v", "libx264", "-crf", str(crf),
            "-preset", "fast",
            "-frames:v", "1",
            fname_mp4
        ], check=True)
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error",
            "-i", fname_mp4,
            "-frames:v", "1",
            fname_out
        ], check=True)
        result = to_tensor(Image.open(fname_out).convert("RGB"))
    finally:
        for p in [fname_in, fname_mp4, fname_out]:
            if os.path.exists(p):
                os.unlink(p)
    return result


def main():
    algo = sys.argv[1]
    budget = int(sys.argv[2])
    attack = sys.argv[3]  # "noise", "jpeg", "h264"
    device = sys.argv[4] if len(sys.argv) > 4 else "cuda"

    budget_val = budget / 255.0
    input_dir = PROTECTED_ROOT / algo / f"budget_{budget}" / "protected"
    output_dir = OUTPUT_ROOT / algo / f"budget_{budget}" / attack
    output_dir.mkdir(parents=True, exist_ok=True)

    images = sorted(input_dir.glob("*.png"))
    print("{} b{} {}: {} images".format(algo, budget, attack, len(images)))

    success, failures, total_time = 0, [], 0.0

    for i, img_path in enumerate(images):
        image_id = img_path.stem
        try:
            img = Image.open(img_path).convert("RGB")
            img_tensor = to_tensor(img).to(device)

            t0 = time.time()
            if attack == "noise":
                result = gaussian_noise(img_tensor, budget_val)
            elif attack == "jpeg":
                q = JPEG_Q[budget]
                result = jpeg_compress(img_tensor, q)
            elif attack == "h264":
                crf = H264_CRF[budget]
                result = h264_compress(img_tensor, crf)
            else:
                raise ValueError("Unknown attack: {}".format(attack))
            elapsed = time.time() - t0
            total_time += elapsed

            out_path = output_dir / "{}.png".format(image_id)
            to_pil(result).save(out_path)
            success += 1

            if (i + 1) % 100 == 0:
                print("[{}/{}] done ({:.2f}s/img)".format(i + 1, len(images), total_time / (i + 1)))

        except Exception as e:
            print("FAILED {}: {}".format(image_id, str(e)))
            failures.append(image_id)

    meta = {
        "algorithm": algo, "budget": budget, "attack": attack,
        "total_images": len(images), "success": success,
        "failed": len(failures), "failures": failures,
        "total_time_s": round(total_time, 1),
    }
    meta_path = output_dir / "meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print("DONE: {}/{} success, {} failed".format(success, len(images), len(failures)))


if __name__ == "__main__":
    main()
