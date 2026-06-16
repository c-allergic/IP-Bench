#!/usr/bin/env python3
"""
Fetch raw source images for the faces (FFHQ) and artworks (WikiArt) subsets by
streaming from HuggingFace, so we never download the full datasets. Images land
in sources/<src>/ as a flat folder, ready for dataset_build/build_dataset.py.

  faces    <- gaunernst/ffhq-1024-wds  (key 'webp', 1024x1024)
  artworks <- huggan/wikiart           (key 'image')

Default n=150 = target 100 + 1.5x oversample, matching build_dataset.
"""

import os
os.environ.setdefault("HF_HOME", "/data_sde/lxf/cache/huggingface")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.pop("HF_HUB_OFFLINE", None)

import argparse
from pathlib import Path

from datasets import load_dataset

SPECS = {
    "ffhq":    {"repo": "gaunernst/ffhq-1024-wds", "key": "webp",  "ext": "png", "shuffle": False},
    "wikiart": {"repo": "huggan/wikiart",          "key": "image", "ext": "jpg", "shuffle": True},
}


def fetch(name: str, out_root: Path, n: int, seed: int):
    spec = SPECS[name]
    out_dir = out_root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[{name}] streaming {spec['repo']} -> {out_dir} (target {n})")
    ds = load_dataset(spec["repo"], split="train", streaming=True)
    if spec["shuffle"]:
        ds = ds.shuffle(seed=seed, buffer_size=2000)
    saved = 0
    for ex in ds:
        if saved >= n:
            break
        img = ex.get(spec["key"])
        if img is None:
            continue
        try:
            img = img.convert("RGB")
        except Exception as e:
            print(f"[{name}] skip undecodable example: {e}")
            continue
        img.save(out_dir / f"{saved:03d}.{spec['ext']}")
        saved += 1
        if saved % 25 == 0:
            print(f"[{name}] {saved}/{n}")
    print(f"[{name}] DONE: saved {saved} images to {out_dir}")
    return saved


def main():
    ap = argparse.ArgumentParser(description="Stream FFHQ/WikiArt source images from HuggingFace")
    ap.add_argument("--which", nargs="+", default=["ffhq", "wikiart"], choices=list(SPECS))
    ap.add_argument("--out", default="sources")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out_root = Path(args.out)
    for name in args.which:
        fetch(name, out_root, args.n, args.seed)


if __name__ == "__main__":
    main()
