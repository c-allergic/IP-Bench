#!/usr/bin/env python3
"""
H.264 video re-encoding attack (IP-Bench v2 spec 3.4, NEW).

Unlike JPEG/Gaussian (image-domain, applied to the protected image before video
generation), H.264 compression is a video-domain attack: it re-encodes the
GENERATED video at a target CRF to test whether protection-induced artifacts
survive realistic video transcoding (e.g. social-media re-upload).

Operates on a list of PIL frames (the format produced by pt_to_pil(..., video=True))
and returns the re-encoded frames. Requires ffmpeg on PATH.
"""

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Optional

import numpy as np
from PIL import Image

_FFMPEG_BIN: Optional[str] = None


def _find_ffmpeg() -> str:
    """Return path to an ffmpeg that supports libx264 (needed for -crf).

    Conda's ffmpeg is often built without libx264 (only libopenh264, no CRF), so
    we probe candidates and pick the first with a real libx264 encoder.
    """
    global _FFMPEG_BIN
    if _FFMPEG_BIN is not None:
        return _FFMPEG_BIN
    candidates = [shutil.which("ffmpeg"), "/usr/bin/ffmpeg", "/usr/local/bin/ffmpeg"]
    for cand in candidates:
        if not cand:
            continue
        try:
            enc = subprocess.run([cand, "-hide_banner", "-encoders"],
                                 capture_output=True, text=True, check=True).stdout
        except Exception:
            continue
        if "libx264" in enc:
            _FFMPEG_BIN = cand
            return cand
    raise RuntimeError("No ffmpeg with libx264 found (checked PATH, /usr/bin, "
                       "/usr/local/bin). H.264 CRF attack requires libx264.")


def h264_attack(frames: List[Image.Image], crf: int = 28, fps: int = 8) -> List[Image.Image]:
    """Encode frames to H.264 at the given CRF, then decode back to frames.

    Args:
        frames: list of PIL RGB frames
        crf: H.264 constant rate factor (higher = more compression). Spec: 23/28/33/38.
        fps: frame rate for the intermediate encode.
    Returns:
        list of PIL frames after the encode/decode round-trip.
    """
    if not frames:
        return frames
    w, h = frames[0].size
    # H.264 needs even dimensions.
    w2, h2 = w - (w % 2), h - (h % 2)

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        in_dir = td / "in"
        in_dir.mkdir()
        for i, fr in enumerate(frames):
            fr.convert("RGB").resize((w2, h2), Image.LANCZOS).save(in_dir / f"{i:05d}.png")

        ffmpeg = _find_ffmpeg()
        mp4 = td / "v.mp4"
        enc = [
            ffmpeg, "-y", "-loglevel", "error",
            "-framerate", str(fps), "-i", str(in_dir / "%05d.png"),
            "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p",
            str(mp4),
        ]
        subprocess.run(enc, check=True)

        out_dir = td / "out"
        out_dir.mkdir()
        dec = [
            ffmpeg, "-y", "-loglevel", "error",
            "-i", str(mp4), str(out_dir / "%05d.png"),
        ]
        subprocess.run(dec, check=True)

        out_files = sorted(out_dir.glob("*.png"))
        out_frames = [Image.open(p).convert("RGB").resize((w, h), Image.LANCZOS)
                      for p in out_files]
    return out_frames


def h264_attack_array(frames_np: np.ndarray, crf: int = 28, fps: int = 8) -> np.ndarray:
    """Same as h264_attack but for a [T,H,W,C] uint8 numpy array in/out."""
    pil = [Image.fromarray(f) for f in frames_np]
    out = h264_attack(pil, crf=crf, fps=fps)
    return np.stack([np.asarray(f) for f in out])
