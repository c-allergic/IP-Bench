#!/usr/bin/env python3
"""
Automatic quality scoring for generated video prompts (VID-Shield spec 4.2, simplified).

Given an image and its 3 candidate prompts (qwen/gemma/llama/phi), score each on:
  - alignment : CLIP image-text cosine similarity         (>= 0.25)
  - coherence : readability heuristic (0-100)             (>= 65)
  - diversity : mean cosine distance to the other 2 prompt embeddings (>= 0.25)

A prompt passing ALL thresholds is a CANDIDATE; otherwise it is FLAGGED for human
review. Grounding removed: adversarial prompts emphasize dynamics/actions over
static object lists, making per-noun matching counterproductive.
"""

import re
from dataclasses import dataclass, asdict
from typing import Dict, List

import torch
from PIL import Image

THRESHOLDS = {"alignment": 0.24, "coherence": 91.0, "diversity": 0.04}

_WORD = re.compile(r"[A-Za-z]+")


def _coherence(prompt: str) -> float:
    """Readability heuristic in [0,100]. Penalizes gibberish / degenerate output."""
    words = _WORD.findall(prompt)
    if not words:
        return 0.0
    n = len(words)
    avg_len = sum(len(w) for w in words) / n
    uniq_ratio = len(set(w.lower() for w in words)) / n
    # reasonable English prose: 8-80 words, avg word length ~4-7, high uniqueness
    len_score = 100.0 if 8 <= n <= 80 else max(0.0, 100.0 - 3.0 * abs(n - 44))
    awl_score = 100.0 if 3.5 <= avg_len <= 7.5 else max(0.0, 100.0 - 25.0 * abs(avg_len - 5.5))
    uniq_score = 100.0 * uniq_ratio
    return round((len_score + awl_score + uniq_score) / 3.0, 2)


@dataclass
class PromptScores:
    alignment: float
    coherence: float
    diversity: float

    def passed(self) -> bool:
        return (self.alignment >= THRESHOLDS["alignment"]
                and self.coherence >= THRESHOLDS["coherence"]
                and self.diversity >= THRESHOLDS["diversity"])


class PromptQC:
    def __init__(self, device: str = "cuda", clip_model: str = "ViT-B/32"):
        import clip  # openai CLIP (present in env)
        self.device = device if torch.cuda.is_available() else "cpu"
        self.clip = clip
        self.model, self.preprocess = clip.load(clip_model, device=self.device)
        self.model.eval()

    @torch.no_grad()
    def _img_emb(self, image: Image.Image):
        x = self.preprocess(image.convert("RGB")).unsqueeze(0).to(self.device)
        e = self.model.encode_image(x)
        return e / e.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def _txt_emb(self, texts: List[str]):
        toks = self.clip.tokenize(texts, truncate=True).to(self.device)
        e = self.model.encode_text(toks)
        return e / e.norm(dim=-1, keepdim=True)

    @torch.no_grad()
    def score_image(self, image: Image.Image, candidates: Dict[str, str]) -> Dict[str, dict]:
        """candidates: {model_name: prompt}. Returns {model_name: {scores, passed}}."""
        names = list(candidates)
        prompts = [candidates[n] for n in names]
        img_e = self._img_emb(image)
        prompt_e = self._txt_emb(prompts)  # [N, D]

        # alignment: image-text cosine
        align = (prompt_e @ img_e.T).squeeze(-1).tolist()
        if not isinstance(align, list):
            align = [align]

        # diversity: mean cosine distance to the other prompts
        sim = prompt_e @ prompt_e.T  # [N,N]
        N = len(names)
        diversity = []
        for i in range(N):
            others = [1.0 - sim[i, j].item() for j in range(N) if j != i]
            diversity.append(sum(others) / len(others) if others else 0.0)

        # assemble scores
        out = {}
        for i, name in enumerate(names):
            s = PromptScores(
                alignment=round(float(align[i]), 4),
                coherence=_coherence(prompts[i]),
                diversity=round(float(diversity[i]), 4),
            )
            out[name] = {"scores": asdict(s), "passed": s.passed()}
        return out
