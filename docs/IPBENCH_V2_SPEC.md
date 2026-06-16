# IP-Bench v2: Dataset & Benchmark Specification

## 1. Design Philosophy

IP-Bench v1 was rejected for three core reasons:
- **Dataset too small** (300 images), sampling strategy undocumented
- **No unified perturbation budget**, making cross-method comparison unfair
- **Prompt generation pipeline** relied on a single LLM (Qwen2.5-VL)

v2 addresses all three, plus a deeper issue: **v1 evaluated methods in a distribution they were never designed for, without controlling for it.** v2 makes "distribution shift" an explicit evaluation dimension rather than a confound.

### Core Principles

1. **Real-world fidelity** — Images reflect actual social-media upload distributions (mixed aspect ratios, resolutions, domains)
2. **Fair comparison** — Unified perturbation budget enforced by the benchmark, not by individual methods
3. **Defensible inclusion** — Every protection method has a "home subset" where it should excel
4. **Cross-domain generalization as a feature** — Poor transfer is a finding, not a flaw
5. **Transparent, reproducible pipeline** — Every preprocessing step documented, every parameter in config files
6. **Practical compute budget** — Sized to complete full evaluation within ~200-300 GPU-hours on 2×48GB

---

## 2. Dataset Architecture

### 2.1 High-Level Structure

```
VID-Shield/
├── images/
│   ├── faces/           # 100 images, 448×448 square
│   ├── artworks/        # 100 images, 448×448 square
│   ├── natural_scenes/  # 100 images, mixed AR, short side 448
│   ├── objects/         # 100 images, mixed AR, short side 448
│   └── animals/         # 100 images, 448×448 square
├── prompts/
│   ├── raw/             # Raw LLM outputs (3 models × N images)
│   ├── reviewed/        # Human-refined final prompts
│   └── audit/           # Inter-annotator agreement logs
├── configs/
│   ├── protection/      # Per-method budget configs (enforced by benchmark)
│   ├── i2v/             # Per-model generation configs
│   └── attacks/         # Attack parameter sweeps
└── metadata/
    ├── image_manifest.json
    ├── prompt_manifest.json
    └── sampling_strategy.md
```

### 2.2 Subset Design

| Subset | Count | Aspect Ratio | Resolution | Home For |
|--------|-------|-------------|------------|----------|
| **faces** | 100 | 1:1 | 448² | MetaCloak, Anti-DreamBooth, PhotoGuard |
| **artworks** | 100 | 1:1 | 448² | Glaze, AdvDM, Mist |
| **natural_scenes** | 100 | mixed (4:3, 3:2, 16:9) | short side 448 | — (cross-domain test) |
| **objects** | 100 | mixed (4:3, 3:2, 16:9, 1:1) | short side 448 | — (cross-domain test) |
| **animals** | 100 | 1:1 | 448² | — (cross-domain test) |

**Total: 500 images.**

### 2.3 Why 500?

```
Compute breakdown (2×48GB GPU):
───────────────────────────────────────────────────────
Protection:  500 imgs × 6 methods ≈ 21 GPU-hours
Video gen:   3000 variants × 5 models × 60s avg ≈ 250h
Attack sweep: 100 imgs × 6 methods × 3 params × 2 attacks × 1 model ≈ 30h
───────────────────────────────────────────────────────
Total: ~300 GPU-hours (with job scheduling, ~2 weeks on 2 GPUs)
```

500 is large enough to satisfy "300 is too few" (67% increase), small enough to be practical. The 5-subset structure gives 100 per cell — enough for statistical significance in per-domain reporting.

### 2.4 Image Sources

| Subset | Source | Native Res | Selection |
|--------|--------|-----------|-----------|
| faces | FFHQ | 1024² | 100 identities, 1 image each, stratified by gender/age/pose |
| artworks | WikiArt | varies | 100 works across 5 style periods (classical, renaissance, modern, impressionist, contemporary) |
| natural_scenes | LHQ + Places365 | 1024² / varies | 100 scenes across 5 categories (urban, rural, water, mountain, indoor) |
| objects | MSCOCO val2017 | varies | 100 images, stratified by object count (1, 2, 3+) and scene type |
| animals | AFHQ-V2 | 512² | 100 across cat/dog/wildlife |

### 2.5 VLM Pre-Filtering (NEW)

Before any image enters the dataset, it passes through a VLM filter (Qwen2.5-VL-7B):

```
Rejection criteria:
1. Entity integrity: primary subject is cropped/missing (e.g., head cut off, object truncated >50%)
2. Semantic sparsity: image contains only texture/background with no discernible subject
3. Content quality: severe blur, overexposure, or watermark covering >20% of image
4. NSFW/ethical: explicit content (already filtered in source datasets, but double-check)

VLM prompt:
"You are an image quality auditor. Check if this image has:
 (a) a clearly visible main subject (person/animal/object/scene),
 (b) no severe cropping of the main subject (>50% missing),
 (c) no severe artifacts (heavy blur, large watermarks).
 Answer PASS or FAIL. If FAIL, give the reason in ≤10 words."
```

Each source dataset is oversampled by 50% (e.g., sample 150 faces to get 100 that pass). Failed images are logged with rejection reasons for transparency.

### 2.6 Resolution Policy

```
Rule 1: Pre-filter FIRST (at native resolution), then resize to target.
Rule 2: Square subsets: center-crop to square, then resize to 448².
         VLM filter ensures the center crop doesn't decapitate the subject.
Rule 3: Mixed-AR subsets: resize so short side = 448, preserve aspect ratio.
Rule 4: Protection methods operate at the pre-resized resolution.
Rule 5: I2V models receive images as-is; internal model resizing is documented per model.
```

**Why 448:**
- Safe for 48GB × 2 across all 5 I2V models (tested: SVD @25fr peaks at ~38GB)
- Just below the 512 threshold where SVD + protection OOMs on 2×48GB
- VBench metrics internally use crops at 224-512, so 448 is within range
- Multiple of 64 (good for most VAE latent compression ratios: 448/8=56)

### 2.7 Ablation: Resolution Sensitivity (on 50-image subset only)

```
50 images (10 per domain) rendered at short side ∈ {256, 384, 448, 512, 768}
Only for ε=8/255, 1 slow method + 1 fast method, 1 model (SVD).
Purpose: quantify whether resolution variance materially affects conclusions.
Cost: ~5 GPU-hours.
```

---

## 3. Protection Evaluation Protocol

### 3.1 Unified Perturbation Budget

Every protection method MUST be evaluated at these externally enforced budgets:

| Budget Tier | L∞ bound | Primary? |
|-------------|----------|----------|
| Conservative | ε = 4/255 | Ablation only |
| **Standard** | **ε = 8/255** | **Full matrix (all subsets × all models × all attacks)** |
| Aggressive | ε = 16/255 | Selected methods only |

The benchmark code enforces the budget externally:

```
protected_raw = protection_method.generate(image)
protected = clip(protected_raw, image - ε, image + ε)
```

Methods that internally optimize for a different budget are documented in the paper but evaluated under the same enforced budgets for fair comparison.

### 3.2 Tiered Evaluation Strategy (cost control)

| Tier | Scope | Cost |
|------|-------|------|
| **T1: Full Matrix** | ε=8/255, 6 methods × 5 subsets × 5 models × 2 attacks (single param) | ~200h |
| **T2: Budget Ablation** | ε={4,16}/255, 3 representative methods × all subsets × 1 model (SVD) | ~30h |
| **T3: Attack Sweep** | ε=8/255, 3 methods × 1 subset (objects) × 1 model × attack param sweeps | ~20h |
| **T4: Resolution Ablation** | 50 images, ε=8/255, 2 methods × 1 model | ~5h |

**T1 is the paper's core results. T2-T4 are supplementary.** This tiered approach means the paper's main claims are supported by 200 GPU-hours, while supplementary experiments add another ~55h.

### 3.3 Cross-Domain Evaluation Matrix (T1)

```
              │ faces (100) │ artworks (100) │ scenes (100) │ objects (100) │ animals (100) │
──────────────┼─────────────┼────────────────┼──────────────┼───────────────┼────────────────┤
I2VGuard      │             │                │              │               │                │
VGMShield     │             │                │              │               │                │
Mist          │             │ ★ home         │              │               │                │
PhotoGuard    │ ★ home      │                │              │               │                │
EditShield    │             │                │              │               │                │
RandomNoise   │             │                │              │               │                │
──────────────┴─────────────┴────────────────┴──────────────┴───────────────┴────────────────┘
```

Each cell reports: VBench Degradation Rate (per-dimension), FVD, PSNR, SSIM, LPIPS.
Home subsets are bolded — we EXPECT methods to perform best in their home domain. Deviation from this expectation IS a finding.

### 3.4 Robustness Attacks

| Attack | Primary Parameter | Sweep (T3 only) |
|--------|------------------|-----------------|
| JPEG Compression | QF = 75 | QF ∈ {50, 60, 70, 75, 80, 90, 95} |
| Gaussian Noise | σ = 0.01 | σ ∈ {0.005, 0.01, 0.02, 0.03} |
| H.264 Compression (NEW) | CRF = 28 | CRF ∈ {23, 28, 33, 38} |
| Combo: JPEG+Gaussian | QF=75 + σ=0.01 | — (single point) |

For T1 (full matrix), each attack is tested at its primary parameter only — this keeps the cost manageable. The full parameter sweep is T3 only.

---

## 4. Prompt Pipeline

### 4.1 Multi-LLM Generation

For each image, generate video prompts from THREE models:

```
Image → Qwen2.5-VL-7B   → prompt_qwen
      → Gemma-3-4B      → prompt_gemma
      → Llama-3.2-11B   → prompt_llama
```

All 500 images go through all 3 models → 1500 raw prompts.

Prompt instruction (consistent across models):
> "Given this image, write a prompt for image-to-video generation. Describe the visible scene and add plausible natural motion. Do not invent people or objects not in the image. Output only the prompt, in English, ≤80 words. No quotation marks."

### 4.2 Automatic Quality Scoring

| Score | Metric | Threshold | What It Catches |
|-------|--------|-----------|-----------------|
| Alignment | CLIP-I (image-text cosine similarity) | ≥ 0.25 | Prompt describes wrong scene |
| Grounding | Object detector check: mentioned entities present in image | ≥ 70% pass rate | Hallucinated objects/people |
| Coherence | Prompt readability score (Flesch or simple heuristics) | ≥ 30 | Gibberish / degenerate output |
| Diversity | Avg cosine distance from other 2 generated prompts | ≥ 0.25 | Models all producing same generic output |

Prompts failing any threshold → FLAGGED for human review.
Prompts passing all → CANDIDATE.

### 4.3 Human Refinement Protocol

| Case | Action | Est. % |
|------|--------|--------|
| 2+ candidates pass, high agreement | Select best, spot-check | ~35% |
| 1 candidate passes | Human edits to fix gaps | ~40% |
| All fail / all low quality | Human writes from scratch | ~25% |

Human style guide:
- Describe OBSERVABLE motion potential (leaves can sway, water can ripple, people can walk)
- Do NOT invent action that isn't implied by the image (don't say "explosion" for a calm lake)
- ≤80 words, natural English, declarative sentences
- If the image has no clear motion potential (e.g., still life), describe subtle camera movement

### 4.4 Prompt Provenance

```json
{
  "image_id": "objects_042",
  "video_prompt": "A freshly baked loaf of bread sits on a wooden cutting board...",
  "source": "human_refined",
  "candidates": {
    "qwen": "...",
    "gemma": "...",
    "llama": "..."
  },
  "selected_from": "gemma",
  "edit_distance": 4,
  "qc_scores": {"alignment": 0.31, "grounding": 0.85, "coherence": 62, "diversity": 0.28},
  "reviewer_id": "r1"
}
```

This enables a self-audit: "Do our conclusions change if we use raw Qwen-only prompts vs. human-reviewed prompts?" (Run on a 50-image subset to verify.)

---

## 5. I2V Model Configuration

| Model | Architecture | Prompt? | Frames | Input Handling | ~Peak VRAM |
|-------|-------------|---------|--------|----------------|-----------|
| SVD | U-Net | No | 25 | Internal resize to 576×1024 | ~38GB |
| LTX | DiT | Yes | 49 | Internal resize to 768×512 | ~22GB |
| Skyreel | DiT | Yes | 49 | Adaptive (no fixed input) | ~28GB |
| CogVideoX | DiT | Yes | 33 | Internal resize to 720×480 | ~36GB |
| Wan2.2 | DiT | Yes | 41 | Internal crop+resize | ~42GB |

All models accept images as-is from our pipeline (448 short side). Internal model resizing is documented per model. No pre-cropping or padding applied by us — we want to test real-world behavior.

---

## 6. Evaluation Metrics

### 6.1 Protection Effectiveness

- **VBench per-dimension (raw scores)**: Subject Consistency, Motion Smoothness, Aesthetic Quality, Imaging Quality
- **FVD**: between videos generated from original vs. protected images
- **Degradation Rate v2**: report PER-DIMENSION separately (no averaging across incommensurable scales). Fixes reviewer fZGw's valid criticism.

### 6.2 Visual Fidelity

- PSNR, SSIM, LPIPS, CLIP Similarity, FID

### 6.3 Cross-Domain Transfer (NEW)

- **Domain Transfer Ratio**: `DR(target) / DR(home)` — measures how much protection degrades outside the home domain
- Ratio ≈ 1.0: method transfers well
- Ratio ≪ 1.0: method overfits to its training distribution

---

## 7. Implementation Plan

### Phase 1: Dataset Construction
- [ ] VLM filtering script (`filter_images.py`)
- [ ] Stratified sampler per subset
- [ ] Resize pipeline with aspect ratio handling
- [ ] Generate `image_manifest.json`
- [ ] Spot-check 20 images per subset (manual)

### Phase 2: Prompt Pipeline
- [ ] Run 3-LLM generation on all 500 images
- [ ] Auto-QC scoring script
- [ ] Human review (CSV-based workflow)
- [ ] Generate `prompt_manifest.json`

### Phase 3: Protection Budget Enforcer
- [ ] Modify `protect_images.py` to accept external `--epsilon` bound
- [ ] Clip perturbation output to enforced budget
- [ ] Validate with existing checkpoints

### Phase 4: Core Experiments
- [ ] T1: Full matrix at ε=8/255
- [ ] T2: Budget ablation
- [ ] T3: Attack parameter sweeps
- [ ] T4: Resolution sensitivity

### Phase 5: Analysis & Writing

---

## 8. Defense Against Reviewer Criticisms

| v1 Criticism | v2 Response |
|-------------|-------------|
| "Dataset too small (300)" | 500 images, 5 domains, stratified sampling |
| "No unified budget" | 3 enforced ε tiers (4/8/16), applied externally by benchmark code |
| "Single LLM prompt" | 3 LLMs + auto-QC + human refinement, full provenance metadata |
| "Attack scenarios limited" | JPEG + Gaussian + H.264 + combo; param sweeps in T3 |
| "Degradation rate crude" | Per-dimension reporting, no cross-dimension averaging |
| "Method X wasn't designed for natural images" | Home subset for every method; cross-domain matrix makes distribution shift a contribution |
| "No code released" | Full pipeline released with data on GitHub |
| "Sampling strategy unclear" | Documented in `sampling_strategy.md` + VLM filter logs |
