# IP-Bench: Image Protection Benchmark against I2V Generation

Benchmark for evaluating image protection algorithms against image-to-video (I2V) generation models.

## Protection Algorithms

- **PhotoGuard** — CLIP-guided adversarial perturbation
- **EditShield** — InstructPix2Pix-based protection
- **Mist** — Diffusion latent space attack
- **I2VGuard** — SVD-targeted temporal protection
- **VGMShield** — Video generation model shield

## Attack Methods (Post-processing)

- Gaussian noise
- JPEG compression
- H.264 compression

## Video Generation Models

- SVD (Stable Video Diffusion)
- Wan (Wan2.1-I2V)
- Skyreel

## Usage

```bash
# Protect dataset
python protect_dataset.py --algo I2VGuard --budget 16 --device cuda

# Apply attacks
python run_attacks.py I2VGuard 16 noise cuda

# Generate videos
python generate_svd_videos.py original 16
```
