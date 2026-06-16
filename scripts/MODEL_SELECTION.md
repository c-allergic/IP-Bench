# VID-Shield I2V Model Selection

## Selected Models (4个)

我们选择以下4个Image-to-Video模型进行benchmark评估，覆盖不同架构范式和能力水平：

### 1. **Wan2.2-TI2V-5B** (保留)
- **Architecture**: Flow Matching (Rectified Flow)
- **Size**: 5B parameters
- **Why**: 
  - 代表新一代flow-based生成范式，相比diffusion更高效
  - 阿里巴巴最新I2V模型，工业界前沿
  - 推理速度快，质量高

### 2. **CogVideoX-5B-I2V** (保留)
- **Architecture**: Diffusion Transformer (DiT)
- **Size**: 5B parameters  
- **Why**:
  - 清华开源baseline，社区认可度高
  - 3D Full Attention架构，时空联合建模能力强
  - 代表学术界主流diffusion架构

### 3. **Stable Video Diffusion (SVD)** (保留)
- **Architecture**: Latent Diffusion Model (LDM)
- **Size**: ~1.5B parameters
- **Why**:
  - Stability AI工业标准baseline，被广泛对比
  - 基于Stable Diffusion v2.1，latent space架构成熟
  - 虽然较老(2023)但仍是经典参考点

### 4. **SkyReels-V2-I2V-1.3B** (保留)
- **Architecture**: Flow Matching + Efficient Design
- **Size**: 1.3B parameters (轻量级)
- **Why**:
  - 参数最少但性能不差，代表效率frontier
  - 540P分辨率专注短视频场景，贴近实际应用
  - 测试protection在轻量模型上的效果

---

## Removed Models

### ❌ LTX-Video (已删除)
- **Reason**: 架构与flow matching类似但不如Wan；模型检查点已删除(释放90GB空间)

### ❌ HunyuanVideo-I2V (已删除)  
- **Reason**: 腾讯模型，架构与CogVideoX类似(都是DiT)；检查点已删除

---

## Architecture Coverage

| Architecture | Model | Size | Release |
|-------------|-------|------|---------|
| **Flow Matching** | Wan2.2 | 5B | 2025-02 |
| **Diffusion Transformer** | CogVideoX | 5B | 2024-08 |
| **Latent Diffusion** | SVD | 1.5B | 2023-11 |
| **Efficient Flow** | SkyReels | 1.3B | 2024-07 |

**Diversity**: 4种不同架构范式，3个参数规模(1.3B/1.5B/5B)，覆盖2023-2025时间跨度

---

## Evaluation Rationale

1. **架构多样性**: Flow Matching (Wan/SkyReels) vs Diffusion (CogVideoX/SVD)，测试protection对不同生成机制的鲁棒性
2. **参数规模**: 1.3B → 5B，测试model capacity对protection effectiveness的影响
3. **工业/学术**: 工业界前沿(Wan/SVD) + 学术baseline(CogVideoX) + 效率优化(SkyReels)
4. **时间跨度**: 从经典SVD(2023)到最新Wan(2025)，覆盖I2V技术演进
