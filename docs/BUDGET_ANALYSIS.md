# VID-Shield Perturbation Budget Analysis

## 当前实现 (protect.py)

**External Budget Enforcement** (Spec 3.1):
```python
def enforce_budget(protected_raw, original, eps):
    """Project into L-inf eps-ball around original, then [0,1]."""
    protected = clamp(protected_raw, original - eps, original + eps)
    protected = clamp(protected, 0.0, 1.0)
    return protected
```

**关键设计:**
- Benchmark统一enforce budget，不依赖方法内部实现
- 每个方法输出后都clip到eps-ball: `||protected - original||_∞ ≤ eps`
- 保证公平对比：所有方法受同样约束

---

## 现有方法的内部epsilon

| 方法 | 内部默认epsilon | 备注 |
|-----|----------------|------|
| PhotoGuard | 16/255 | PGD-style encoder attack |
| EditShield | 4/255 | DCT mid-frequency |
| Mist | 17 | **注意：可能是[0,255]尺度** |
| I2VGuard | 16/255 | Temporal-aware |
| VGMShield | ? | 需检查 |
| MPGAP | 16/255 | Multi-prompt |
| ExpGuard | ? | Expected loss |
| RandomNoise | ? | Baseline |

**问题1: Mist的epsilon=17可能是不同scale**
- 其他方法: [0,1]归一化空间，16/255 ≈ 0.0627
- Mist: epsilon=17可能是[0,255]空间 → 17/255 ≈ 0.0667
- 需要验证Mist代码的输入输出范围

---

## 审稿人关注点: Budget Grid Design

### 当前问题
- 代码默认`--epsilon 8.0` (8/255 = 0.031)
- 但很多方法内部用16/255 (0.0627)
- **只测单一budget → 无法展示budget-performance trade-off**

### 推荐Budget Grid

基于CVPR/ICCV图像对抗样本文献惯例 + 审稿人期望：

#### **方案A: 细粒度grid (5个点)**
```python
BUDGETS = [4/255, 8/255, 12/255, 16/255, 20/255]
         = [0.0157, 0.0314, 0.0471, 0.0627, 0.0784]
```
- **4/255**: EditShield默认，较小扰动
- **8/255**: 当前默认，轻度保护
- **12/255**: 中等
- **16/255**: 多数方法默认，强保护
- **20/255**: 上界，观察饱和点

**优点:** 展示完整trade-off曲线  
**缺点:** 5×8方法×500图 = 20,000次保护，计算量大

---

#### **方案B: 稀疏grid (3个点, 推荐)**
```python
BUDGETS = [8/255, 16/255, 24/255]
         = [0.0314, 0.0627, 0.0941]
```
- **8/255**: 低budget baseline
- **16/255**: 多数方法设计点，**主要对比**
- **24/255**: 高budget上界，测试是否饱和

**优点:** 覆盖关键区间，计算量可控  
**缺点:** 可能miss中间细节

---

#### **方案C: 聚焦主流 (2个点, 最小)**
```python
BUDGETS = [8/255, 16/255]
```
- 对比低/高两个典型budget
- **仅当算力极度受限时使用**

---

## Perceptual Budget约束

**L-inf vs LPIPS:**
- 当前: 纯L-inf约束
- 可选: 加LPIPS < threshold (e.g., 0.1)
- 文献参考: 
  - CleanCLIP (CVPR'24): LPIPS < 0.05
  - Anti-DreamBooth (ICCV'23): 只用L-inf

**建议:** 
- Main results: L-inf only (简洁可比)
- Ablation: 加LPIPS约束的效果

---

## 实施建议

### Phase 1: Sanity Check (优先)
1. 检查每个方法的实现正确性
2. **修复Mist的epsilon scale问题**
3. 验证enforce_budget在所有方法上work

### Phase 2: Budget Grid Experiment
```bash
for eps in 8 16 24; do
    for method in PhotoGuard EditShield Mist I2VGuard ...; do
        python protect.py --epsilon $eps --protection_method $method \
            --input_dir VID-Shield/images/subset --output_dir results/$method/eps$eps
    done
done
```

### Phase 3: Analysis
- Plot: epsilon vs effectiveness (CLIP-score, success rate)
- Plot: epsilon vs image quality (PSNR, LPIPS)
- **Key insight**: 找到pareto frontier (最小eps实现有效保护)

---

## Reviewer Response Template

> **Q: "只测单一budget不足以展示方法性能"**
> 
> A: We evaluate all methods under **three perturbation budgets** (ε = 8/255, 16/255, 24/255) to show the effectiveness-imperceptibility trade-off. The 16/255 budget aligns with prior work [PhotoGuard, I2VGuard] as the standard protection strength, while 8/255 and 24/255 capture the lower and upper bounds. Figure X shows protection effectiveness curves across budgets, revealing that [key finding, e.g., "I2VGuard saturates at 16/255 while EditShield continues improving"].

---

## 待办事项

- [ ] Task #19-23: Sanity check所有方法
- [ ] 修复Mist的epsilon scale
- [ ] 确认最终budget grid (建议: 8/16/24)
- [ ] 实现batch budget sweep脚本
- [ ] 绘制epsilon-performance curves
