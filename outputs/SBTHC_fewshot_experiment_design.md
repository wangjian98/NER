# SBTHC 端到端少样本训练实验设计
**对比：5-way-5-shot vs 10-way-10-shot**

---

## 1. 实验目标

评估 SBTHC（Sparse Bayesian Hierarchical Topic Model）在不同 N-way K-shot 配置下的：
- **主题学习质量**（ coherence、内聚性）
- **少样本泛化能力**（分类/回归任务）
- **计算效率与资源消耗**

---

## 2. 实验配置

| 参数 | 配置 A | 配置 B |
|------|--------|--------|
| **N-way（类别数）** | 5 | 10 |
| **K-shot（每类样本数）** | 5 | 10 |
| **Meta-batch size** | 4 | 4 |
| **Inner lr** | 0.01 | 0.01 |
| **Outer lr** | 0.001 | 0.001 |
| **Epochs（meta-train）** | 100 | 100 |
| **Early stopping** | patience=15 | patience=15 |

---

## 3. 评估指标体系

### 3.1 主题质量指标
| 指标 | 说明 | 期望 |
|------|------|------|
| **C_v Topic Coherence** | 基于滑动窗口的词向量余弦相似度 | 越高越好 |
| **UMass Coherence** | 基于共现矩阵的 PMI | 越高越好 |
| **Topic Diversity** | 唯一 top words 比例 | 越高越好 |
| **KL Divergence** | 主题分布的稀疏性（SB 特性） | 适度稀疏为优 |

### 3.2 少样本任务性能
| 指标 | 说明 |
|------|------|
| **5-shot Accuracy** | 5个样本下的分类准确率 |
| **10-shot Accuracy** | 10个样本下的分类准确率 |
| **95% Confidence Interval** | 多次采样的置信区间 |
| **Win-Rate** | 对比基线的胜率 |

### 3.3 资源与效率
| 指标 | 配置 A | 配置 B |
|------|--------|--------|
| 单 episode 训练时间 | — | — |
| GPU 显存峰值 | — | — |
| 收敛所需 episode 数 | — | — |

---

## 4. 实验流程

```
数据准备
    ├── 训练集 → episode 采样（support + query）
    ├── 验证集 → 固定测试 episode
    └── 测试集 → 最终评估

配置 A（5-way-5-shot）
    ├── Episode Sampling
    ├── Inner Loop（Task-adapted）
    ├── Outer Loop（Meta-update）
    └── 记录所有指标

配置 B（10-way-10-shot）
    ├── Episode Sampling
    ├── Inner Loop
    ├── Outer Loop
    └── 记录所有指标

结果对比分析
    ├── 统计显著性检验（t-test / Wilcoxon）
    ├── 指标雷达图
    └── 资源效率曲线
```

---

## 5. 预期对比结论

| 维度 | 5-way-5-shot 预期 | 10-way-10-shot 预期 |
|------|------------------|---------------------|
| **主题质量** | 中等，稀疏信号强 | 更好，样本更充分 |
| **泛化能力** | 在极低样本下更稳定 | 中等样本下更鲁棒 |
| **计算成本** | 更低（样本少、类别少） | 更高（2x 样本 + 2x 类别） |
| **过拟合风险** | 低（少样本强制正则化） | 中等 |
| **边际收益** | 样本效率高 | 样本量增加但非线性收益 |

---

## 6. 注意事项

1. **数据采样策略**：每次实验使用相同的随机种子，保证可比性
2. **多次运行**：至少 5 次独立运行，取均值和方差
3. **SBTHC 先验参数**：sparsity prior 强度在两种配置下保持一致
4. **层次结构**：若 SBTHC 有层级，需要对齐各级别的 K-shot 设置

---

## 7. 输出模板

```json
{
  "config": "5-way-5-shot | 10-way-10-shot",
  "topic_coherence_cv": 0.XXX,
  "topic_coherence_umass": 0.XXX,
  "topic_diversity": 0.XXX,
  "fewshot_accuracy": 0.XXX,
  "ci95": [0.XXX, 0.XXX],
  "train_time_per_episode_s": X.XX,
  "gpu_memory_mb": XXXX
}
```
