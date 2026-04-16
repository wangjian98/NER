# SBHTC: Semantic-Boosted Hierarchical Type-aware Chinese Medical NER

基于语义增强层级分类的中文医学命名实体识别系统，支持全样本监督学习和少样本（Few-shot）Episodic 原型网络学习。

## 项目结构

```
sbhtc-experiment/
├── baselines/                        # 基线模型
│   ├── bert_crf.py                  # BERT-CRF 基线
│   ├── llm_fewshot.py               # LLM Few-shot 基线
│   └── llm_fewshot_statistical.py   # 统计小样本（字典匹配）
├── data/                            # 数据集
│   ├── IMCS-V2_train.json           # 训练集 (4512 条)
│   ├── IMCS-V2_dev.json             # 验证集
│   ├── IMCS-V2_test.json            # 测试集 (919 条)
│   └── dataset.py                   # 数据加载模块
├── models/                          # 模型代码
│   ├── embedding.py                 # CharTransformer 编码器
│   └── sbhtc.py                     # SBHTC 模型 + 训练器
├── utils/                           # 工具模块
│   ├── evaluator.py                 # NER 评测指标
│   └── dataset.py                   # 数据集工具
├── results/                         # 实验结果
│   ├── episodic_results.json        # Episodic 实验结果
│   ├── fewshot_results.json         # Few-shot 对比实验结果
│   └── experiment_[A-D]_result.json # 消融实验结果
├── episodic_experiment.py            # 端到端 Episodic SBHTC 实验
├── fewshot_experiment.py             # 原型网络 Few-shot 实验
├── run_experiment.py                 # SBHTC 训练入口
└── run_full_experiment.py            # 完整实验对比入口
```

## 实体类型

| 标签 | 含义 |
|------|------|
| SX | 症状（Symptom） |
| DN | 药品名（Drug Name） |
| DC | 诊断（Diagnosis） |
| EX | 检查（Examination） |
| OP | 操作（Operation） |

## 环境依赖

```bash
pip install torch transformers torchcrf scikit-learn tqdm numpy
```

## 快速开始

### 全样本监督学习

```bash
python run_experiment.py --epochs 15 --contrastive_weight 0.01
```

### Few-shot 原型网络实验

```bash
python fewshot_experiment.py
```

### 端到端 Episodic SBHTC 实验

```bash
python episodic_experiment.py
```

## 实验结果

### 全样本监督学习

| 算法 | Precision | Recall | F1 |
|------|----------|--------|-----|
| BERT-CRF (5ep) | 0.7992 | 0.8175 | 0.8083 |
| SBHTC D (15ep, weight=0.01) | 0.8048 | 0.8056 | **0.8052** |
| SBHTC C (10ep, EX×2) | 0.8008 | 0.7896 | 0.7952 |

### Few-shot 5-way 5-shot

| 算法 | F1 | 说明 |
|------|-----|------|
| Proto-SBHTC K (端到端 Episodic) | **0.7776** | 端到端训练全部参数 |
| Proto-SBHTC I (端到端 Episodic) | 0.7424 | 无对比损失 |
| Proto-SBHTC F (冻结编码器) | 0.4376 | 仅原型层更新 |
| Statistical-FewShot | 0.7435 | 字典匹配 |

### 关键发现

1. **端到端 Episodic 训练是核心突破**：从冻结编码器的 F1=0.4032 提升到 F1=0.7776（+93%相对提升）
2. **EX（检查）类型在 Few-shot 设定下表现最优**：Proto-SBHTC K 达到 EX F1=0.9174，远超全样本监督的 0.6391
3. **标注效率提升两个数量级**：仅用 5-shot（~25 个支持实体）接近全量 4512 条数据的效果

## 方法论

### SBHTC 模型架构

SBHTC（Semantic-Boosted Hierarchical Type-aware NER）采用多任务学习框架：

- **CharTransformer Encoder**：2层 Transformer，256维，字符级编码（离线模式）
- **Boundary Detector**：边界检测模块，预测 B/I 标签
- **Hierarchical Type Classifier**：两级分类器（粗粒度→细粒度）
- **Negative Sample Injector**：难负例生成模块
- **CRF Layer**：序列标注层，学习 BIO 标签转移

### 损失函数

```
L_total = CRF_loss 
         + λ₁ × Boundary_loss 
         + λ₂ × Contrastive_loss 
         + λ₃ × Hierarchical_loss 
         + λ₄ × Negative_loss
```

### 端到端 Episodic 原型网络

每个 Episode（5-way × 5-shot）：
1. 从支持集提取实体跨度 mean-pooling 表征
2. 计算各类原型向量
3. 用 CRF loss 端到端更新全部 SBHTC 参数
4. 用最近邻原型对查询集分类

## License

MIT
