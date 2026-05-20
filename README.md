# LLM 注意力机制可视化实验课

用 GPT-2-small (124M) 拆解"Prompt 如何改变注意力"的黑盒机制。四堂递进式实验课，让学生在 Jupyter Notebook 中亲眼看到注意力的数学本质。

## 实验概览

| 实验 | 主题 | 核心可视化 |
|------|------|-----------|
| Lab 1 | 概率漏斗 | 不同上下文的 next-token 概率分布柱状图 |
| Lab 2 | 注意力热力图 | Q-K 点积产生的 attention heatmap |
| Lab 3 | 多头注意力专家 | BertViz 连线图 + Head 重要性矩阵 |
| Lab 4 | 高维空间手电筒 | Embedding UMAP 降维散点图 + 辐射圈 |

## 因果链（四课串联）

```
向量空间邻近 (Lab 4)
    ↓
Q-K 点积高分 (Lab 2)
    ↓
特定 Head 激活 (Lab 3)
    ↓
概率分布偏移 (Lab 1)
    ↓
模型输出改变
```

## 快速开始

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

首次运行会下载 GPT-2 模型（~537MB），缓存在 `~/.cache/huggingface/hub/`。

## 环境要求

- Python 3.9+
- 无需 GPU（CPU 即可运行所有实验）
- 约 2GB 磁盘空间（venv + 模型缓存）

## 文件结构

```
├── utils.py                           # 共享工具函数
├── lab1_probability_funnel.ipynb      # 实验一：概率漏斗
├── lab2_attention_heatmap.ipynb       # 实验二：注意力热力图
├── lab3_multihead_experts.ipynb       # 实验三：多头注意力专家
├── lab4_embedding_space.ipynb         # 实验四：高维空间可视化
└── requirements.txt                   # Python 依赖
```

## 技术栈

- **模型**: GPT-2-small (12层, 12头, 768维, 124M参数)
- **框架**: transformers, PyTorch
- **可视化**: matplotlib, seaborn, BertViz, UMAP
