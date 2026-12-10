# 2D-2PCA

使用 NumPy 实现 2DPCA 与 (2D)²PCA，并通过最近邻分类器比较两种降维方法在 FERET、ORL 人脸数据集上的表现。

## 功能

- 图像加载、灰度化与统一缩放到 60 × 60
- 训练集均值中心化
- 2DPCA 与 (2D)²PCA 特征提取
- 按累计特征值贡献率选择投影维度
- 使用 1-NN 评估分类准确率

## 安装

建议使用 Python 3.10 或更新版本：

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

## 运行实验

### FERET

将 FERET 数据放在 `feret/dataset/`，目录路径中分别使用 `fa` 和 `fb` 区分训练、测试图像：

```bash
cd feret
python experiment.py ./dataset
```

也可以传入其他数据目录：

```bash
python experiment.py /path/to/feret/dataset --threshold 0.95
```

### ORL

将 ORL 数据放在 `orl/archive/`，每个人物一个子目录，图像使用 `.pgm` 格式：

```bash
cd orl
python experiment.py ./archive
```

`--threshold` 控制累计特征值贡献率，取值范围为 `(0, 1]`。

## 目录

```text
├── feret/               # FERET 数据加载、算法实现与实验入口
├── orl/                 # ORL 数据加载、算法实现与实验入口
├── train_200_FERET/     # 早期训练脚本与 Notebook
└── requirements.txt
```

## 测试

测试使用合成图像，不需要下载人脸数据集：

```bash
python -m unittest discover -s tests -v
```

## 说明

本仓库是算法学习与研究实验代码，不提供预训练模型。数据集请遵循其原始许可与使用条款。
