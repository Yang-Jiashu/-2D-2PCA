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

将 FERET 数据放在 `feret/dataset/`，在该目录下用 `fa/` 和 `fb/` 分别存放训练和测试图像。支持 .tif 和 .tiff，可包含子目录。文件名中第一个下划线之前的部分用作人物标签。

```bash
cd feret
python experiment.py ./dataset
```

也可以传入其他数据目录：

```bash
python experiment.py /path/to/feret/dataset --threshold 0.95
```

### ORL

将 ORL 数据放在 `orl/archive/`，每人一个子目录，至少含两张 .pgm 图像。程序按目录名和文件名排序，再按人物分层等分训练集和测试集，随机种子为 42。旧版依赖文件系统返回的顺序，实验结果可能变化。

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
