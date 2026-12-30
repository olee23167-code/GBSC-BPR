# 基于残差回填与自适应传播的粒球图像聚类

本项目研究如何将粒球级谱坐标回填到图像样本，以及如何为不同近邻图选择传播步数。单步回填合并跨球边权，保留同球边对节点度的贡献。多步传播以首步的度加权离差为基准，在离差保留比例首次降至阈值或达到 48 步时停止。

## 快速开始

在仓库根目录使用 Python 3.12 创建虚拟环境。以下命令适用于 Windows PowerShell。

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python boundary60.py --check-identity
python benchmark.py main --quick --output smoke
```

第一项检查在 12 个构造图上比较跨球残差与直接平滑的结果。第二项使用 scikit-learn 自带的 Digits 数据进行小规模实验。两项都无需另外下载数据集。

## 主要代码

| 文件 | 用途 |
| --- | --- |
| [benchmark.py](benchmark.py)、[legacy_gbsc.py](legacy_gbsc.py) | 粒球划分、球图构建和谱聚类基线 |
| [neighborhood.py](neighborhood.py)、[boundary60.py](boundary60.py) | 样本近邻图、跨球边权归并及单步回填 |
| [adaptive.py](adaptive.py)、[audit_adaptive.py](audit_adaptive.py) | 单步逐点调权和消融对照 |
| [lifting.py](lifting.py)、[audit_lifting.py](audit_lifting.py) | 多步传播、停止阈值选择与复核 |
| [lifting_starts.py](lifting_starts.py)、[shared_starts.py](shared_starts.py) | 共享初始样本的对照实验 |
| [scale60.py](scale60.py)、[repeat_timing.py](repeat_timing.py) | 大规模聚类和分阶段计时 |
| [anchor60.py](anchor60.py)、[sc_fagc.py](sc_fagc.py) | 粒球锚图与 SC-FAGC 对照 |
| [extract_resnet.py](extract_resnet.py)、[extract_dino.py](extract_dino.py) | 冻结模型的视觉特征提取 |
| [transfer.py](transfer.py)、[feature_compare.py](feature_compare.py)、[feature_fusion.py](feature_fusion.py) | 图像表征对照及特征融合 |

## 运行主要实验

数据、预训练权重和实验结果由运行者在本地准备。执行 `python download_datasets.py` 下载 MNIST、Fashion-MNIST 和 KMNIST。将 [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) 的 Python 或二进制版压缩包放在 `datasets/CIFAR-10/`，保留原文件名，再执行 `python scale60.py --prepare-cifar`。

使用独立的 Python 3.10 环境安装 `requirements-deep.txt` 后，按需生成特征缓存。

```powershell
python extract_resnet.py --split train --download
python extract_resnet.py --split test --download
python extract_dino.py --download
```

回到主环境，先在块 0、1 上调参，再用块 2–4 复核。每块包含 10 000 张图像，CIFAR-10 的两种表征共用样本索引。

```powershell
python lifting.py --blocks 0 1
python audit_lifting.py tune
python lifting.py --blocks 2 3 4
python audit_lifting.py check
python lifting_starts.py
python lifting_figure.py
```

单步调权实验使用下列命令。绘图和核验脚本需要前序实验生成的记录。

```powershell
python adaptive.py test
python adaptive.py full
python shared_starts.py
python audit_adaptive.py
python adaptive_figures.py
```

复现 SC-FAGC 的 Segment 对照时，将 [UCI Image Segmentation](https://archive.ics.uci.edu/dataset/50/image+segmentation) 压缩包保存为 `datasets/image_segmentation.zip`。对照结果来自独立实现。相关方法见 [GBSC](https://github.com/xjnine/GBSC) 和 [SC-FAGC](https://proceedings.mlr.press/v306/jiachen26a.html)。
