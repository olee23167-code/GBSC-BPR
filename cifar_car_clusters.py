"""Rebuild the two-seed CIFAR-10 automobile failure exhibit from archived labels."""
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import numpy as np
from scipy.optimize import linear_sum_assignment

NAMES = ("飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车")
CAR = 1


def matched(y, pred):
    """按全部样本的列联表独立匹配每个种子的簇编号。"""
    counts = np.zeros((10, 10), dtype=np.int64)
    np.add.at(counts, (y, pred), 1)
    rows, cols = linear_sum_assignment(-counts)
    lookup = np.empty(10, dtype=np.int64)
    lookup[cols] = rows
    return lookup[pred]


def get_groups(root, y, seed):
    folder = root / "results" / "boundary60_labels"
    outputs = []
    for method in ("BPR-NC", "NC-Soft"):
        raw = np.load(folder / f"CIFAR-10_{seed}_{method}.npy", allow_pickle=False)
        if raw.shape != y.shape or raw.max() >= 10 or raw.min() < 0:
            raise ValueError(f"{method} 种子 {seed} 的预测形状或簇编号有误")
        outputs.append(matched(y, raw))
    if not np.array_equal(*outputs):
        raise ValueError(f"种子 {seed} 下，两方法匹配后的标签有差异，请核对数据。")
    return [np.flatnonzero((y == CAR) & (outputs[0] == k)) for k in range(10)]


def draw(images, groups, n, output):
    candidates = ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC", "SimHei", "PingFang SC")
    available = {f.name for f in font_manager.fontManager.ttflist}
    font = next((name for name in candidates if name in available), None)
    if font is None:
        raise RuntimeError("需要安装中文字体，如微软雅黑或 Noto Sans CJK SC。")
    plt.rcParams["font.family"] = font
    width, height = 1520, 1136
    fig = plt.figure(figsize=(width / 130, height / 130), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, width), ylim=(height, 0))
    ax.axis("off")
    ink, light = "#14181c", "#4c5359"

    def text(x, y, name, size=15, bold=False, align="left", color=ink):
        ax.text(x, y, name, va="center", ha=align, color=color, fontsize=size,
                fontweight="bold" if bold else "normal")

    def line(y, color, lw=0.7):
        ax.plot([10, width - 10], [y, y], c=color, lw=lw)

    text(10, 32, "CIFAR-10 汽车样本在 BPR-NC 各簇中的分布", 20, True)
    text(width - 10, 33, "真实类别为汽车的 6 000 张图像", 15, align="right", color=light)
    line(68, ink, 1.35)
    text(79, 104, "匹配簇名", 15, True, "center")
    for seed, start in enumerate((174, 846)):
        text(start, 104, f"种子 {seed}   占比", 15, True)
        text(start + 330, 104, "张数", 15, True, "right")
        text(start + 505, 104, "汽车样本", 15, True, "center")
    line(139, ink)
    order = sorted(range(10), key=lambda k: -len(groups[0][k]))
    for row, k in enumerate(order):
        center = 182 + row * 86
        focus = k == CAR
        if focus:
            ax.add_patch(Rectangle((10, center - 42), width - 20, 84, fc="#e8ebed", ec="none"))
        text(79, center, NAMES[k], 16, focus, "center")
        for seed, start in enumerate((174, 846)):
            ids = groups[seed][k]
            share = len(ids) / n
            ax.add_patch(Rectangle((start, center - 8), 690 * share, 16,
                                   fc=ink if focus else "#68737d", ec="none"))
            text(start + 238, center, f"{share:.2%}", 14.5, focus, "right")
            text(start + 330, center, f"{len(ids):,}", 14.5, focus, "right")
            for j, i in enumerate(ids[:4]):
                left = start + 362 + j * 74
                axis = fig.add_axes((left / width, 1 - (center + 32) / height,
                                     64 / width, 64 / height))
                axis.imshow(images[i].transpose(1, 2, 0), interpolation="nearest")
                axis.axis("off")
        if row != len(order) - 1:
            line(center + 43, "#d5d9dc", 0.45)
    line(999, ink, 1.2)
    text(11, 1036, "每个种子在全部 60 000 张图像上独立进行匈牙利匹配。簇名用于对齐评价，同名簇的成员可随种子变化。", 14, color=light)
    text(11, 1086, "占比分母为 6 000。各组展示按原始索引升序排列的前 4 张汽车图像，按种子 0 的占比降序排列各行。", 14, color=light)
    fig.savefig(output, dpi=300, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    folder = args.root / "datasets" / "CIFAR-10"
    y = np.load(folder / "labels.npy", allow_pickle=False)
    images = np.load(folder / "images.npy", mmap_mode="r", allow_pickle=False)
    n = int((y == CAR).sum())
    if n != 6000 or images.shape != (60000, 3, 32, 32) or y.shape != (60000,):
        raise ValueError("预期 CIFAR-10 合并后的 60 000 张图像，其中汽车 6 000 张。")
    groups = [get_groups(args.root, y, s) for s in (0, 1)]
    for s, rows in enumerate(groups):
        if sum(map(len, rows)) != n:
            raise ValueError("汽车样本计数不符。")
        print(f"seed {s}", {k: len(v) for k, v in zip(NAMES, rows)})
        if len(rows[CAR]):
            print("汽车簇中真实汽车图像的 RGB 通道总体均值", float(images[rows[CAR]].mean()))
    print("两次均落入匹配为汽车的簇的汽车图像数", len(np.intersect1d(groups[0][CAR], groups[1][CAR])))
    draw(images, groups, n, args.root/"results"/"figures"/"cifar_car_clusters.png")


if __name__ == "__main__":
    main()
