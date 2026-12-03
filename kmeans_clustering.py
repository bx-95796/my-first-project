# -*- coding: utf-8 -*-
"""
作业：用 K-means 给数据分组
要求：
1. 标准化数据（StandardScaler）
2. 用 KMeans(n_clusters=3) 聚类，打印每个簇的样本数
3. 画散点图，按聚类标签着色，看三组是否能分得清
"""

import os
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# 图片保存到脚本所在目录
OUT_DIR = os.path.dirname(os.path.abspath(__file__))


# ---------- 1. 准备数据：生成天然三簇的二维数据（离线可用） ----------
# centers=3 表示真实有 3 个簇；cluster_std 控制簇内离散程度
X, y_true = make_blobs(n_samples=300, centers=3, cluster_std=1.0, random_state=42)
print(f"样本数：{X.shape[0]}，特征数：{X.shape[1]}")


# ---------- 2. 标准化数据 ----------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# ---------- 3. K-means 聚类（k=3） ----------
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
kmeans.fit(X_scaled)
labels = kmeans.labels_                 # 每个样本被分到的簇编号
centers = kmeans.cluster_centers_       # 每个簇的中心坐标


# ---------- 4. 打印每个簇的样本数 ----------
for i in range(kmeans.n_clusters):
    count = int(np.sum(labels == i))
    print(f"簇 {i}：{count} 个样本")


# ---------- 5. 画散点图：按聚类标签着色 ----------
plt.rcParams["font.sans-serif"] = ["SimHei"]   # 正常显示中文
plt.rcParams["axes.unicode_minus"] = False     # 正常显示负号

plt.figure(figsize=(7, 6))
# c=labels 按簇标签着色，不同颜色代表不同分组
scatter = plt.scatter(X_scaled[:, 0], X_scaled[:, 1],
                      c=labels, cmap="viridis", alpha=0.7, edgecolors="k", linewidths=0.3)

# 用五角星标出簇中心
plt.scatter(centers[:, 0], centers[:, 1], marker="*", s=300,
            c="red", edgecolors="k", label="簇中心")

plt.xlabel("特征 1（标准化后）")
plt.ylabel("特征 2（标准化后）")
plt.title("K-means 聚类结果（k=3）")
plt.legend()
plt.colorbar(scatter, label="聚类标签")
plt.tight_layout()

out_png = os.path.join(OUT_DIR, "K-means聚类散点图.png")
plt.savefig(out_png, dpi=150)
print(f"散点图已保存：{out_png}")
plt.show()
