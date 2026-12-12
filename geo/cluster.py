# -*- coding: utf-8 -*-
"""主题聚类与时空聚类。

只做语义的聚类直接对文档主题向量跑 KMeans 或层次聚类；时空
聚类把坐标与主题向量拼在同一个特征空间，坐标保持米制，主题
向量缩放到与米可比，这样 eps 仍然是可解释的距离而不是抽象
的标准差单位。
"""

import numpy as np

from ._deps import require

EARTH_R = 6371008.8


def _normalize_rows(arr, norm):
    if norm is None:
        return arr
    if norm == 'l1':
        scale = np.abs(arr).sum(axis=1, keepdims=True)
    elif norm == 'l2':
        scale = np.sqrt((arr ** 2).sum(axis=1, keepdims=True))
    else:
        raise ValueError('norm 只接受 l1、l2 或 None')
    scale[scale == 0] = 1.0
    return arr / scale


def cluster_topics(doc_topic, k=5, method='kmeans', norm=None, seed=42):
    """对文档主题向量聚类，返回标签、中心与目标函数值。

    norm='l1' 时先把每个文档的主题分布归一，适合文档长度差异大
    的语料；不归一则长度会主导欧氏距离。
    """
    arr = np.asarray(doc_topic, dtype='float64')
    if arr.ndim != 2:
        raise ValueError('doc_topic 需要 n 行 k 列')
    n = arr.shape[0]
    k = int(k)
    if k < 1 or k > n:
        raise ValueError('k 需在 1 到样本数之间')

    features = _normalize_rows(arr, norm)

    if method == 'kmeans':
        sklearn_cluster = require('sklearn.cluster', extra='geo')
        model = sklearn_cluster.KMeans(n_clusters=k, n_init=10, random_state=seed)
        labels = model.fit_predict(features)
        centers = model.cluster_centers_
        inertia = float(model.inertia_)
    elif method == 'hierarchical':
        hierarchy = require('scipy.cluster.hierarchy', extra='geo')
        linkage = hierarchy.linkage(features, method='ward')
        labels = hierarchy.fcluster(linkage, t=k, criterion='maxclust') - 1
        centers = np.vstack([features[labels == c].mean(axis=0) for c in range(k)])
        inertia = float(((features - centers[labels]) ** 2).sum())
    else:
        raise ValueError("method 只接受 kmeans 或 hierarchical")

    return {
        'labels': np.asarray(labels, dtype=int),
        'centers': centers,
        'inertia': inertia,
        'k': k,
    }


def cluster_spatiotemporal(coords, doc_topic, eps=500.0, min_samples=5,
                           spatial_weight=1.0, topic_scale=1000.0,
                           method='dbscan', seed=42):
    """把坐标与主题向量放进同一空间做密度聚类。

    坐标换算成米后乘 spatial_weight，主题向量标准化到单位方差
    再乘 topic_scale，含义是一个主题标准差相当于 topic_scale 米。
    这样 eps 与 spatial_weight 都是米，调参时能直观换算，不会
    出现“eps 到底指什么”的问题。

    method='hdbscan' 走 sklearn 的 HDBSCAN，缺失时退回 DBSCAN，
    返回里的 method 字段会说明实际用了哪个。
    """
    arr = np.asarray(coords, dtype='float64')
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError('coords 需要 n 行 2 列')
    topics = np.asarray(doc_topic, dtype='float64')
    if topics.ndim != 2:
        raise ValueError('doc_topic 需要 n 行 k 列')
    if topics.shape[0] != arr.shape[0]:
        raise ValueError('坐标与主题分布行数不一致')

    lat0 = float(arr[:, 1].mean())
    lon0 = float(arr[:, 0].mean())
    cos_lat = max(np.cos(np.deg2rad(lat0)), 1e-6)
    x = (arr[:, 0] - lon0) * np.deg2rad(1.0) * EARTH_R * cos_lat
    y = (arr[:, 1] - lat0) * np.deg2rad(1.0) * EARTH_R

    # 主题列标准化，避免概率绝对值差异把距离压到某一维
    centered = topics - topics.mean(axis=0)
    scale = centered.std(axis=0)
    scale[scale == 0] = 1.0
    tz = centered / scale * topic_scale

    features = np.column_stack([x * spatial_weight, y * spatial_weight, tz])

    sklearn_cluster = require('sklearn.cluster', extra='geo')
    used = 'dbscan'
    if method == 'hdbscan' and hasattr(sklearn_cluster, 'HDBSCAN'):
        model = sklearn_cluster.HDBSCAN(
            min_cluster_size=max(int(min_samples), 2),
            cluster_selection_epsilon=float(eps),
            allow_single_cluster=True,
        )
        used = 'hdbscan'
    else:
        model = sklearn_cluster.DBSCAN(eps=float(eps), min_samples=int(min_samples))

    labels = model.fit_predict(features)
    n = labels.size
    n_noise = int((labels < 0).sum())
    n_clusters = int(len(set(labels[labels >= 0])))

    return {
        'labels': np.asarray(labels, dtype=int),
        'n_clusters': n_clusters,
        'noise_ratio': float(n_noise) / float(n) if n else 0.0,
        'method': used,
        'feature': features,
    }
