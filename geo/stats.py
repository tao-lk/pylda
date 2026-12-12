# -*- coding: utf-8 -*-
"""空间权重、空间自相关、局部热点与核密度。

权重统一用 scipy 的稀疏矩阵，Moran 与 Gi 只做矩阵乘法，几万个
点也不至于卡住。统计量按 Ord 与 Getis 的经典式实现，权重是否
行标准化由截距项与调用方决定，函数本身不改输入。
"""

import numpy as np

from ._deps import require

EARTH_R = 6371008.8


def _as_coords(coords):
    arr = np.asarray(coords, dtype='float64')
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError('coords 需要 n 行 2 列')
    return arr[:, :2]


def _haversine_radians(arr):
    """sklearn 的 haversine 要求纬度在前、经纬度用弧度。"""
    lat = np.deg2rad(arr[:, 1])
    lon = np.deg2rad(arr[:, 0])
    return np.column_stack([lat, lon])


def weights_knn(coords, k=6, include_self=False, metric='haversine'):
    """k 近邻权重，返回 0/1 稀疏矩阵。

    经纬度默认按 haversine 算距离，行内是每个点最近的 k 个邻居。
    include_self=False 时把自身排除，Moran 用这种；Gi* 需要自权重
    时打开 include_self 或由调用方补对角线。

    k 取到接近样本量时，几乎每个点的邻居都覆盖全体，局部统计量
    会退化成全局平均，热点也就失去意义；经验上 k 不超过 n 的
    十分之一。
    """
    sparse = require('scipy.sparse', extra='geo')
    neighbors = require('sklearn.neighbors', extra='geo')

    arr = _as_coords(coords)
    n = arr.shape[0]
    if n < 2:
        raise ValueError('至少需要 2 个点')
    k = int(k)
    if k <= 0:
        raise ValueError('k 必须为正')
    k = min(k, n - 1 if not include_self else n)

    if metric == 'haversine':
        fit = _haversine_radians(arr)
        tree = neighbors.BallTree(fit, metric='haversine')
    else:
        tree = neighbors.BallTree(arr, metric='euclidean')

    query_k = k + 1 if not include_self else k
    _, idx = tree.query(fit if metric == 'haversine' else arr, k=query_k)

    rows = np.repeat(np.arange(n), query_k)
    cols = idx.reshape(-1)
    data = np.ones_like(cols, dtype='float64')
    mat = sparse.coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()
    if not include_self:
        mat.setdiag(0)
        mat.eliminate_zeros()
    return mat


def weights_radius(coords, radius_m, metric='haversine', include_self=False):
    """距离阈值权重，半径内的点记为邻居。

    经纬度按米给半径，内部换算成弧度；投影坐标直接按同单位给。
    """
    sparse = require('scipy.sparse', extra='geo')
    neighbors = require('sklearn.neighbors', extra='geo')

    arr = _as_coords(coords)
    n = arr.shape[0]
    if radius_m <= 0:
        raise ValueError('radius_m 必须为正')

    if metric == 'haversine':
        fit = _haversine_radians(arr)
        radius = radius_m / EARTH_R
        tree = neighbors.BallTree(fit, metric='haversine')
    else:
        fit = arr
        radius = radius_m
        tree = neighbors.BallTree(fit, metric='euclidean')

    pairs = tree.query_radius(fit, r=radius)
    rows = []
    cols = []
    for i, js in enumerate(pairs):
        for j in js:
            if not include_self and i == j:
                continue
            rows.append(i)
            cols.append(int(j))

    data = np.ones(len(rows), dtype='float64')
    return sparse.coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()


def row_standardize(weights):
    """按行和归一，空行保持全零，避免除零把矩阵变成 NaN。"""
    mat = weights.tocsr().astype('float64')
    sums = np.asarray(mat.sum(axis=1)).ravel()
    scale = np.zeros_like(sums)
    nonzero = sums != 0
    scale[nonzero] = 1.0 / sums[nonzero]
    return mat.multiply(scale[:, None]).tocsr()


def morans_i(values, weights, permutations=0, seed=42):
    """全局 Moran's I，含期望值、解析方差与可选置换 p 值。

    置换检验把观测值整体打乱，保留空间结构，适合小样本或分布
    明显非正态时用；permutations=0 时只给解析 z 分数。
    """
    from scipy import stats as sps

    x = np.asarray(values, dtype='float64').ravel()
    if np.isnan(x).any():
        raise ValueError('values 含空值，请先剔除或插补')
    n = x.size
    if n < 3:
        raise ValueError('至少需要 3 个单元')

    w = weights.tocsr().astype('float64')
    s0 = float(w.sum())
    if s0 == 0:
        raise ValueError('权重矩阵为空')

    z = x - x.mean()
    denom = float(z @ z)
    if denom == 0:
        raise ValueError('values 全等，无法计算空间自相关')

    num = float(z @ (w @ z))
    moran = n / s0 * num / denom
    expected = -1.0 / (n - 1)

    wt = w.T.tocsr()
    s1 = 0.5 * float((w + wt).multiply(w + wt).sum())
    row = np.asarray(w.sum(axis=1)).ravel()
    col = np.asarray(w.sum(axis=0)).ravel()
    s2 = float(((row + col) ** 2).sum())
    var = (n * n * s1 - n * s2 + 3 * s0 * s0) / ((n * n - 1) * s0 * s0) - expected ** 2
    var = max(var, 0.0)
    z_score = (moran - expected) / np.sqrt(var) if var > 0 else 0.0
    p_norm = float(2.0 * sps.norm.sf(abs(z_score)))

    out = {
        'I': float(moran),
        'EI': float(expected),
        'z': float(z_score),
        'p_norm': p_norm,
        'variance': float(var),
        'n': int(n),
    }

    if permutations and permutations > 0:
        rng = np.random.default_rng(seed)
        sims = np.empty(int(permutations), dtype='float64')
        for i in range(int(permutations)):
            zp = rng.permutation(z)
            sims[i] = n / s0 * float(zp @ (w @ zp)) / denom
        # 双尾，加一避免 p 为 0
        hits = int((np.abs(sims) >= abs(moran)).sum())
        out['p_sim'] = (hits + 1.0) / (int(permutations) + 1.0)
        out['permutations'] = int(permutations)
    return out


def getis_ord_gi(values, weights, permutations=0, seed=42):
    """Getis-Ord Gi*，返回局部统计量、z 分数与双尾 p 值。

    Gi* 含自身，权重对角线应置 1；调用方传进来的对角是 0 时这里
    补上，否则热点会被自身规模拉低。解析方差用 Ord 与 Getis 的
    形式，置换检验只在需要经验 p 值时打开。
    """
    from scipy import stats as sps

    x = np.asarray(values, dtype='float64').ravel()
    if np.isnan(x).any():
        raise ValueError('values 含空值，请先剔除或插补')
    if (x < 0).any():
        raise ValueError('Gi* 要求非负取值')
    n = x.size
    if n < 3:
        raise ValueError('至少需要 3 个单元')
    if x.sum() <= 0:
        raise ValueError('values 总和为 0')

    sparse = require('scipy.sparse', extra='geo')
    w = weights.tocsr().astype('float64').copy()
    diag = w.diagonal()
    if not np.allclose(diag, 1.0):
        # 只把不足 1 的对角补到 1，已是 1 的不能重复加
        w = (w + sparse.diags(1.0 - diag)).tocsr()

    wx = np.asarray(w @ x).ravel()
    gi = wx / x.sum()

    wi = np.asarray(w.sum(axis=1)).ravel()
    wi2 = np.asarray(w.multiply(w).sum(axis=1)).ravel()
    xsum = float(x.sum())
    xsq = float((x ** 2).sum())

    # 期望取 W_i / n。分母若写成 n-1，等于假设份额在 n-1 个单元上
    # 平分，含自身的 Gi* 会整体偏负，热点永远出不来。
    expected = wi / float(n)
    # 解析方差的第二因子必须是 n 倍平方和比减一。用 n-1 倍会得到
    # 负值，被截断后 z 全为零，热点判定整个失效。
    base = n * xsq / (xsum ** 2) - 1.0
    # 第一因子是 Ord 与 Getis 1995 的 W_i(n - W_i) / (n^2 (n - 1))，
    # 二值权重下 n W_i - W_i^2 即 n wi2 - wi^2。分母写成 (n-1)(n-2)
    # 会把方差放大 n^2/(n-2) 倍，十二区县时接近十五倍，标准差偏大近四倍，
    # z 全被压到临界值以内，热点图整片不显著。
    var = (n * wi2 - wi ** 2) / (float(n) ** 2 * (n - 1)) * base
    var = np.maximum(var, 0.0)
    with np.errstate(divide='ignore', invalid='ignore'):
        z = np.where(var > 0, (gi - expected) / np.sqrt(var), 0.0)

    out = {
        'gi': gi,
        'z': z,
        'p': 2.0 * sps.norm.sf(np.abs(z)),
        'expected': expected,
        'n': int(n),
    }

    if permutations and permutations > 0:
        rng = np.random.default_rng(seed)
        sims = np.empty((int(permutations), n), dtype='float64')
        for i in range(int(permutations)):
            xp = rng.permutation(x)
            sims[i] = np.asarray(w @ xp).ravel() / xp.sum()
        # 经验双尾：比观测更极端的比例
        obs = gi
        larger = (sims >= obs).sum(axis=0)
        smaller = (sims <= obs).sum(axis=0)
        p_sim = 2.0 * np.minimum(larger, smaller) / int(permutations)
        out['p_sim'] = np.clip(p_sim, 0.0, 1.0)
        out['permutations'] = int(permutations)
    return out


def kde_grid(coords, cell_size, bandwidth_m, values=None, padding=3.0):
    """经纬度点位核密度，返回米制网格与密度值。

    先以中心纬度做局部等距投影，再用二维直方图计数、高斯平滑。
    平滑标准差取带宽与格距之比，是常见近似，带宽远大于格距时
    结果稳定。cell_size 与输入坐标同单位，经纬度就是度，内部按
    111320 米每度换算；返回的 density 单位为点每平方公里。
    """
    ndimage = require('scipy.ndimage', extra='geo')

    arr = _as_coords(coords)
    n = arr.shape[0]
    if n == 0:
        raise ValueError('没有点位')
    if cell_size <= 0 or bandwidth_m <= 0:
        raise ValueError('cell_size 与 bandwidth_m 必须为正')

    weights = np.ones(n, dtype='float64') if values is None else np.asarray(values, dtype='float64')
    if weights.size != n:
        raise ValueError('values 长度与点位不一致')

    lat0 = float(arr[:, 1].mean())
    lon0 = float(arr[:, 0].mean())
    cos_lat = max(np.cos(np.deg2rad(lat0)), 1e-6)
    x = (arr[:, 0] - lon0) * np.deg2rad(1.0) * EARTH_R * cos_lat
    y = (arr[:, 1] - lat0) * np.deg2rad(1.0) * EARTH_R

    # cell_size 与输入坐标同单位：经纬度按度，投影坐标按米。
    # 内部网格一律用米，否则格距与以米计的带宽对不上，sigma 会失控。
    geographic = np.abs(arr[:, 0]).max() <= 180.0 and np.abs(arr[:, 1]).max() <= 90.0
    cell_m = cell_size * 111320.0 if geographic else float(cell_size)
    if cell_m <= 0:
        raise ValueError('cell_size 换算后不为正')

    pad = padding * bandwidth_m
    xmin, xmax = x.min() - pad, x.max() + pad
    ymin, ymax = y.min() - pad, y.max() + pad
    nx = max(int(np.ceil((xmax - xmin) / cell_m)), 1)
    ny = max(int(np.ceil((ymax - ymin) / cell_m)), 1)

    hist, xedges, yedges = np.histogram2d(x, y, bins=[nx, ny],
                                          range=[[xmin, xmax], [ymin, ymax]],
                                          weights=weights)
    sigma = bandwidth_m / cell_m
    smooth = ndimage.gaussian_filter(hist, sigma=sigma, mode='constant')
    # 直方图按每格计数，除以格面积换成密度，再换到平方公里
    density = smooth / (cell_m ** 2) * 1e6

    xc = (xedges[:-1] + xedges[1:]) / 2.0
    yc = (yedges[:-1] + yedges[1:]) / 2.0

    lon_axis = lon0 + np.rad2deg(xc / (EARTH_R * cos_lat))
    lat_axis = lat0 + np.rad2deg(yc / EARTH_R)

    return {
        'x': xc,
        'y': yc,
        'lon': lon_axis,
        'lat': lat_axis,
        'density': density,
        'cell_size': float(cell_size),
        'cell_size_m': float(cell_m),
        'bandwidth_m': float(bandwidth_m),
        'origin': (lon0, lat0),
    }
