# -*- coding: utf-8 -*-
"""趋势检验与热点演化分类。

Mann-Kendall 用秩统计量，不假设分布，适合逐年主题占比或情感
均值这类短序列。热点演化只做首末对比，因为时间切片通常只有
三到五期，逐期判定反而噪声更大。
"""

import numpy as np

from ._deps import require


def mann_kendall(series, alpha=0.05):
    """Mann-Kendall 趋势检验，返回 S、tau、z 与双尾 p。

    结值按标准公式修正方差；空值先剔除，剔除数量记在返回里。
    趋势判定只看显著性，方向由 z 的符号给出。
    """
    from scipy import stats as sps

    raw = np.asarray(series, dtype='float64').ravel()
    n_dropped = int(np.isnan(raw).sum())
    x = raw[~np.isnan(raw)]
    n = x.size
    if n < 4:
        raise ValueError('至少需要 4 个有效点')

    s = 0
    for i in range(n - 1):
        s += int(np.sign(x[i + 1:] - x[i]).sum())

    var = n * (n - 1) * (2 * n + 5) / 18.0
    _, counts = np.unique(x, return_counts=True)
    tied = counts[counts > 1]
    if tied.size:
        var -= float((tied * (tied - 1) * (2 * tied + 5)).sum()) / 18.0

    if var <= 0:
        z = 0.0
    elif s > 0:
        z = (s - 1) / np.sqrt(var)
    elif s < 0:
        z = (s + 1) / np.sqrt(var)
    else:
        z = 0.0

    p = float(2.0 * sps.norm.sf(abs(z)))
    tau = s / (0.5 * n * (n - 1))

    if p < alpha and z > 0:
        trend = 'increasing'
    elif p < alpha and z < 0:
        trend = 'decreasing'
    else:
        trend = 'no trend'

    return {
        'S': int(s),
        'tau': float(tau),
        'z': float(z),
        'p': p,
        'trend': trend,
        'n': int(n),
        'dropped': n_dropped,
    }


def emerging_hotspot(z_by_time, alpha=0.05, mode='first_last'):
    """按首末两期的 Gi* 显著性给单元分类。

    输入是 T 行 n 列的 z 分数矩阵，每行一个时间切片。显著热点
    指 z 大于临界值，冷点指小于负临界值。输出类别码与标签，
    0 为不显著，1 到 3 是热点，4 到 6 是冷点，顺序对应持续、
    新增、衰减。

    mode='all' 时要求所有时段都显著才算持续，中途转出不显著即
    判为衰减，比首末对比更严格。
    """
    from scipy import stats as sps

    z = np.asarray(z_by_time, dtype='float64')
    if z.ndim == 1:
        z = z.reshape(1, -1)
    if z.ndim != 2:
        raise ValueError('z_by_time 需要 T 行 n 列')
    if z.shape[0] < 2:
        raise ValueError('至少需要两个时间切片')

    crit = float(sps.norm.ppf(1.0 - alpha / 2.0))
    hot = z > crit
    cold = z < -crit

    if mode == 'all':
        first_hot = hot[0]
        last_hot = hot[-1]
        first_cold = cold[0]
        last_cold = cold[-1]
        sustained_hot = hot.all(axis=0)
        sustained_cold = cold.all(axis=0)
    else:
        first_hot = hot[0]
        last_hot = hot[-1]
        first_cold = cold[0]
        last_cold = cold[-1]
        sustained_hot = first_hot & last_hot
        sustained_cold = first_cold & last_cold

    codes = np.zeros(z.shape[1], dtype=int)
    codes[sustained_hot] = 1
    codes[~first_hot & last_hot] = 2
    codes[first_hot & ~last_hot] = 3
    codes[sustained_cold] = 4
    codes[~first_cold & last_cold] = 5
    codes[first_cold & ~last_cold] = 6

    categories = {
        0: '不显著',
        1: '持续热点',
        2: '新增热点',
        3: '衰减热点',
        4: '持续冷点',
        5: '新增冷点',
        6: '衰减冷点',
    }
    labels = np.array([categories[int(c)] for c in codes], dtype=object)
    return {
        'codes': codes,
        'labels': labels,
        'categories': categories,
        'z_crit': crit,
    }
