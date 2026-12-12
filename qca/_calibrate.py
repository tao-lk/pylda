# -*- coding: utf-8 -*-
"""模糊集校准。

直接校准按 Ragin 2008 的三锚点法：先把原始值换算到对数几率
尺度，再以交叉点为 0.5，分段线性接到完全隶属的 1 与完全不
隶属的 0。分段线性而非 S 形，与 R 语言 QCA 包 calibrate 的
默认行为一致，便于逐值对照。

原始值不在 0 到 1 之间时先做 min-max 缩放。这一步会改变
锚点的含义，所以结果对象上记录 scaled 标记，调用方据此判断
是否与本项目其他表的量纲一致。
"""

import warnings

import numpy as np
import pandas as pd

# logit 在 0 与 1 处发散，截断到开区间内侧。1e-6 对应 logit 约正负 13.8，
# 足够容纳 0.001 级别的差异，又不会让极端值吞掉整个上段斜率。
_EPS = 1e-6


def _logit(values):
    v = np.clip(np.asarray(values, dtype=float), _EPS, 1.0 - _EPS)
    return np.log(v / (1.0 - v))


def calibrate(x, anchors=None, method='direct'):
    """把原始值校准成 0 到 1 的模糊集隶属度。

    Parameters
    ----------
    x : array_like or pandas.Series
        原始值。direct 方法下允许任意量纲，越界时自动 min-max。
    anchors : tuple or float, optional
        direct 方法给三元组，顺序是 完全不隶属、交叉点、完全隶属，
        对应 Ragin 的 full non-membership、crossover、full membership。
        缺省取样本的 5、50、95 分位数。crisp 方法给一个阈值标量，
        缺省 0.5。
    method : {'direct', 'crisp'}
        direct 是模糊集三锚点校准，crisp 是二分阈值。

    Returns
    -------
    pandas.Series
        隶属度，索引与输入一致。``attrs`` 里记录 anchors、scaled 与 method。
    """
    if method not in ('direct', 'crisp'):
        raise ValueError("method 只接受 'direct' 或 'crisp'，收到 %r" % (method,))

    if isinstance(x, pd.Series):
        values = x.to_numpy(dtype=float)
        index = x.index
        name = x.name
    else:
        values = np.asarray(x, dtype=float).ravel()
        index = None
        name = None

    if values.size == 0:
        raise ValueError('输入为空')

    if method == 'crisp':
        thr = 0.5 if anchors is None else float(anchors)
        out = (values >= thr).astype(float)
        result = pd.Series(out, index=index, name=name)
        result.attrs.update({'method': 'crisp', 'anchors': (thr,), 'scaled': False})
        return result

    scaled = False
    lo = hi = None
    if values.min() < 0.0 or values.max() > 1.0:
        lo, hi = float(values.min()), float(values.max())
        if hi > lo:
            values = (values - lo) / (hi - lo)
        else:
            values = np.full_like(values, 0.5)
        scaled = True
        if anchors is None:
            warnings.warn('原始值越出 0 到 1，已先做 min-max 缩放，锚点改为在缩放后的尺度上取分位数',
                          RuntimeWarning, stacklevel=2)

    anchors_original = None
    if anchors is not None:
        anchors_original = tuple(float(a) for a in anchors)
        # 原始值和锚点同尺度时，锚点必须跟着一起缩放。只缩放数值而不动锚点，
        # 会让 logit 截断到同一点，上段与下段的斜率分母同时为零。
        if scaled and (max(anchors_original) > 1.0 or min(anchors_original) < 0.0):
            if hi > lo:
                anchors = tuple((a - lo) / (hi - lo) for a in anchors_original)
            else:
                anchors = (0.5, 0.5, 0.5)

    if anchors is None:
        non, cross, full = np.percentile(values, [5, 50, 95])
    else:
        if len(anchors) != 3:
            raise ValueError('direct 校准需要三个锚点，收到 %d 个' % len(anchors))
        non, cross, full = [float(a) for a in anchors]
    non, cross, full = float(non), float(cross), float(full)

    if not (non < cross < full):
        raise ValueError('锚点必须严格递增：完全不隶属 %.6f、交叉点 %.6f、完全隶属 %.6f'
                         % (non, cross, full))

    lv = _logit(values)
    ln, lc, lm = _logit([non, cross, full])

    upper = 0.5 + 0.5 * (lv - lc) / (lm - lc)
    lower = 0.5 - 0.5 * (lc - lv) / (lc - ln)
    out = np.where(lv >= lc, upper, lower)
    out = np.clip(out, 0.0, 1.0)

    result = pd.Series(out, index=index, name=name)
    result.attrs.update({
        'method': 'direct',
        'anchors': (non, cross, full),
        'anchors_original': anchors_original,
        'scaled': scaled,
        'scale_range': (lo, hi) if scaled else (float(values.min()), float(values.max())),
    })
    return result


def calibrate_frame(frame, anchors=None, method='direct', inplace=False):
    """逐列校准一张条件表。

    ``anchors`` 可以是一个三元组，所有列共用；也可以是 ``{列名: 三元组}``，
    逐列指定。缺省的列走各自的 5、50、95 分位数。结果表在 ``attrs`` 里
    按列记下实际锚点，报告里要连同锚点一起写，否则校准不可复现。
    """
    if not isinstance(frame, pd.DataFrame):
        raise TypeError('需要 pandas.DataFrame，收到 %r' % type(frame).__name__)
    if frame.shape[1] == 0:
        raise ValueError('条件表没有列')

    target = frame if inplace else frame.copy()
    used = {}
    for col in target.columns:
        if isinstance(anchors, dict):
            a = anchors.get(col)
        elif anchors is not None and np.ndim(anchors) == 2:
            a = anchors[list(target.columns).index(col)]
        else:
            a = anchors
        calibrated = calibrate(target[col], anchors=a, method=method)
        target[col] = calibrated.to_numpy()
        used[col] = calibrated.attrs.get('anchors')

    target.attrs['calibration'] = used
    target.attrs['method'] = method
    return target
