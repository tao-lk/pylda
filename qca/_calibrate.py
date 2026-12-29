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


def _half_replacement(avoid_half):
    """把避开0.5的写法收成一个替换值。None表示保持原行为。"""
    if avoid_half is None or avoid_half is False:
        return None
    if isinstance(avoid_half, str):
        text = avoid_half.strip().lower()
        if text in ('lower', 'low', 'below'):
            return 0.499
        if text in ('upper', 'high', 'above'):
            return 0.501
        try:
            avoid_half = float(text)
        except ValueError:
            raise ValueError("avoid_half 只接受 None、lower、upper 或0到1之间的数值，收到 %r"
                             % avoid_half)
    try:
        val = float(avoid_half)
    except (TypeError, ValueError):
        raise ValueError("avoid_half 只接受 None、lower、upper 或0到1之间的数值，收到 %r"
                         % (avoid_half,))
    if not np.isfinite(val) or val <= 0.0 or val >= 1.0:
        raise ValueError('avoid_half 数值必须在0到1之间，收到 %r' % (avoid_half,))
    if abs(val - 0.5) < 1e-12:
        raise ValueError('avoid_half 不能仍取0.5')
    return val


def calibrate(x, anchors=None, method='direct', avoid_half=None):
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
    avoid_half : None, str or float
        是否处理恰好等于0.5的隶属度。None保持原行为，lower把0.5替换为
        0.499，upper替换为0.501，也可给0到1之间的具体数值。只替换严格
        等于0.5的值，不改变其他案例。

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

    half_to = _half_replacement(avoid_half)
    if method == 'crisp':
        thr = 0.5 if anchors is None else float(anchors)
        out = (values >= thr).astype(float)
        result = pd.Series(out, index=index, name=name)
        result.attrs.update({'method': 'crisp', 'anchors': (thr,), 'scaled': False,
                             'avoid_half': half_to})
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
    if half_to is not None:
        out = np.where(np.isclose(out, 0.5, rtol=0.0, atol=1e-12), half_to, out)

    result = pd.Series(out, index=index, name=name)
    result.attrs.update({
        'method': 'direct',
        'anchors': (non, cross, full),
        'anchors_original': anchors_original,
        'scaled': scaled,
        'scale_range': (lo, hi) if scaled else (float(values.min()), float(values.max())),
        'avoid_half': half_to,
    })
    return result


def calibrate_frame(frame, anchors=None, method='direct', inplace=False, avoid_half=None):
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
        calibrated = calibrate(target[col], anchors=a, method=method, avoid_half=avoid_half)
        target[col] = calibrated.to_numpy()
        used[col] = calibrated.attrs.get('anchors')

    target.attrs['calibration'] = used
    target.attrs['method'] = method
    target.attrs['avoid_half'] = _half_replacement(avoid_half)
    return target


def calibrate_coded(raw, book, avoid_half=None):
    """按codebook里逐变量登记的锚点校准原始编码矩阵。

    原始矩阵应当来自 to_raw_matrix。缺失值不会被填补，校准后仍为NaN，
    进入truthtable前必须显式处理。缺锚点直接报错，不用样本分位顶替。

    有界量表按codebook的理论量程归一，不按样本最小最大值归一。否则
    0到2的有序量表若样本只观察到1和2，锚点1会被样本缩放成0，交叉点
    含义整体错位。计数变量量程无上界，用锚点与观察极值的并集作临时
    量程，报告里保留原始锚点与缩放后锚点。
    """
    from ._codebook import _coerce_codebook, var_range

    book = _coerce_codebook(book)
    if not isinstance(raw, pd.DataFrame):
        raise TypeError('raw 需要案例乘变量的 DataFrame，收到 %r' % type(raw).__name__)
    var_ids = book['var_id'].tolist()
    missing_cols = [v for v in var_ids if v not in raw.columns]
    if missing_cols:
        raise ValueError('原始矩阵缺变量列：%s' % '、'.join(missing_cols))
    anchors = book.attrs.get('anchors') or {}
    no_anchor = [v for v in var_ids if anchors.get(v) is None]
    if no_anchor:
        raise ValueError('以下变量没有校准锚点，先在 codebook 里补 anchors：%s'
                         % '、'.join(no_anchor))

    out = pd.DataFrame(index=raw.index, columns=var_ids, dtype=float)
    used = {}
    scaled_used = {}
    for _, r in book.iterrows():
        vid = r['var_id']
        vals = raw[vid].astype(float)
        nonnull = vals.dropna()
        if not np.isfinite(nonnull.to_numpy()).all() or (nonnull % 1 != 0).any():
            raise ValueError('%s 的原始编码必须是有限整数' % vid)
        a = tuple(float(x) for x in anchors[vid])
        lo, hi = var_range(book, vid)
        if (nonnull < lo).any() or (hi is not None and (nonnull > hi).any()):
            raise ValueError('%s 的原始编码越界，允许范围 %d 到 %s'
                             % (vid, lo, '不限' if hi is None else hi))
        if hi is not None:
            span = float(hi - lo)
            if span <= 0:
                raise ValueError('%s 的理论量程无效' % vid)
            sv = (vals - lo) / span
            sa = tuple((x - lo) / span for x in a)
        else:
            finite = vals.dropna()
            vmin = float(finite.min()) if len(finite) else a[0]
            vmax = float(finite.max()) if len(finite) else a[2]
            base = min(vmin, a[0])
            top = max(vmax, a[2])
            span = top - base if top > base else 1.0
            sv = (vals - base) / span
            sa = tuple((x - base) / span for x in a)
        calibrated = calibrate(sv, anchors=sa, avoid_half=avoid_half)
        out[vid] = calibrated.to_numpy()
        used[vid] = a
        scaled_used[vid] = sa

    out.attrs['calibration'] = used
    out.attrs['calibration_scaled'] = scaled_used
    out.attrs['method'] = 'direct'
    out.attrs['avoid_half'] = _half_replacement(avoid_half)
    out.attrs['schema_hash'] = book.attrs.get('schema_hash')
    out.attrs['condition_ids'] = list(book.attrs.get('condition_ids', []))
    out.attrs['outcome'] = book.attrs.get('outcome')
    out.attrs['missing'] = int(raw[var_ids].isna().sum().sum())
    return out
