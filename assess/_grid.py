# -*- coding: utf-8 -*-
"""重要性绩效象限。

传统的 IPA 用问卷给重要性与绩效打分，这里用 UGC 代理：重要性取主题
被提及的文档占比，绩效取正面率或满意度均值。象限分割点是样本均值或
中位数，不是外部标准，报告里必须连同分割点一起写。
"""

import numpy as np
import pandas as pd

_DEFAULT_NAMES = ('继续保持', '急需改进', '低优先', '过度供给')


def quadrant(x, y, labels=None, x_name='重要性', y_name='绩效', split='mean',
             names=None, higher_y_is_better=True):
    """按双轴分割把对象分到四个象限。

    Parameters
    ----------
    x, y : array_like
        两个轴的取值，长度一致。
    labels : list of str, optional
        对象名，缺省用序号。
    split : {'mean', 'median'} or tuple
        分割点。给二元组时直接作为 x 与 y 的切分位置。
    names : tuple of str, optional
        四象限名，顺序为 高x高y、高x低y、低x低y、低x高y。
    higher_y_is_better : bool, default True
        为 False 时 y 轴方向翻转，例如 y 是负面率时用。

    Returns
    -------
    pandas.DataFrame
        列含 label、x、y、quadrant。attrs 记录分割点与轴名。
    """
    xv = np.asarray(x, dtype=float).ravel()
    yv = np.asarray(y, dtype=float).ravel()
    if len(xv) != len(yv):
        raise ValueError('两轴长度不一致：%d 与 %d' % (len(xv), len(yv)))
    if len(xv) == 0:
        raise ValueError('输入为空')

    if isinstance(split, (tuple, list)):
        if len(split) != 2:
            raise ValueError('split 二元组需要两个分割点')
        x_cut, y_cut = float(split[0]), float(split[1])
    elif split == 'mean':
        x_cut, y_cut = float(np.mean(xv)), float(np.mean(yv))
    elif split == 'median':
        x_cut, y_cut = float(np.median(xv)), float(np.median(yv))
    else:
        raise ValueError("split 只接受 'mean'、'median' 或二元组，收到 %r" % (split,))

    names = names or _DEFAULT_NAMES
    if len(names) != 4:
        raise ValueError('象限名需要四个')

    rows = []
    for i in range(len(xv)):
        high_x = xv[i] >= x_cut
        high_y = yv[i] >= y_cut if higher_y_is_better else yv[i] < y_cut
        if high_x and high_y:
            q = names[0]
        elif high_x and not high_y:
            q = names[1]
        elif not high_x and not high_y:
            q = names[2]
        else:
            q = names[3]
        rows.append({
            'label': labels[i] if labels is not None else i,
            'x': float(xv[i]),
            'y': float(yv[i]),
            'quadrant': q,
        })

    table = pd.DataFrame(rows)
    table.attrs.update({'x_cut': x_cut, 'y_cut': y_cut, 'x_name': x_name,
                        'y_name': y_name, 'split': split})
    return table


def ipa(importance, performance, labels=None, split='mean', names=None):
    """重要性绩效分析，固定轴名与象限语义。"""
    return quadrant(importance, performance, labels=labels, x_name='重要性',
                    y_name='绩效', split=split, names=names,
                    higher_y_is_better=True)
