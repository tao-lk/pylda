# -*- coding: utf-8 -*-
"""绘图共用的小工具，供 geo、assess、construct、qca 四处调用。

只有一件正经事：热力图的格子里要写数字时，字色必须跟着底色走。
深底白字、浅底黑字不是审美偏好，格子里放固定灰字在深色块上几乎
看不见，这是矩阵注释最常见的可读性问题。

matplotlib 全部延迟导入，包导入时不加载绘图栈。
"""


def _colors():
    from matplotlib import colors

    return colors


def luminance(color):
    """相对亮度，0 是黑，1 是白。取不到颜色时按白底处理。"""
    try:
        r, g, b = _colors().to_rgb(color)[:3]
    except (ValueError, TypeError):
        return 1.0
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def text_ink(face, light='#ffffff', dark='#1a1a1a', cut=0.55):
    """给定底色返回可读的字色，深底给白字，浅底给黑字。"""
    return dark if luminance(face) > cut else light


def norm_of(cmap, vmin, vmax):
    """按值域造一个归一化器，与 imshow 的映射保持一致。"""
    colors = _colors()
    if vmax <= vmin:
        vmax = vmin + 1.0
    return colors.Normalize(vmin=float(vmin), vmax=float(vmax))


def matrix_text_color(cmap, value, vmin, vmax, light='#ffffff', dark='#1a1a1a',
                      cut=0.55):
    """矩阵格子里该用什么字色。

    与 luminance(text_ink) 的区别在于这里先按 colormap 把数值换算成
    真实底色，再判亮度。直接用数值大小当亮度只对灰度色阶成立，换成
    RdBu_r 这类双色阶就会在中间调上判错。
    """
    color = cmap(norm_of(cmap, vmin, vmax)(float(value)))
    return text_ink(color, light=light, dark=dark, cut=cut)


def annotate_cells(ax, values, cmap, vmin, vmax, fmt='{:.2f}', fontsize=7,
                   offset=(0, 0), skip=None, light='#ffffff', dark='#1a1a1a'):
    """把数值逐格写到矩阵上，字色按格子底色自动选。

    调用前 ax 必须已经画好 imshow 或 pcolormesh，否则位置对不上。
    skip 接受一个函数，返回 True 的格子不写字，用来跳过零值与空值。
    """
    import numpy as np

    arr = np.asarray(values, dtype=float)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            v = arr[i, j]
            if not np.isfinite(v):
                continue
            if skip is not None and skip(v):
                continue
            ax.text(j + offset[0], i + offset[1], fmt.format(v),
                    ha='center', va='center', fontsize=fontsize,
                    color=matrix_text_color(cmap, v, vmin, vmax,
                                            light=light, dark=dark))
