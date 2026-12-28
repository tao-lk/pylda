# -*- coding: utf-8 -*-
"""情感结构、差异与演化的六张图。

配色走主题层：正面取分类首色，负面取第四个分类色，中性取辅助灰，
    paper 档自动落成灰阶，不靠红绿一对颜色作为唯一区分线索。词云依赖
    wordcloud，其余只依赖 matplotlib。所有函数都接受现成的 ax，方便
    拼版；不给 ax 时各自建画布并返回坐标轴，词云与差异图返回的是多轴
    数组，调用方按返回值决定后续操作。
"""

import os

import numpy as np

from .. import _style
from .._draw import matrix_text_color

# 默认极性色沿用色觉友好组合；具体出图时仍按当前 style 取，
# 让 paper 档能落回灰阶，不让红绿成为唯一区分线索
POS = '#0072B2'
NEG = '#D55E00'
NEU = '#8A8A8A'


def _plt():
    from ._plot import _plt as base

    return base()


def _size(fontsize=None):
    base = 9.0 if fontsize is None else float(fontsize)
    return {'base': base, 'axis': base, 'tick': base * 0.9,
            'annot': base * 0.9, 'legend': base * 0.9,
            'title': base * 1.2, 'value': base * 1.15}


def _palette(style=None):
    """正面、中性、负面三色随主题走。"""
    conf = _style.colors(style)
    return conf['categorical'][0], conf['muted'], conf['categorical'][3]


def _cjk_font_path():
    """给词云找一个能显示中文的字体文件，找不到就返回 None 交给默认字体。"""
    candidates = [
        r'C:\Windows\Fonts\simhei.ttf',
        r'C:\Windows\Fonts\msyh.ttc',
        r'C:\Windows\Fonts\msyhbd.ttc',
        r'C:\Windows\Fonts\simsun.ttc',
        '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
        '/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def _word_freq(token_lists, topn=None):
    freq = {}
    for tokens in token_lists:
        for w in tokens:
            w = str(w).strip()
            if len(w) < 2:
                continue
            freq[w] = freq.get(w, 0) + 1
    if topn:
        freq = dict(sorted(freq.items(), key=lambda kv: kv[1], reverse=True)[:topn])
    return freq


def _cloud_cmap(hex_color, pale=0.45):
    """由单色生成同色系的深浅色阶。

    直接给 colormap 名时浅端接近白色，落在白底上等于消失，所以把浅端
    与白色混合的比例压到 pale，保证最小号词也看得清。
    """
    from matplotlib.colors import LinearSegmentedColormap, to_rgb

    base = np.array(to_rgb(hex_color))
    light = 1.0 - (1.0 - base) * pale
    return LinearSegmentedColormap.from_list('pylda_shade', [base, light])


def _cloud_panel(ax, freq, title, color, font_path, max_words, seed,
                 lang=None, fontsize=None):
    # 词云是可选依赖，缺库时只说模块名，用户不知道该装哪一档
    try:
        from wordcloud import WordCloud
    except ImportError as exc:
        raise ImportError(
            '词云图需要 wordcloud，装不上时改用 plot_sentiment_diff 或 '
            'plot_topic_pie 也能看正负构成，需要词云则 pip install '
            'pylda-topic[sentiment]'
        ) from exc

    sz = _size(fontsize)
    ax.set_title(title, fontproperties=_style.font(sz['title'], 'bold'), pad=8)
    ax.axis('off')
    if not freq:
        ax.text(0.5, 0.5, _style.t('sent.no_sample', lang), ha='center', va='center',
                transform=ax.transAxes, color=_style.colors()['muted'],
                fontsize=sz['title'], fontproperties=_style.font(sz['title']))
        return

    # 画布 1100x740，字号上限收到 84，布局四周留白，避免长词贴边被裁
    wc = WordCloud(width=1100, height=740, background_color='white',
                   font_path=font_path, max_words=max_words,
                   max_font_size=84, min_font_size=9, margin=14,
                   prefer_horizontal=1.0, random_state=seed,
                   relative_scaling=0.22, colormap=_cloud_cmap(color))
    wc.generate_from_frequencies(freq)
    arr = wc.to_array()
    ax.imshow(arr, interpolation='bilinear', aspect='auto')
    # 四周各留 28 像素白边，词云本身不会把词放到画布外，但贴边时会被裁得难看
    ax.set_xlim(-28, arr.shape[1] + 28)
    ax.set_ylim(arr.shape[0] + 28, -28)


def plot_sentiment_cloud(tokenized, labels, positive=1, negative=-1, neutral=0,
                         panels=('neg', 'pos'), max_words=80, font_path=None,
                         figsize=None, seed=42, lang=None, style=None,
                         fontsize=None, dpi=None):
    """正负样本的高频词对照词云。

    Parameters
    ----------
    tokenized : list of list of str
        与标签等长的分词结果，每个元素是一篇文档的词列表。
    labels : array_like
        情感极性标签。中性面板只有标签里真实存在中性样本时才出图，
        二分类标签不需要把中性套话混进两侧。
    neutral : int
        中性标签取值。
    panels : tuple
        要画的面板，取值为 'pos'、'neg'、'neu' 的任意组合。
    max_words : int, default 80
        每面板最大词数，取高频前若干。
    font_path : str, optional
        中文字体路径，缺省自动探测系统字体。

    Returns
    -------
    numpy.ndarray
        一维坐标轴数组。
    """
    plt = _plt()
    lab = np.asarray(labels).ravel()
    if len(tokenized) != len(lab):
        raise ValueError('分词结果 %d 与标签 %d 长度不一致' % (len(tokenized), len(lab)))
    if not panels:
        raise ValueError('panels 不能为空')

    font_path = font_path or _style.get_theme().get('font_path') or _cjk_font_path()
    mask_map = {'pos': lab == positive, 'neg': lab == negative, 'neu': lab == neutral}
    title_map = {'pos': _style.t('sent.cloud.pos', lang),
                 'neg': _style.t('sent.cloud.neg', lang),
                 'neu': _style.t('sent.cloud.neu', lang)}
    pos_c, neu_c, neg_c = _palette(style)
    color_map = {'pos': pos_c, 'neg': neg_c, 'neu': neu_c}

    n = len(panels)
    if figsize is None:
        figsize = (5.6 * n, 3.9)
    fig, axes = plt.subplots(1, n, figsize=figsize)
    if dpi:
        fig.set_dpi(dpi)
    axes = np.atleast_1d(axes)

    for ax, key in zip(axes, panels):
        if key not in mask_map:
            raise ValueError("panels 只接受 'pos'、'neg'、'neu'，收到 %r" % (key,))
        mask = mask_map[key]
        sel = [tk for tk, m in zip(tokenized, mask) if m]
        freq = _word_freq(sel, topn=max_words * 3)
        _cloud_panel(ax, freq, title_map[key] + '  n=%d' % len(sel), color_map[key],
                     font_path, max_words, seed, lang=lang, fontsize=fontsize)

    fig.tight_layout()
    return axes


_FIT_LABEL = {
    'beta': 'Beta', 'truncnorm': '截断正态', 'arcsine': '反正弦',
    'uniform': '均匀', 'norm': '正态', 'gamma': '伽马',
    'lognorm': '对数正态', 'weibull_min': '韦布尔', 'expon': '指数',
    'johnsonsb': 'Johnson SB', 'triang': '三角', 'skewnorm': '偏态正态',
    'chi2': '卡方', 'invgamma': '逆伽马', 't': '学生t',
    'laplace': '拉普拉斯', 'logistic': '逻辑斯谛',
}


def plot_sentiment_hist(score, bins=24, fit='auto', neutral_band=0.0,
                        criterion='aic', candidates=None, ax=None,
                        figsize=(6.4, 3.8), color=None, pool='default',
                        lang=None, style=None, fontsize=None, dpi=None,
                        labels=True, fit_label=True):
    """情感分直方图叠加参数分布拟合曲线。

    Parameters
    ----------
    score : array_like
        0 到 1 的连续情感分。
    fit : str or None, default 'auto'
        ``'auto'`` 在候选分布里按 ``criterion`` 自动选优，也可以直接给
        scipy.stats 里的分布名，如 beta、truncnorm、johnsonsb、gamma、
        lognorm、weibull_min、skewnorm。给 None 时不画曲线。
    criterion : {'aic', 'bic', 'ks'}
        自动选优的准则。aic 与 bic 取小，ks 取检验 p 值大者。
    candidates : sequence of str, optional
        自动选优的候选集，给了就忽略 ``pool``。
    neutral_band : float
        中性带的半宽，画成灰色竖向阴影区间。
    pool : {'core', 'bounded', 'default', 'extended'}
        自动选优的候选池，默认十二个分布，含五个有界族与五个右偏族。
        拟合耗时与池的大小成正比，主题多时可以把池调回 core。

    Returns
    -------
    matplotlib.axes.Axes
        选中的分布、参数、KS 结果与完整拟合表写入 ``ax._pylda_fit``。
    """
    plt = _plt()
    from matplotlib.lines import Line2D
    from scipy import stats

    from ._sentiment import fit_sentiment_dist

    conf = _style.colors(style)
    sz = _size(fontsize)
    pos_c, neu_c, neg_c = _palette(style)
    color = color or pos_c

    s = np.asarray(score, dtype=float).ravel()
    s = s[np.isfinite(s)]
    if s.size == 0:
        raise ValueError('情感分为空')
    if s.min() < 0 or s.max() > 1:
        raise ValueError('情感分必须落在 0 到 1，外部模型输出先调 '
                         'assess.normalize_sentiment 映射')

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
        if dpi:
            ax.figure.set_dpi(dpi)

    counts, _edges, _patches = ax.hist(s, bins=bins, density=True, color=color,
                                       alpha=0.35, edgecolor='white', linewidth=0.6,
                                       label=_style.t('sent.obs', lang) if labels else None)
    top = float(np.nanmax(counts)) if len(counts) else 1.0

    info = {'fit': fit, 'n': int(s.size)}
    if fit is not None:
        table = fit_sentiment_dist(s, candidates=None if fit == 'auto' else [fit],
                                   criterion=criterion, pool=pool)
        name = str(table.loc[0, 'dist'])
        params = tuple(table.loc[0, 'params'])
        xs = np.linspace(1e-4, 1 - 1e-4, 400)
        with np.errstate(divide='ignore', invalid='ignore'):
            ys = getattr(stats, name).pdf(xs, *params)
        ys = np.asarray(ys, dtype=float)
        if np.any(np.isfinite(ys)):
            # 英文要留空格，中文直接拼接
            joiner = ' ' if _style.lang_of(lang) == 'en' else ''
            label = '%s%s%s' % (_FIT_LABEL.get(name, name), joiner,
                                _style.t('sent.fit', lang))
            if fit == 'auto':
                label += (' ' if joiner else '，') + _style.t('sent.auto', lang)
            ax.plot(xs, np.where(np.isfinite(ys), ys, np.nan), color=neg_c,
                    linewidth=1.8, label=label if fit_label else None)
            top = max(top, float(np.nanmax(ys[np.isfinite(ys)])))
        info.update({
            'chosen': name, 'params': params,
            'ks': float(table.loc[0, 'ks']), 'ks_p': float(table.loc[0, 'p']),
            'criterion': criterion, 'table': table, 'auto': fit == 'auto',
        })

    if neutral_band and neutral_band > 0:
        ax.axvspan(0.5 - neutral_band, 0.5 + neutral_band, color=neu_c, alpha=0.12,
                   linewidth=0)
        ax.text(0.5, 0.03, _style.t('sent.band', lang),
                transform=ax.get_xaxis_transform(), ha='center', va='bottom',
                fontsize=sz['tick'], color=conf['muted'],
                fontproperties=_style.font(sz['tick']))
    ax.axvline(float(np.mean(s)), color=conf['ink'], linestyle='--', linewidth=1)
    ax.axvline(float(np.median(s)), color=conf['ink'], linestyle=':', linewidth=1)
    if 'ks_p' in info:
        ax.text(0.02, 0.97, 'KS p=%.3f' % info['ks_p'], transform=ax.transAxes,
                va='top', fontsize=sz['annot'], color=conf['muted'],
                fontproperties=_style.font(sz['annot']))
    ax.set_xlim(0, 1)
    ax.set_xlabel(_style.t('sent.score', lang), fontproperties=_style.font(sz['axis']))
    ax.set_ylabel(_style.t('sent.density', lang), fontproperties=_style.font(sz['axis']))
    for lab in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        lab.set_fontproperties(_style.font(sz['tick']))
    ax.grid(True, linestyle=(0, (1, 3)), alpha=0.45, color=conf['faint'])

    # 均值和分位数并进图例，避免竖线旁的浮动文字与图例或柱顶挤在一起
    handles, labels_ = ax.get_legend_handles_labels()
    handles += [Line2D([], [], color=conf['ink'], linestyle='--', linewidth=1),
                Line2D([], [], color=conf['ink'], linestyle=':', linewidth=1)]
    labels_ += ['%s %.3f' % (_style.t('sent.mean', lang), np.mean(s)),
                '%s %.3f' % (_style.t('sent.median', lang), np.median(s))]
    if labels or fit_label:
        ax.legend(handles, labels_, prop=_style.font(sz['legend']), frameon=False,
                  loc='upper right')
    ax.set_ylim(0, top * (1.0 + 0.085 * len(labels_)))
    ax._pylda_fit = info
    _style.decorate(ax, style, grid=False)
    return ax


def _topic_row(table, key):
    """按主题名或位置取行，两种写法都收，找不到就点名报错。"""
    names = table['name'].astype(str).tolist()
    if isinstance(key, (int, np.integer)):
        if not -len(table) <= int(key) < len(table):
            raise IndexError('主题位置 %d 越界，可选 0 到 %d' % (key, len(table) - 1))
        return int(key)
    if key not in names:
        raise KeyError('主题名 %r 不在 profile 里，现有 %s' % (key, names))
    return names.index(key)


def plot_topic_pie(profile, min_docs=1, ax=None, figsize=None, title=True,
                   topics=None, ncols=None, title_fontsize=None,
                   lang=None, style=None, fontsize=None, dpi=None):
    """主题内情感占比的小多图饼。

    样本不足的主题在标题里标出文档数。主题数超过四个时列数默认三，
    也可以自己指定排布。

    Parameters
    ----------
    profile : pandas.DataFrame
        ``sentiment_profile`` 的输出。
    min_docs : int
        文档数低于该值的主题不画。设为 1 表示全画。
    topics : sequence, optional
        要画哪些主题，元素可以是主题名，也可以是行位置。按给定顺序排。
        缺省按 profile 的顺序全画。只有想要挑选时传，不要与 min_docs 混用。
    ncols : int, optional
        列数。缺省在主题数大于四时取三，否则排成一行。行数自适应。
    title_fontsize : float
        每个小图的标题字号。拼成多行多列后单格变小，标题太细会读不出
        主题名，默认值比绘图库的默认标题略大。
    """
    plt = _plt()
    conf = _style.colors(style)
    pos_c, neu_c, neg_c = _palette(style)
    sz = _size(fontsize)
    title_fontsize = sz['title'] if title_fontsize is None else float(title_fontsize)
    table = profile.reset_index(drop=True)
    if len(table) == 0:
        raise ValueError('profile 为空')

    if min_docs and min_docs > 1:
        table = table[table['n'].fillna(0) >= float(min_docs)].reset_index(drop=True)
        if len(table) == 0:
            raise ValueError('没有文档数达到 min_docs=%d 的主题' % int(min_docs))

    if topics is not None:
        keys = [topics] if isinstance(topics, (str, int, np.integer)) else list(topics)
        picked = [_topic_row(table, k) for k in keys]
        table = table.iloc[picked].reset_index(drop=True)
        if len(table) == 0:
            raise ValueError('topics 选完之后没有可画的主题')

    k = len(table)
    if ncols is None:
        cols = 3 if k > 4 else k
    else:
        cols = int(ncols)
        if cols < 1:
            raise ValueError('ncols 必须为正整数')
    cols = min(cols, k)
    rows = int(np.ceil(k / cols))
    if figsize is None:
        figsize = (3.1 * cols, 3.0 * rows)
    fig, axes = plt.subplots(rows, cols, figsize=figsize, squeeze=False)
    if dpi:
        fig.set_dpi(dpi)

    for i in range(rows * cols):
        ax_i = axes[i // cols][i % cols]
        if i >= k:
            ax_i.axis('off')
            continue
        r = table.iloc[i]
        vals = [max(float(r['pos']), 0.0), max(float(r['neu']), 0.0), max(float(r['neg']), 0.0)]
        if sum(vals) <= 0:
            ax_i.text(0.5, 0.5, _style.t('sent.no_sample', lang), ha='center',
                      va='center', transform=ax_i.transAxes, color=conf['muted'],
                      fontsize=sz['annot'], fontproperties=_style.font(sz['annot']))
            ax_i.axis('off')
            continue
        wedges, _txt = ax_i.pie(vals, colors=[pos_c, neu_c, neg_c], startangle=90,
                                counterclock=False,
                                wedgeprops=dict(width=0.42, edgecolor='white', linewidth=1.2))
        net = r['net'] if np.isfinite(r['net']) else 0.0
        ax_i.text(0, 0, '%+.2f' % net, ha='center', va='center', fontsize=sz['value'],
                  color=pos_c if net >= 0 else neg_c,
                  fontproperties=_style.font(sz['value'], 'bold'))
        if title:
            ax_i.set_title('%s  n=%.0f' % (r['name'], r['n']), fontsize=title_fontsize,
                           pad=4, color=conf['ink'],
                           fontproperties=_style.font(title_fontsize))
        else:
            ax_i.set_title('n=%.0f' % r['n'], fontsize=title_fontsize - 1.0,
                           pad=4, color=conf['muted'],
                           fontproperties=_style.font(title_fontsize - 1.0))

    from matplotlib.patches import Patch as _Patch

    handles = [_Patch(facecolor=pos_c, label=_style.t('sent.pos', lang)),
               _Patch(facecolor=neu_c, label=_style.t('sent.neu', lang)),
               _Patch(facecolor=neg_c, label=_style.t('sent.neg', lang))]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False,
               prop=_style.font(sz['legend']), bbox_to_anchor=(0.5, -0.01))
    # 顶部留出 4% 给总标题，否则总标题会压住第一行的面板标题
    fig.tight_layout(rect=(0, 0.03, 1, 0.955))
    return axes


def plot_sentiment_diff(profile, test=None, sort_by='net', figsize=(11.0, 4.6),
                        lang=None, style=None, fontsize=None, dpi=None, cmap=None):
    """主题间情感构成差异：左侧百分比堆叠条，右侧标准化残差热力图。

    Parameters
    ----------
    profile : pandas.DataFrame
        sentiment_profile 的输出。
    test : pandas.Series, optional
        sentiment_test 的输出。缺省时由本函数重新计算，两者都要求
        主题数不少于二、情感类别不少于二。

    Returns
    -------
    tuple
        (fig, (ax_bar, ax_heat))
    """
    plt = _plt()
    from scipy import stats

    conf = _style.colors(style)
    sz = _size(fontsize)
    pos_c, neu_c, neg_c = _palette(style)
    cmap = cmap or conf['div']
    cat_cn = {'pos': _style.t('sent.pos', lang), 'neu': _style.t('sent.neu', lang),
              'neg': _style.t('sent.neg', lang)}

    table = profile.reset_index(drop=True).copy()
    if sort_by and sort_by in table.columns:
        table = table.sort_values(sort_by, ascending=False).reset_index(drop=True)

    cols = ['pos', 'neu', 'neg']
    obs = table[cols].to_numpy(dtype=float)
    totals = obs.sum(axis=1, keepdims=True)
    share = np.divide(obs, totals, out=np.zeros_like(obs), where=totals > 0) * 100

    fig, (ax_bar, ax_heat) = plt.subplots(1, 2, figsize=figsize,
                                          gridspec_kw={'width_ratios': [1.0, 1.0]})
    if dpi:
        fig.set_dpi(dpi)

    names = table['name'].astype(str).tolist()
    left = np.zeros(len(table))
    for j, (key, color) in enumerate(zip(cols, [pos_c, neu_c, neg_c])):
        ax_bar.barh(names, share[:, j], left=left, color=color, height=0.62,
                    edgecolor='none', label=cat_cn[key])
        left += share[:, j]
    for i, v in enumerate(table['n'].to_numpy()):
        ax_bar.text(101.0, i, 'n=%.0f' % v, va='center', fontsize=sz['annot'],
                    color=conf['muted'], fontproperties=_style.font(sz['annot']))
    ax_bar.invert_yaxis()
    ax_bar.set_xlim(0, 112)
    ax_bar.set_xlabel(_style.t('sent.share_pct', lang),
                      fontproperties=_style.font(sz['axis']))
    for lab in list(ax_bar.get_xticklabels()) + list(ax_bar.get_yticklabels()):
        lab.set_fontproperties(_style.font(sz['tick']))
    ax_bar.grid(True, axis='x', linestyle=(0, (1, 3)), alpha=0.4, color=conf['faint'])
    ax_bar.legend(prop=_style.font(sz['legend']), frameon=False, ncol=3,
                  loc='lower center', bbox_to_anchor=(0.5, -0.26))
    ax_bar.tick_params(length=0)

    keep = totals.ravel() > 0
    col_keep = obs.sum(axis=0) > 0
    obs2 = obs[np.ix_(keep, col_keep)]
    used_cols = [c for c, kp in zip(cols, col_keep) if kp]
    label_cols = [cat_cn[c] for c in used_cols]
    if obs2.shape[0] < 2 or obs2.shape[1] < 2:
        ax_heat.axis('off')
        ax_heat.text(0.5, 0.5, _style.t('sent.insufficient', lang), ha='center',
                     va='center', transform=ax_heat.transAxes, color=conf['muted'],
                     fontproperties=_style.font(sz['axis']))
        return fig, (ax_bar, ax_heat)

    if test is not None:
        chi2 = float(test['chi2'])
        p = float(test['p'])
        v = float(test['cramers_v'])
        expected = stats.chi2_contingency(obs2, correction=False)[3]
    else:
        chi2, p, dof, expected = stats.chi2_contingency(obs2, correction=False)
        n = obs2.sum()
        v = float(np.sqrt(chi2 / (n * min(obs2.shape[0] - 1, obs2.shape[1] - 1))))

    resid = (obs2 - expected) / np.sqrt(expected)

    vmax = float(np.nanmax(np.abs(resid))) if resid.size else 1.0
    im = ax_heat.imshow(resid, cmap=cmap, vmin=-vmax, vmax=vmax, aspect='auto')
    labels_keep = [n for n, kp in zip(names, keep) if kp]
    ax_heat.set_xticks(range(len(used_cols)))
    ax_heat.set_xticklabels(label_cols, fontsize=sz['tick'])
    ax_heat.set_yticks(range(len(labels_keep)))
    ax_heat.set_yticklabels(labels_keep, fontsize=sz['annot'])
    for i in range(resid.shape[0]):
        for j in range(resid.shape[1]):
            val = resid[i, j]
            ax_heat.text(j, i, '%.1f' % val, ha='center', va='center',
                         fontsize=sz['annot'],
                         fontproperties=_style.font(sz['annot']),
                         color=matrix_text_color(plt.get_cmap(cmap), val, -vmax, vmax))
    ax_heat.set_title('%s  χ²=%.1f  p=%.3f  V=%.2f'
                      % (_style.t('sent.resid', lang), chi2, p, v),
                      fontsize=sz['title'], fontproperties=_style.font(sz['title']))
    # 列标签本身就是情感类别，再加轴名会与左图的轴名错位
    for lab in list(ax_heat.get_xticklabels()) + list(ax_heat.get_yticklabels()):
        lab.set_fontproperties(_style.font(sz['tick']))
    cb = _style.colorbar(fig, im, ax=ax_heat, size=sz['annot'],
                         fraction=0.046, pad=0.03, lang=lang)
    cb.ax.set_title(_style.t('sent.resid_short', lang),
                    fontproperties=_style.font(sz['annot']), color=conf['muted'],
                    pad=5)

    fig.tight_layout()
    return fig, (ax_bar, ax_heat)


def plot_sentiment_trend(trend, names=None, key='net', ax=None, figsize=(8.0, 4.8),
                         min_n=1, rolling=0, show_points=True, lang=None,
                         style=None, fontsize=None, dpi=None, cmap=None,
                         legend_ncol=2):
    """主题情感净值随时间的曲线。

    Parameters
    ----------
    trend : pandas.DataFrame
        sentiment_trend 的输出。
    key : {'net', 'pos_rate', 'neg_rate'}
        纵轴指标。net 是正负占比之差，最直观。
    min_n : int, default 1
        样本量低于该值的期不连线，避免单篇文档造成的锯齿。
    rolling : int, default 0
        中心滑动平均的窗口，大于 1 时实线走平滑值，原始观测退为淡色点。
        每期样本只有十几条时，单季净值的抽样波动可达正负 0.3，不平滑
        就看不到方向。
    show_points : bool, default True
        是否保留原始观测点。

    Returns
    -------
    matplotlib.axes.Axes
    """
    plt = _plt()
    from pandas import Series

    conf = _style.colors(style)
    sz = _size(fontsize)

    if trend is None or len(trend) == 0:
        raise ValueError('trend 为空')
    if key not in trend.columns:
        raise ValueError('key 必须是 net、pos_rate 或 neg_rate')

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
        if dpi:
            ax.figure.set_dpi(dpi)

    periods = list(dict.fromkeys(trend['period'].astype(str).tolist()))
    x = {p: i for i, p in enumerate(periods)}
    if cmap is not None:
        cmap_obj = plt.get_cmap(cmap) if hasattr(plt, 'get_cmap') else plt.cm.get_cmap(cmap)
    else:
        cmap_obj = None
    series = _style.series_styles(trend['topic'].nunique(), style)

    for idx, (t, sub) in enumerate(trend.groupby('topic', sort=True)):
        sub = sub.sort_values('period')
        xs, ys = [], []
        for _, r in sub.iterrows():
            if r['n'] < min_n or not np.isfinite(r[key]):
                continue
            xs.append(x[str(r['period'])])
            ys.append(float(r[key]))
        if not xs:
            continue
        name = names[int(t)] if names is not None else str(sub['name'].iloc[0])
        base_color, linestyle, marker = series[idx % len(series)]
        color = cmap_obj(idx % 10) if cmap_obj is not None else base_color
        if rolling and int(rolling) > 1 and len(xs) >= int(rolling):
            # min_periods 取 1，端点只拿得到一侧的观测，允许它算，否则曲线两端
            # 各留一个空档，首期与末期的点孤零零挂在外面
            smooth = Series(ys).rolling(int(rolling), center=True,
                                        min_periods=1).mean()
            ax.plot(smooth.index, smooth.to_numpy(), linestyle=linestyle,
                    marker=marker, markersize=4.2, linewidth=1.9, color=color,
                    label=name, alpha=0.95, zorder=3)
            if show_points:
                ax.plot(xs, ys, linestyle='none', marker=marker, markersize=3.8,
                        color=color, alpha=0.34, markeredgewidth=0, zorder=2)
        else:
            ax.plot(xs, ys, linestyle=linestyle, marker=marker, markersize=4.5,
                    linewidth=1.6, color=color, label=name, alpha=0.92)

    ax.axhline(0, color=conf['muted'], linewidth=0.9, linestyle='--')
    ax.set_xticks(range(len(periods)))
    ax.set_xticklabels(periods, fontsize=sz['tick'], rotation=30, ha='right')
    ax.set_ylabel({'net': _style.t('sent.net', lang),
                   'pos_rate': _style.t('sent.pos_rate', lang),
                   'neg_rate': _style.t('sent.neg_rate', lang)}[key], labelpad=10,
                  fontproperties=_style.font(sz['axis']))
    ax.set_xlabel(_style.t('sent.time', lang), fontproperties=_style.font(sz['axis']))
    for lab in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        lab.set_fontproperties(_style.font(sz['tick']))
    ax.grid(True, linestyle=(0, (1, 3)), alpha=0.4, color=conf['faint'])
    ax.legend(prop=_style.font(sz['legend']), frameon=False, ncol=legend_ncol,
              loc='upper center', bbox_to_anchor=(0.5, -0.28))
    fig = ax.figure
    fig.tight_layout()
    _style.decorate(ax, style, grid=False)
    return ax


def plot_polarization(profile, ax=None, figsize=(6.4, 4.4), label=True, lang=None,
                      style=None, fontsize=None, dpi=None):
    """净情感与极化度的联合分布，点大小表示文档量。

    横轴越右说明口碑越正，纵轴越高说明内部意见越撕裂。右上角是
    「好评但争议大」，通常是服务标准化不足的信号；左上角是「差评且
    分裂」，往往是需求分层而非整体质量差。
    """
    plt = _plt()
    conf = _style.colors(style)
    pos_c, neu_c, neg_c = _palette(style)
    sz = _size(fontsize)
    table = profile[profile['enough']].reset_index(drop=True)
    if len(table) == 0:
        raise ValueError('没有样本量达标的主题')
    table = table[np.isfinite(table['polar']) & np.isfinite(table['net'])]
    if len(table) == 0:
        raise ValueError('极化度在软分配下无定义，请用 hard 权重重算 profile')

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)
        if dpi:
            ax.figure.set_dpi(dpi)

    # 按净情感排序后再画，相邻主题的标签上下交替，避免两点挨近时文字叠在一起
    table = table.sort_values('net').reset_index(drop=True)
    sizes = 40 + 260 * (table['n'] / max(float(table['n'].max()), 1e-9))
    colors = [pos_c if v >= 0 else neg_c for v in table['net']]
    ax.scatter(table['net'], table['polar'], s=sizes, c=colors, alpha=0.78,
               edgecolors='white', linewidths=1.1, zorder=3)

    ax.axvline(0, color=conf['muted'], linestyle='--', linewidth=0.9)
    ax.axhline(float(table['polar'].mean()), color=conf['faint'],
               linestyle=(0, (2, 3)), linewidth=0.9)

    if label:
        for i, r in table.iterrows():
            dy = 12 if i % 2 == 0 else -17
            ax.annotate(str(r['name']), (r['net'], r['polar']),
                        xytext=(0, dy), textcoords='offset points',
                        fontsize=sz['annot'], ha='center',
                        va='bottom' if dy > 0 else 'top', zorder=4,
                        fontproperties=_style.font(sz['annot']),
                        bbox=dict(facecolor='white', edgecolor='none', alpha=0.7, pad=1.0))

    ax.set_xlabel(_style.t('sent.net_axis', lang),
                  fontproperties=_style.font(sz['axis']))
    ax.set_ylabel(_style.t('sent.polar_axis', lang),
                  fontproperties=_style.font(sz['axis']))
    for lab in list(ax.get_xticklabels()) + list(ax.get_yticklabels()):
        lab.set_fontproperties(_style.font(sz['tick']))
    # 极化度是有界量，下界不压到 0，留出数据下方的空白，避免三点挤在顶端
    low = max(0.0, float(table['polar'].min()) - 0.15)
    ax.set_ylim(low, 1.06)
    ax.margins(x=0.16)
    ax.grid(True, linestyle=(0, (1, 3)), alpha=0.4, color=conf['faint'])
    _style.decorate(ax, style, grid=False)
    return ax





