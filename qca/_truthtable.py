# -*- coding: utf-8 -*-
"""真值表构建。

真值表把每个案例按条件的隶属度是否达到 0.5 归到一个组态，再统计
该组态的案例数、组态隶属度对结果的一致性以及 PRI。只有同时通过
频次阈值与一致性阈值的组态才被赋值为 1，频次不足的组态记为
remainder，作为布尔最小化时的逻辑余项候选。

组态一致性用该组案例的模糊隶属度计算，不是把案例二分化之后再算，
这样与 R 语言 QCA 包 truthTable 的口径一致。
"""

import numpy as np
import pandas as pd


def _pattern_code(bits):
    code = 0
    for b in bits:
        code = code * 2 + int(b)
    return code


def _pri(x, y):
    inter = np.minimum(x, y)
    inter_neg = np.minimum(inter, 1.0 - y)
    num = float(inter.sum()) - float(inter_neg.sum())
    den = float(x.sum()) - float(inter_neg.sum())
    return num / den if den > 0 else np.nan


def truthtable(conditions, outcome, freq=1, incl=0.9, pri=None, complete=False, labels=None):
    """构建模糊集真值表。

    Parameters
    ----------
    conditions : pandas.DataFrame or array_like
        已校准的条件表，值域 0 到 1，每行一个案例。
    outcome : array_like
        已校准的结果变量。
    freq : int, default 1
        组态被赋值为 1 所需的最小案例数。案例数少于该值的组态记为
        remainder，不参与正例集合，但可作为逻辑余项参与最小化。
    incl : float, default 0.9
        组态一致性的下限。
    pri : float, optional
        组态的 PRI 下限。给了就与 incl 同时生效，能压掉同时接近 1 与
        接近 0 的偏斜组态。
    complete : bool, default False
        是否补齐全部 2 的 k 次方个组态。补齐后未观察组态也列出，
        便于在最小化前看清逻辑余项的总量。
    labels : list of str, optional
        数组输入时的条件名。

    Returns
    -------
    pandas.DataFrame
        每个观察到的组态一行，列为 code、pattern、各条件取值、n、
        incl、pri、outcome。outcome 取 1、0 或 remainder。
    """
    if isinstance(conditions, pd.DataFrame):
        frame = conditions.astype(float)
        names = list(frame.columns)
    else:
        arr = np.asarray(conditions, dtype=float)
        if arr.ndim == 1:
            arr = arr[:, None]
        names = labels or ['C%d' % (i + 1) for i in range(arr.shape[1])]
        frame = pd.DataFrame(arr, columns=names)

    y = np.asarray(outcome, dtype=float).ravel()
    if len(y) != len(frame):
        raise ValueError('结果变量长度 %d 与条件表行数 %d 不一致' % (len(y), len(frame)))
    if frame.isna().any().any():
        raise ValueError('条件表含缺失值，先补齐或删除再建真值表')
    if not (0.0 <= frame.to_numpy().min() and frame.to_numpy().max() <= 1.0):
        raise ValueError('条件表未校准，取值必须落在 0 到 1')

    k = frame.shape[1]
    bits = (frame.to_numpy() >= 0.5).astype(int)
    codes = np.array([_pattern_code(row) for row in bits])
    cond_values = frame.to_numpy()

    rows = []
    for code in np.unique(codes):
        mask = codes == code
        x = cond_values[mask]
        yy = y[mask]
        # 组态隶属度按赋值方向取各条件的隶属度，条件为 0 时取补集，
        # 再对案例取最小值，最后对案例求一致性
        lit = np.where(x >= 0.5, x, 1.0 - x)
        group = lit.min(axis=1)
        sum_group = float(group.sum())
        row_incl = float(np.minimum(group, yy).sum()) / sum_group if sum_group > 0 else 0.0
        row_pri = _pri(group, yy)
        pattern = format(int(code), '0%db' % k)

        if len(yy) < freq:
            flag = 'remainder'
        elif row_incl >= incl and (pri is None or (row_pri is not None and row_pri >= pri)):
            flag = 1
        else:
            flag = 0

        record = {'code': int(code), 'pattern': pattern}
        for name, bit in zip(names, pattern):
            record[name] = int(bit)
        record.update({'n': int(mask.sum()), 'incl': row_incl, 'pri': row_pri,
                       'outcome': flag})
        rows.append(record)

    table = pd.DataFrame(rows).sort_values('code').reset_index(drop=True)

    if complete:
        present = set(table['code'].tolist())
        extra = []
        for code in range(2 ** k):
            if code in present:
                continue
            pattern = format(code, '0%db' % k)
            record = {'code': code, 'pattern': pattern}
            for name, bit in zip(names, pattern):
                record[name] = int(bit)
            record.update({'n': 0, 'incl': np.nan, 'pri': np.nan, 'outcome': 'remainder'})
            extra.append(record)
        if extra:
            table = pd.concat([table, pd.DataFrame(extra)], ignore_index=True)
            table = table.sort_values('code').reset_index(drop=True)

    table.attrs['freq'] = int(freq)
    table.attrs['incl'] = float(incl)
    table.attrs['pri'] = None if pri is None else float(pri)
    table.attrs['positive'] = int((table['outcome'] == 1).sum())
    table.attrs['remainders'] = int((table['outcome'] == 'remainder').sum())
    return table
