# -*- coding: utf-8 -*-
"""布尔最小化。

三种解的行为按 R 语言 QCA 包的口径实现：

- 复杂解只对赋值为 1 的观察组态做 Quine-McCluskey 最小化，不引入
  任何逻辑余项。
- 中间解把符合方向性期望的逻辑余项当作无关项。方向性期望来自理论，
  算法无法从数据推断，因此必须由调用方给出。
- 简约解把全部未观察组态当作无关项，得到最简式。

关于缺省行为：R 包的 minimize 在 dir.exp 为 NULL 时不会报错，而是
照常运行，输出的内容等同于复杂解，只是在结果结构里仍占中间解的
位置。本实现沿用这一宽容行为，但在返回值里写明 actual_solution 并
发出警告，把静默陷阱变成可见提示。需要中间解就必须显式给
directional，否则拿到的只是复杂解。
"""

import warnings

import numpy as np
import pandas as pd

from ._truthtable import truthtable

_MAX_CONDITIONS = 10


def _to_bits(code, k):
    return format(int(code), '0%db' % k)


def _combine(a, b):
    diff = -1
    for i in range(len(a)):
        if a[i] != b[i]:
            if diff >= 0:
                return None
            diff = i
    if diff < 0:
        return None
    return a[:diff] + '-' + a[diff + 1:]


def _prime_implicants(start):
    """标准 Quine-McCluskey 的素蕴含项枚举。"""
    current = set(start)
    primes = set()
    while current:
        used = set()
        nxt = set()
        items = sorted(current)
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                merged = _combine(items[i], items[j])
                if merged is not None:
                    used.add(items[i])
                    used.add(items[j])
                    nxt.add(merged)
        primes |= (current - used)
        current = nxt
    return primes


def _covers(pattern, code, k):
    bits = _to_bits(code, k)
    for p, b in zip(pattern, bits):
        if p != '-' and p != b:
            return False
    return True


def _minimum_cover(primes, targets, k, node_limit=200000):
    """先取必要素蕴含项，再对剩余目标做带剪枝的分支限界。

    不用 Petrick 法：条件数到 6 以上时素蕴含项与目标同时膨胀，Petrick
    的乘积式展开在一步推导里就可能产生百万级集合。分支限界只在当前
    最好解的长度内探索，配合必要项先行，实际数据上很快收敛。
    """
    cover = {}
    for p in primes:
        hit = {t for t in targets if _covers(p, t, k)}
        if hit:
            cover[p] = hit
    if not cover:
        return []

    # 素蕴含项支配：覆盖集合是别人的真子集，或与之相等但字典序靠后，
    # 才可从覆盖表里删。相等时若按子集互判，两个等价项会同时被删光，
    # 后面取最大覆盖目标时无项可选。
    redundant = set()
    items = list(cover)
    for p in items:
        for q in items:
            if p == q:
                continue
            if cover[p] < cover[q] or (cover[p] == cover[q] and p > q):
                redundant.add(p)
                break
    for p in redundant:
        cover.pop(p, None)

    selected = []
    remaining = set(targets)
    changed = True
    while changed:
        changed = False
        for t in sorted(remaining):
            cands = [p for p, s in cover.items() if t in s]
            if len(cands) == 1:
                selected.append(cands[0])
                remaining -= cover[cands[0]]
                changed = True
                break

    if not remaining:
        return sorted(selected)

    best = None
    nodes = [0]
    exhausted = [False]

    def rec(chosen, uncovered):
        nonlocal best
        nodes[0] += 1
        if nodes[0] > node_limit:
            exhausted[0] = True
            return
        if not uncovered:
            if best is None or len(chosen) < len(best):
                best = list(chosen)
            return
        if best is not None and len(chosen) + 1 >= len(best):
            return
        # 从最难覆盖的目标分叉：可选素蕴含项越少，剪枝越早生效
        pivot = min(uncovered, key=lambda x: sum(1 for s in cover.values() if x in s))
        cands = [p for p, s in cover.items() if pivot in s and p not in chosen]
        cands.sort(key=lambda p: -len(cover[p] & uncovered))
        for p in cands:
            rec(chosen + [p], uncovered - cover[p])
            if exhausted[0]:
                return

    rec(list(selected), set(remaining))
    if best is None:
        if not cover:
            return []
        greedy = list(selected)
        left = set(remaining)
        while left:
            p = max(cover, key=lambda x: len(cover[x] & left))
            greedy.append(p)
            left -= cover[p]
        return sorted(greedy)
    return sorted(best)


def solution_membership(patterns, conditions):
    """按解的析取式合成每个案例的隶属度。

    每个解项内部取条件的最小值，解项之间取最大值，与模糊集的并交
    算子一致。
    """
    arr = conditions.to_numpy(dtype=float)
    out = np.zeros(len(arr))
    for pattern in patterns:
        if len(pattern) != arr.shape[1]:
            raise ValueError('解项长度 %d 与条件数 %d 不一致' % (len(pattern), arr.shape[1]))
        term = np.ones(len(arr))
        for i, ch in enumerate(pattern):
            if ch == '1':
                term = np.minimum(term, arr[:, i])
            elif ch == '0':
                term = np.minimum(term, 1.0 - arr[:, i])
        out = np.maximum(out, term)
    return out


def _term_stats(pattern, conditions, outcome):
    membership = solution_membership([pattern], conditions)
    y = np.asarray(outcome, dtype=float)
    inter = np.minimum(membership, y)
    sum_m = float(membership.sum())
    sum_i = float(inter.sum())
    incl = sum_i / sum_m if sum_m > 0 else np.nan
    cov = sum_i / float(y.sum()) if float(y.sum()) > 0 else np.nan
    inter_neg = np.minimum(inter, 1.0 - y)
    den = sum_m - float(inter_neg.sum())
    pri = (sum_i - float(inter_neg.sum())) / den if den > 0 else np.nan
    return incl, cov, pri


def _pattern_to_terms(pattern, names):
    terms = []
    for ch, name in zip(pattern, names):
        if ch == '1':
            terms.append((name, 1))
        elif ch == '0':
            terms.append((name, 0))
    return terms


def _terms_to_expression(terms):
    if not terms:
        return '1'
    parts = []
    for name, polarity in terms:
        parts.append(name if polarity == 1 else '~' + name)
    return ' * '.join(parts)


def _compatible(pattern, directional, names):
    for ch, name in zip(pattern, names):
        if name in directional and ch != '-':
            if int(ch) != int(directional[name]):
                return False
    return True


def minimize(conditions, outcome, freq=1, incl=0.9, pri=None, directional=None,
             solution='complex', labels=None, max_conditions=_MAX_CONDITIONS):
    """对真值表做布尔最小化。

    Parameters
    ----------
    conditions : pandas.DataFrame or array_like
        已校准的条件表。
    outcome : array_like
        已校准的结果变量。
    freq, incl, pri
        与 :func:`truthtable` 同义。
    directional : dict, optional
        方向性期望，形如 ``{'教育价值': 1, '社会价值': 1}``，值为 1 表示
        预期该条件出现，0 表示预期缺席。只允许这些逻辑余项进入最小化。
        为 None 时不引入任何余项，输出内容等同复杂解。
    solution : {'complex', 'intermediate', 'parsimonious'}
        解的类型。parsimonious 把全部未观察组态当作无关项。
    labels : list of str, optional
        数组输入时的条件名。
    max_conditions : int, default 10
        条件数上限。2 的 k 次方行与素蕴含项数量随 k 指数增长，超过
        上限直接拒绝而不是跑很久再失败。

    Returns
    -------
    dict
        truthtable 真值表，solution_type 请求的类型，actual_solution 实际
        执行的类型，terms 解项明细，stats 整体统计，diagnostics 诊断信息。
    """
    if solution not in ('complex', 'intermediate', 'parsimonious'):
        raise ValueError("solution 只接受 'complex'、'intermediate'、'parsimonious'，收到 %r"
                         % (solution,))

    if isinstance(conditions, pd.DataFrame):
        frame = conditions.astype(float)
        names = list(frame.columns)
    else:
        arr = np.asarray(conditions, dtype=float)
        if arr.ndim == 1:
            arr = arr[:, None]
        names = labels or ['C%d' % (i + 1) for i in range(arr.shape[1])]
        frame = pd.DataFrame(arr, columns=names)

    k = frame.shape[1]
    if k > max_conditions:
        raise ValueError('条件数 %d 超过上限 %d，真值表与素蕴含项会指数膨胀'
                         % (k, max_conditions))

    table = truthtable(frame, outcome, freq=freq, incl=incl, pri=pri, complete=True)
    observed = table[table['n'] > 0]
    positive = set(int(c) for c in observed.loc[observed['outcome'] == 1, 'code'])
    observed_codes = set(int(c) for c in observed['code'])
    all_codes = set(range(2 ** k))
    remainders = all_codes - observed_codes

    actual = solution
    note = ''
    if solution == 'complex':
        dontcares = set()
    elif solution == 'parsimonious':
        dontcares = set(remainders)
    else:
        if directional is None:
            # 与 R 包一致：不报错，照常出结果，但内容等于复杂解
            actual = 'complex'
            dontcares = set()
            note = '未给方向性期望，中间解退化为复杂解，结果中没有纳入任何逻辑余项'
            warnings.warn(note, RuntimeWarning, stacklevel=2)
        else:
            dontcares = set(c for c in remainders if _compatible(_to_bits(c, k), directional, names))
            ignored = len(remainders) - len(dontcares)
            note = '纳入 %d 个与方向性期望兼容的逻辑余项，忽略 %d 个' % (len(dontcares), ignored)

    if not positive:
        raise ValueError('没有赋值为 1 的组态，检查 freq、incl 与 pri 阈值')

    primes = _prime_implicants([_to_bits(c, k) for c in positive]
                               + [_to_bits(c, k) for c in dontcares])
    selected = _minimum_cover(primes, positive, k)
    selected = sorted(selected)

    y = np.asarray(outcome, dtype=float)
    terms = []
    for pattern in selected:
        term_incl, term_cov, term_pri = _term_stats(pattern, frame, y)
        tuples = _pattern_to_terms(pattern, names)
        terms.append({
            'pattern': pattern,
            'expression': _terms_to_expression(tuples),
            'conditions': tuples,
            'incl': term_incl,
            'cov': term_cov,
            'pri': term_pri,
            'conditions_used': len(tuples),
        })

    membership = solution_membership(selected, frame)
    inter = np.minimum(membership, y)
    sum_m = float(membership.sum())
    sum_i = float(inter.sum())
    inter_neg = np.minimum(inter, 1.0 - y)
    den = sum_m - float(inter_neg.sum())
    stats = {
        'incl': sum_i / sum_m if sum_m > 0 else np.nan,
        'cov': sum_i / float(y.sum()) if float(y.sum()) > 0 else np.nan,
        'pri': (sum_i - float(inter_neg.sum())) / den if den > 0 else np.nan,
        'n_terms': len(terms),
        'n_positive': len(positive),
        'n_cases': int(len(frame)),
    }

    return {
        'truthtable': table,
        'solution_type': solution,
        'actual_solution': actual,
        'terms': terms,
        'stats': stats,
        'diagnostics': {
            'requested': solution,
            'actual': actual,
            'directional_given': directional is not None,
            'remainders_total': len(remainders),
            'remainders_used': len(dontcares),
            'note': note,
        },
    }


def core_conditions(parsimonious, intermediate):
    """对比简约解与中间解，标出核心条件与边缘条件。

    同时出现在简约解与中间解中的条件为核心条件，只出现在中间解中的
    为边缘条件。两个解的条件极性与名称都要一致才算同一条件。

    Parameters
    ----------
    parsimonious, intermediate : dict
        :func:`minimize` 的返回值。

    Returns
    -------
    pandas.DataFrame
        列含 condition、polarity、in_parsimonious、in_intermediate、role。
    """
    def collect(result):
        bag = set()
        for term in result['terms']:
            for name, polarity in term['conditions']:
                bag.add((name, int(polarity)))
        return bag

    core = collect(parsimonious)
    inter = collect(intermediate)
    rows = []
    for key in sorted(core | inter):
        name, polarity = key
        rows.append({
            'condition': name,
            'polarity': polarity,
            'in_parsimonious': key in core,
            'in_intermediate': key in inter,
            'role': 'core' if (key in core and key in inter) else 'peripheral',
        })
    return pd.DataFrame(rows)
