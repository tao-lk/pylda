# -*- coding: utf-8 -*-
"""编码长表、矩阵转换、人工表、合并与复核队列。

三种编码法都吐同一张长表，方法之间只在method列上分家。比较、合并、
复核、统计全部只认这一张，避免为每种方法各写一套口径。

长表跨表比较的第一道闸是measure列：mention测的是有没有提到，stance
测的是支持还是反对。两者不能混在一张表里算一致性，混了以后所有指标
都失去意义，所以合并与比较入口都会校验它。
"""

import numpy as np
import pandas as pd

from ._schema import _coerce_schema, matrix_frame

LONG_COLUMNS = ['doc_id', 'var_id', 'dim_id', 'measure', 'method', 'coder',
                'run', 'value', 'evidence', 'locator', 'confidence',
                'verified', 'n_hits', 'note']

METHODS = ('lexicon', 'manual', 'llm')
MEASURES = ('mention', 'stance')


def _int_array(values):
    """0、1与缺失混在一列时用可空整数，避免1.0与1两种身份。"""
    out = []
    for v in values:
        if v is None:
            out.append(pd.NA)
            continue
        try:
            if pd.isna(v):
                out.append(pd.NA)
                continue
        except (TypeError, ValueError):
            pass
        out.append(int(v))
    return pd.array(out, dtype='Int64')


def _flag_array(values):
    out = []
    for v in values:
        if v is None:
            out.append(pd.NA)
            continue
        try:
            if pd.isna(v):
                out.append(pd.NA)
                continue
        except (TypeError, ValueError):
            pass
        out.append(bool(v))
    return pd.array(out, dtype='boolean')


def make_long(records, schema=None):
    """把任意来源的编码结果整理成规范长表。

    Parameters
    ----------
    records : DataFrame or list of dict
        至少要带 doc_id、var_id、method、value 四列，其余缺列按默认补齐。
    schema : DataFrame or dict, optional
        给了就按变量表补 dim_id，并校验 var_id 是否都在表内。

    Returns
    -------
    pandas.DataFrame
        列顺序固定为 ``LONG_COLUMNS``。
    """
    if isinstance(records, pd.DataFrame):
        frame = records.copy()
    else:
        frame = pd.DataFrame(list(records))
    if frame.empty:
        out = pd.DataFrame({c: [] for c in LONG_COLUMNS})
        out['value'] = _int_array([])
        out['run'] = _int_array([])
        out['verified'] = _flag_array([])
        return out

    for col in ('doc_id', 'var_id', 'method', 'value'):
        if col not in frame.columns:
            raise ValueError('长表缺少列 %s' % col)

    frame['doc_id'] = frame['doc_id'].astype(str)
    frame['var_id'] = frame['var_id'].astype(str)

    if schema is not None:
        schema = _coerce_schema(schema)
        known = set(schema['var_id'])
        unknown = sorted(set(frame['var_id']) - known)
        if unknown:
            raise ValueError('长表里有变量表外的编号：%s' % '、'.join(unknown[:8]))
        dim_of = dict(zip(schema['var_id'], schema['dim_id']))
        frame['dim_id'] = frame['var_id'].map(dim_of)

    if 'dim_id' not in frame.columns:
        frame['dim_id'] = frame['var_id'].str.split(':').str[0]
    frame['dim_id'] = frame['dim_id'].fillna(frame['var_id'].str.split(':').str[0]).astype(str)

    frame['method'] = frame['method'].astype(str)
    bad = sorted(set(frame['method']) - set(METHODS))
    if bad:
        raise ValueError("method 只接受 %s，收到 %s" % ('、'.join(METHODS), '、'.join(bad)))

    if 'measure' not in frame.columns:
        frame['measure'] = 'mention'
    frame['measure'] = frame['measure'].fillna('mention').astype(str)
    bad = sorted(set(frame['measure']) - set(MEASURES))
    if bad:
        raise ValueError("measure 只接受 mention 与 stance，收到 %s" % '、'.join(bad))

    if 'coder' not in frame.columns:
        frame['coder'] = frame['method']
    frame['coder'] = frame['coder'].fillna(frame['method']).astype(str)

    if 'run' not in frame.columns:
        frame['run'] = 1
    frame['run'] = frame['run'].fillna(1).astype(int)

    values = []
    for v in frame['value'].tolist():
        try:
            if v is None or pd.isna(v):
                values.append(pd.NA)
                continue
        except (TypeError, ValueError):
            pass
        if isinstance(v, str):
            raise ValueError('value 只接受 0、1 与缺失，收到字符串 %r' % v)
        iv = int(v)
        if iv not in (0, 1):
            raise ValueError('value 只接受 0 与 1，收到 %r' % v)
        values.append(iv)
    frame['value'] = _int_array(values)

    for col in ('evidence', 'locator', 'note'):
        if col not in frame.columns:
            frame[col] = ''
        frame[col] = frame[col].fillna('').astype(str)

    if 'confidence' not in frame.columns:
        frame['confidence'] = np.nan
    frame['confidence'] = pd.to_numeric(frame['confidence'], errors='coerce').astype(float)

    if 'verified' not in frame.columns:
        frame['verified'] = pd.NA
    frame['verified'] = _flag_array(frame['verified'].tolist())

    if 'n_hits' not in frame.columns:
        frame['n_hits'] = pd.NA
    frame['n_hits'] = _int_array(frame['n_hits'].tolist())

    return frame[LONG_COLUMNS].reset_index(drop=True)


def _majority(values):
    """多数决。平票返回缺失，同时回报多数占比，占比就是稳定率。"""
    vals = [int(v) for v in values if v is not None and not pd.isna(v)]
    if not vals:
        return pd.NA, 0.0
    counts = pd.Series(vals).value_counts()
    top = int(counts.index[0])
    hit = int(counts.iloc[0])
    share = hit / float(len(vals))
    if hit * 2 > len(vals):
        return top, share
    return pd.NA, share


def _method_cells(frame):
    """按方法把同一格的多位编码者或多轮采样收成一个值。"""
    records = {}
    order = []
    for (doc, var), g in frame.groupby(['doc_id', 'var_id'], sort=False):
        key = (doc, var)
        if key not in records:
            records[key] = {'manual': pd.NA, 'lexicon': pd.NA, 'llm': pd.NA,
                            'llm_stability': np.nan, 'n_manual': 0, 'n_llm': 0}
            order.append(key)
        rec = records[key]
        for method, gg in g.groupby('method', sort=False):
            vals = gg['value'].tolist()
            value, share = _majority(vals)
            rec[method] = value
            if method == 'manual':
                rec['n_manual'] = int(len([v for v in vals if not pd.isna(v)]))
            elif method == 'llm':
                rec['n_llm'] = int(len([v for v in vals if not pd.isna(v)]))
                rec['llm_stability'] = share
    return records, order


def _doc_order(frame):
    return list(dict.fromkeys(frame['doc_id'].tolist()))


def _var_order(frame, schema):
    if schema is not None:
        return _coerce_schema(schema)['var_id'].tolist()
    return list(dict.fromkeys(frame['var_id'].tolist()))


def to_matrix(long, method='consensus', schema=None, fill=None, coder=None):
    """长表转宽度矩阵。

    同一格有多位编码者或多轮采样时按多数决，平票留缺失。``fill`` 缺省
    保留缺失，不静默补零：补零会把「没判」写成「没提及」，指数随之下
    移且无法追溯。确实要补零时显式传 ``fill=0``，补了多少格记在
    ``attrs['filled']``。

    Parameters
    ----------
    long : DataFrame
        规范长表。
    method : {'consensus', 'manual', 'lexicon', 'llm'}
        consensus 走 :func:`consensus` 的三法合并，其余按单一方法取。
    schema : DataFrame or dict, optional
        给了就按变量表顺序排序列。
    fill : None, 0 or 'nan'
        None 保留缺失；0 补零并记录；'nan' 与 None 等价。
    coder : str, optional
        只看某位编码者，用于逐人复核。

    Returns
    -------
    pandas.DataFrame
        index 为 doc_id，columns 为 var_id，可空整数。
    """
    frame = make_long(long, schema=schema)
    if coder is not None:
        frame = frame[frame['coder'] == str(coder)]

    if str(method) == 'consensus':
        matrix = consensus(frame, schema=schema)['matrix']
    else:
        if method not in METHODS:
            raise ValueError("method 只接受 consensus 与 %s" % '、'.join(METHODS))
        sub = frame[frame['method'] == method]
        cells, order = _method_cells(sub)
        index = list(dict.fromkeys([d for d, _ in order]))
        columns = _var_order(frame, schema)
        data = {}
        for var in columns:
            data[var] = pd.array([cells.get((d, var), {}).get(method, pd.NA) for d in index],
                                 dtype='Int64')
        matrix = pd.DataFrame(data, index=pd.Index(index, name='doc_id'))

    matrix.attrs['filled'] = 0
    if fill in (0, 'zero'):
        n = int(matrix.isna().to_numpy().sum())
        matrix = matrix.fillna(0).astype('Int64')
        matrix.attrs['filled'] = n
    elif fill not in (None, 'nan'):
        raise ValueError("fill 只接受 None、0 或 'nan'，收到 %r" % (fill,))
    matrix.attrs['method'] = str(method)
    return matrix


def manual_sheet(schema, doc_ids, coders=('c1', 'c2')):
    """生成人工编码骨架，值留空，强制带证据列。

    先出骨架再填值，比让人自由建表少一类错误：格子数固定，漏格当场
    就能查出来，不会等到合并时才发现某一篇少了一维。
    """
    schema = _coerce_schema(schema)
    docs = [str(d) for d in doc_ids]
    coders = [str(c) for c in coders]
    if not docs:
        raise ValueError('doc_ids 为空')
    if not coders:
        raise ValueError('coders 为空')

    rows = []
    for doc in docs:
        for _, r in schema.iterrows():
            for coder in coders:
                rows.append({
                    'doc_id': doc,
                    'var_id': r['var_id'],
                    'dim_id': r['dim_id'],
                    'measure': 'mention',
                    'method': 'manual',
                    'coder': coder,
                    'run': 1,
                    'value': pd.NA,
                    'evidence': '',
                    'locator': '',
                    'confidence': np.nan,
                    'verified': pd.NA,
                    'n_hits': pd.NA,
                    'note': '',
                })
    return make_long(rows, schema=schema)


def manual_check(sheet, schema, expected_coders=2):
    """查人工表的值域、证据、重复与覆盖。

    值为1必须有证据句，这是整条链能复核的前提。允许0留空证据，因为
    「没提及」本来就没有句子可引。
    """
    schema = _coerce_schema(schema)
    frame = make_long(sheet, schema=schema)
    issues = []
    problems = []

    manual = frame[frame['method'] == 'manual']
    if manual.empty:
        return {'ok': False, 'issues': ['表里没有 manual 行'], 'problems': pd.DataFrame(),
                'n_cells': 0, 'n_filled': 0, 'coders': [], 'notes': []}

    dup = manual.duplicated(subset=['doc_id', 'var_id', 'coder'], keep=False)
    if dup.any():
        bad = manual.loc[dup, ['doc_id', 'var_id', 'coder']].drop_duplicates()
        issues.append('%d 个格子在同一位编码者下重复' % len(bad))
        problems.append(bad.assign(reason='重复格'))

    one_no_evidence = manual[(manual['value'] == 1).fillna(False)
                             & (manual['evidence'].str.strip() == '')]
    if len(one_no_evidence):
        issues.append('%d 个记为1的格子没有证据句' % len(one_no_evidence))
        problems.append(one_no_evidence[['doc_id', 'var_id', 'coder']].assign(reason='缺证据'))

    coders = sorted(manual['coder'].unique().tolist())
    if expected_coders and len(coders) < expected_coders:
        issues.append('只有 %d 位编码者，少于 %d 位' % (len(coders), expected_coders))

    per_coder = manual.groupby('coder')['value'].apply(lambda s: int(s.notna().sum()))
    if len(coders) > 1:
        med = float(per_coder.median())
        if med > 0:
            for coder in coders:
                n = int(per_coder.get(coder, 0))
                if n < 0.6 * med:
                    issues.append('编码者 %s 只填了 %d 格，明显少于其他编码者' % (coder, n))

    docs = manual['doc_id'].unique().tolist()
    full = set()
    for doc in docs:
        for var in schema['var_id']:
            full.add((doc, var))
    have = set(map(tuple, manual[manual['value'].notna()][['doc_id', 'var_id']].values.tolist()))
    blank = len(full - have)

    notes = []
    if blank:
        notes.append('还有 %d 个判定单元未填，占 %.1f%%'
                     % (blank, 100.0 * blank / max(len(full), 1)))

    prob = pd.concat(problems, ignore_index=True) if problems else pd.DataFrame(
        columns=['doc_id', 'var_id', 'coder', 'reason'])
    return {
        'ok': not issues,
        'issues': issues,
        'problems': prob,
        'n_cells': int(len(full) * len(coders)),
        'n_filled': int(manual['value'].notna().sum()),
        'coders': coders,
        'notes': notes,
        'docs': len(docs),
    }


def consensus(long, rule='majority', tie_break='manual', schema=None):
    """把三种方法合成一个矩阵，并留下每格的来源。

    Parameters
    ----------
    long : DataFrame
        规范长表。同一方法内多位编码者或多轮采样先按多数决收成一个值。
    rule : {'majority', 'manual_first', 'any_one', 'strict'}
        majority 按方法投票，平票看 tie_break；manual_first 有人工就用
        人工；any_one 任一方法记1即1；strict 全1才1、全0才0。
    tie_break : {'manual', 'nan'}
        平票时是否回退到人工。没有人工时只能留缺失进 pending。
    schema : DataFrame or dict, optional
        用于固定列顺序。

    Returns
    -------
    dict
        matrix 合并矩阵，provenance 逐格来源，pending 未决清单。
    """
    frame = make_long(long, schema=schema)
    if frame.empty:
        raise ValueError('长表为空')

    measures = sorted(frame['measure'].unique().tolist())
    if len(measures) > 1:
        raise ValueError('长表混了 %s 两种口径，先用 measure 过滤再合并' % '、'.join(measures))

    cells, order = _method_cells(frame)
    index = list(dict.fromkeys([d for d, _ in order]))
    columns = _var_order(frame, schema)
    var_count = len(columns)

    values = {(d, v): pd.NA for d in index for v in columns}
    prov = []
    pending = []

    for (doc, var), rec in cells.items():
        votes = {m: rec[m] for m in METHODS if not pd.isna(rec[m])}
        n_votes = len(votes)
        if n_votes == 0:
            values[(doc, var)] = pd.NA
            pending.append({'doc_id': doc, 'var_id': var, 'reason': '三法均无可用值'})
        else:
            ones = sum(1 for v in votes.values() if int(v) == 1)
            zeros = n_votes - ones
            source = 'majority'
            if rule == 'majority':
                if ones * 2 > n_votes:
                    value = 1
                elif zeros * 2 > n_votes:
                    value = 0
                else:
                    value = pd.NA
                    if tie_break == 'manual' and not pd.isna(rec['manual']):
                        value = int(rec['manual'])
                        source = 'manual_tiebreak'
                    else:
                        source = 'tie'
            elif rule == 'manual_first':
                if not pd.isna(rec['manual']):
                    value = int(rec['manual'])
                    source = 'manual'
                else:
                    value = 1 if ones * 2 > n_votes else (0 if zeros * 2 > n_votes else pd.NA)
                    source = 'majority' if not pd.isna(value) else 'tie'
            elif rule == 'any_one':
                value = 1 if ones else 0
                source = 'any_one'
            elif rule == 'strict':
                value = 1 if zeros == 0 else (0 if ones == 0 else pd.NA)
                source = 'strict' if not pd.isna(value) else 'tie'
            else:
                raise ValueError("rule 只接受 majority、manual_first、any_one、strict，收到 %r" % (rule,))

            values[(doc, var)] = value
            if pd.isna(value):
                pending.append({'doc_id': doc, 'var_id': var,
                                'reason': '平票且无人工可回退' if source == 'tie' else '未达多数'})
            prov.append({
                'doc_id': doc, 'var_id': var,
                'manual': rec['manual'], 'lexicon': rec['lexicon'], 'llm': rec['llm'],
                'llm_stability': rec['llm_stability'], 'n_votes': n_votes,
                'source': source,
            })

    matrix = pd.DataFrame({v: _int_array([values[(d, v)] for d in index]) for v in columns},
                          index=pd.Index(index, name='doc_id'))
    provenance = pd.DataFrame(prov).reindex(columns=[
        'doc_id', 'var_id', 'manual', 'lexicon', 'llm', 'llm_stability',
        'n_votes', 'source'])
    if len(provenance):
        for col in ('manual', 'lexicon', 'llm'):
            provenance[col] = _int_array(provenance[col].tolist())
        provenance['n_votes'] = provenance['n_votes'].astype(int)

    pending_frame = pd.DataFrame(pending, columns=['doc_id', 'var_id', 'reason'])
    matrix.attrs['pending'] = int(len(pending_frame))
    matrix.attrs['rule'] = rule
    matrix.attrs['measured'] = measures[0]
    matrix.attrs['schema_vars'] = var_count
    return {'matrix': matrix, 'provenance': provenance, 'pending': pending_frame}


def review_queue(long, schema=None, include_missing_manual=False,
                 stability_floor=0.8):
    """把需要人读原文的格子排成工作表。

    三类格子必须人工裁定：词典与LLM结论相反、LLM多轮采样不稳、LLM
    给的证据句回原文找不到。其余格子由机器定案并留痕，人工不必全量
    重判。排序先按触发条件个数，再按不稳定程度。

    Parameters
    ----------
    long : DataFrame
        规范长表。
    schema : DataFrame or dict, optional
        用于补维度名与固定排序。
    include_missing_manual : bool
        是否把「还没有人工结论」的格子一并列入。全量双人编码时不需要，
        只跑机器加抽样复核时需要。
    stability_floor : float
        LLM稳定率低于该值算不稳。

    Returns
    -------
    pandas.DataFrame
        doc_id、var_id、dim_id、reasons、priority 与三法取值。
    """
    frame = make_long(long, schema=schema)
    if frame.empty:
        return pd.DataFrame(columns=['doc_id', 'var_id', 'dim_id', 'reasons',
                                     'priority', 'manual', 'lexicon', 'llm',
                                     'llm_stability', 'n_llm', 'n_hits'])
    schema_frame = _coerce_schema(schema) if schema is not None else None
    dim_of = dict(zip(schema_frame['var_id'], schema_frame['dim_id'])) if schema_frame is not None else {}

    unverified = set()
    bad = frame[frame['verified'].astype('boolean').fillna(True) == False]  # noqa: E712
    for doc, var in bad[['doc_id', 'var_id']].values.tolist():
        unverified.add((doc, var))

    cells, order = _method_cells(frame)
    rows = []
    for (doc, var), rec in cells.items():
        reasons = []
        lex, llm = rec['lexicon'], rec['llm']
        if not pd.isna(lex) and not pd.isna(llm) and int(lex) != int(llm):
            reasons.append('词典与LLM相反')
        if not pd.isna(rec['llm_stability']) and rec['n_llm'] > 1 and rec['llm_stability'] < stability_floor:
            reasons.append('LLM不稳%.2f' % rec['llm_stability'])
        if (doc, var) in unverified:
            reasons.append('LLM证据未命中原文')
        if include_missing_manual and pd.isna(rec['manual']):
            reasons.append('缺人工')
        if not reasons:
            continue
        rows.append({
            'doc_id': doc,
            'var_id': var,
            'dim_id': dim_of.get(var, var.split(':')[0]),
            'reasons': '；'.join(reasons),
            'priority': len(reasons),
            'manual': rec['manual'],
            'lexicon': lex,
            'llm': llm,
            'llm_stability': rec['llm_stability'],
            'n_llm': rec['n_llm'],
        })

    if not rows:
        return pd.DataFrame(columns=['doc_id', 'var_id', 'dim_id', 'reasons',
                                     'priority', 'manual', 'lexicon', 'llm',
                                     'llm_stability', 'n_llm'])
    queue = pd.DataFrame(rows)
    for col in ('manual', 'lexicon', 'llm'):
        queue[col] = _int_array(queue[col].tolist())
    queue = queue.sort_values(['priority', 'llm_stability', 'doc_id', 'var_id'],
                              ascending=[False, True, True, True]).reset_index(drop=True)
    return queue