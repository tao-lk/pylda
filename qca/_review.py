# -*- coding: utf-8 -*-
"""编码复核：人工信度、机器对照与复核队列。

这里不把三种方法合成为一个分数。人工内部按变量报有序信度，机器对
参照只报一致性与误差方向，分歧格、证据未回验格和多轮不稳格统一
进入复核队列。下游取哪套原始值由研究者按复核结果定，不由函数投票
决定。
"""

import numpy as np
import pandas as pd

from ..pmc import alpha as _krippendorff_alpha
from ._codebook import _coerce_codebook
from ._coding import (ADJUDICATOR_CODERS, METHODS, make_coding_long,
                      to_raw_matrix)
from ._llm_coding import llm_coding_stability


def _alpha_level(kind):
    return 'interval' if kind == 'count' else 'ordinal'


def _value_or_na(v):
    if v is None:
        return pd.NA
    try:
        if pd.isna(v):
            return pd.NA
    except (TypeError, ValueError):
        pass
    return int(v)


def _binary_metrics(ref, pred):
    tp = int(np.sum((ref == 1) & (pred == 1)))
    fp = int(np.sum((ref == 0) & (pred == 1)))
    fn = int(np.sum((ref == 1) & (pred == 0)))
    tn = int(np.sum((ref == 0) & (pred == 0)))
    precision = tp / float(tp + fp) if (tp + fp) else np.nan
    recall = tp / float(tp + fn) if (tp + fn) else np.nan
    f1 = (2 * precision * recall / (precision + recall)
          if np.isfinite(precision) and np.isfinite(recall) and (precision + recall) > 0
          else np.nan)
    return precision, recall, f1, tp, fp, fn, tn


def coding_review(long, book, reference='manual', reference_coder=None,
                  machines=('lexicon', 'llm'), human_coders=None,
                  expected_coders=2, llm_min_share=1.0, min_confidence=None,
                  min_alpha=0.667):
    """汇总三法编码的覆盖、信度、机器对照与必看复核格。

    Parameters
    ----------
    long : DataFrame
        编码长表。
    book : DataFrame
        codebook 返回的变量体系。
    reference : str
        参照方法，默认人工编码。
    reference_coder : str, optional
        指定某位人工编码者作参照。缺省用 final 等裁决值覆盖，其余格用
        独立编码者多数决，平票留缺失。
    machines : tuple of str
        要与参照对照的方法。
    human_coders : list, optional
        计算人工信度的编码者列表。缺省排除 final 等裁决者。
    expected_coders : int
        期望的人工独立编码者人数，只用于提示。
    llm_min_share : float
        多轮多数值占比低于此值记入复核。
    min_confidence : float, optional
        模型置信度低于此值记入复核。缺省不按置信度筛。
    min_alpha : float
        人工信度提示阈值，只写进 notes，不改变结果。

    Returns
    -------
    dict
        long 规范长表，coverage 覆盖率，alpha 人工逐变量信度，alpha_notes，
        compare 机器对参照一致性，confusion 混淆明细，stability 模型多轮
        稳定性，review 复核队列，notes 文字提示。
    """
    book = _coerce_codebook(book)
    if reference not in METHODS:
        raise ValueError("reference 只接受 manual、lexicon、llm，收到 %r" % (reference,))
    if isinstance(machines, str):
        machines = (machines,)
    else:
        machines = tuple(machines)
    bad_machines = [m for m in machines if m not in METHODS]
    if bad_machines:
        raise ValueError("machines 只接受 manual、lexicon、llm，收到 %r" % (bad_machines,))
    if not np.isfinite(float(llm_min_share)) or not 0.0 <= float(llm_min_share) <= 1.0:
        raise ValueError('llm_min_share 必须在0到1之间，收到 %r' % (llm_min_share,))
    if min_confidence is not None and (not np.isfinite(float(min_confidence))
                                       or not 0.0 <= float(min_confidence) <= 1.0):
        raise ValueError('min_confidence 必须在0到1之间，收到 %r' % (min_confidence,))
    frame = make_coding_long(long, book)
    present = [m for m in METHODS if (frame['method'] == m).any()]
    cases = list(dict.fromkeys(frame['case_id'].tolist()))
    var_ids = book['var_id'].tolist()
    kind_of = dict(zip(book['var_id'], book['kind']))
    name_of = dict(zip(book['var_id'], book['var_name']))
    role_of = dict(zip(book['var_id'], book['role']))

    coverage_rows = []
    for method in present:
        for vid in var_ids:
            sub = frame[(frame['method'] == method) & (frame['var_id'] == vid)]
            coded = sub.dropna(subset=['raw_value'])
            n_coded = len(set(coded['case_id'].tolist()))
            coverage_rows.append({
                'method': method,
                'var_id': vid,
                'var_name': name_of[vid],
                'n_cases': len(cases),
                'n_rows': int(len(sub)),
                'n_coded': int(n_coded),
                'n_missing': int(len(cases) - n_coded),
                'coverage': n_coded / float(len(cases)) if cases else np.nan,
            })
    coverage = pd.DataFrame(coverage_rows, columns=['method', 'var_id', 'var_name',
                                                    'n_cases', 'n_rows', 'n_coded',
                                                    'n_missing', 'coverage'])

    notes = []
    ref_frame = frame[frame['method'] == reference]
    if reference == 'manual':
        all_manual_coders = list(dict.fromkeys(ref_frame['coder'].tolist()))
        if human_coders is None:
            use_humans = [c for c in all_manual_coders if c not in ADJUDICATOR_CODERS]
        else:
            use_humans = [str(c) for c in human_coders]
        missing_coders = [c for c in use_humans if c not in all_manual_coders]
        if missing_coders:
            notes.append('人工表里找不到这些编码者：%s' % '、'.join(missing_coders))
            use_humans = [c for c in use_humans if c in all_manual_coders]
        if expected_coders is not None and len(use_humans) < int(expected_coders):
            notes.append('独立人工编码者只有%d位，少于期望的%d位'
                         % (len(use_humans), int(expected_coders)))
    else:
        use_humans = []
        notes.append('参照方法不是人工编码，不计算人工内部信度')

    alpha_rows = []
    if len(use_humans) >= 2:
        sub_manual = ref_frame[ref_frame['coder'].isin(use_humans)]
        for vid in var_ids:
            sub = sub_manual[sub_manual['var_id'] == vid]
            if sub.empty:
                continue
            res = _krippendorff_alpha(sub, level=_alpha_level(kind_of[vid]),
                                      items='case_id', coders='coder', value='raw_value')
            alpha_rows.append({
                'var_id': vid,
                'var_name': name_of[vid],
                'level': _alpha_level(kind_of[vid]),
                'n_units': res['n_units'],
                'n_coders': int(sub['coder'].nunique()),
                'n_values': res['n_values'],
                'alpha': res['alpha'],
                'notes': '；'.join(res['notes']),
            })
            if np.isfinite(res['alpha']) and res['alpha'] < float(min_alpha):
                notes.append('%s 的人工信度 %.3f 低于 %.3f，需回看编码方案'
                             % (vid, res['alpha'], float(min_alpha)))
    elif reference == 'manual' and not ref_frame.empty:
        notes.append('独立人工编码者少于两位，无法计算人工内部信度')

    alpha = pd.DataFrame(alpha_rows, columns=['var_id', 'var_name', 'level', 'n_units',
                                              'n_coders', 'n_values', 'alpha', 'notes'])

    has_ref = (reference in present) and bool(ref_frame['raw_value'].notna().any())
    if reference_coder is not None:
        rc = str(reference_coder)
        if reference == 'manual' and rc not in set(ref_frame['coder']):
            notes.append('参照表里找不到编码者 %s' % rc)
        elif reference != 'manual' and rc != reference:
            notes.append('reference_coder=%s 只对人工编码生效，参照方法为 %s 时忽略' % (rc, reference))
    ref_matrix = to_raw_matrix(frame, book, method=reference, coder=reference_coder,
                               case_ids=cases)
    if ref_matrix.attrs.get('ties'):
        notes.append('参照表有%d个格子多数决平票，已留缺失并进入复核队列'
                     % len(ref_matrix.attrs['ties']))

    machine_matrices = {}
    for m in machines:
        if m not in METHODS or m == reference:
            continue
        if m in present:
            machine_matrices[m] = to_raw_matrix(frame, book, method=m, case_ids=cases)

    compare_rows = []
    confusion_rows = []
    for machine, mat in machine_matrices.items():
        for vid in var_ids:
            ref_col = ref_matrix[vid] if vid in ref_matrix.columns else pd.Series(dtype='Int64')
            mach_col = mat[vid]
            ref_arr = ref_col.to_numpy(dtype=float, na_value=np.nan)
            mach_arr = mach_col.to_numpy(dtype=float, na_value=np.nan)
            mask = np.isfinite(ref_arr) & np.isfinite(mach_arr)
            n_pair = int(mask.sum())
            row = {'machine': machine, 'var_id': vid, 'var_name': name_of[vid],
                   'kind': kind_of[vid], 'n_ref': int(np.isfinite(ref_arr).sum()),
                   'n_machine': int(np.isfinite(mach_arr).sum()), 'n_pair': n_pair,
                   'exact': np.nan, 'within1': np.nan, 'mae': np.nan, 'bias': np.nan,
                   'agreement_alpha': np.nan, 'alpha_note': '',
                   'precision': np.nan, 'recall': np.nan, 'f1': np.nan}
            if n_pair:
                r = np.rint(ref_arr[mask]).astype(int)
                p = np.rint(mach_arr[mask]).astype(int)
                diff = p - r
                row['exact'] = float(np.mean(diff == 0))
                row['mae'] = float(np.mean(np.abs(diff)))
                row['bias'] = float(np.mean(diff))
                row['within1'] = float(np.mean(np.abs(diff) <= 1)) if kind_of[vid] != 'count' else np.nan
                if kind_of[vid] == 'binary':
                    prec, rec, f1, _, _, _, _ = _binary_metrics(r, p)
                    row.update({'precision': prec, 'recall': rec, 'f1': f1})
                paired = pd.DataFrame({
                    'case_id': [str(i) for i in range(n_pair)] * 2,
                    'coder': ['ref'] * n_pair + [machine] * n_pair,
                    'raw_value': list(r) + list(p),
                })
                a = _krippendorff_alpha(paired, level=_alpha_level(kind_of[vid]),
                                        items='case_id', coders='coder', value='raw_value')
                row['agreement_alpha'] = a['alpha']
                row['alpha_note'] = '；'.join(a['notes'])
                conf = pd.DataFrame({'reference': r, 'machine': p})
                for (rv, mv), g in conf.groupby(['reference', 'machine'], sort=True):
                    confusion_rows.append({'machine': machine, 'var_id': vid,
                                           'reference': int(rv), 'machine_value': int(mv),
                                           'n': int(len(g))})
            compare_rows.append(row)
    compare = pd.DataFrame(compare_rows, columns=[
        'machine', 'var_id', 'var_name', 'kind', 'n_ref', 'n_machine', 'n_pair',
        'exact', 'within1', 'mae', 'bias', 'agreement_alpha', 'alpha_note',
        'precision', 'recall', 'f1'])
    confusion = pd.DataFrame(confusion_rows, columns=['machine', 'var_id', 'reference',
                                                      'machine_value', 'n'])

    llm_long = frame[frame['method'] == 'llm']
    if len(llm_long):
        stability = llm_coding_stability(llm_long, book=book)
        notes.extend(stability.get('notes', []))
    else:
        stability = {'table': pd.DataFrame(), 'by_var': pd.DataFrame(), 'overall': np.nan,
                     'n_cells': 0, 'n_tested': 0, 'n_unstable': 0, 'notes': []}

    review_rows = []
    present_set = set(present)
    lex_matrix = machine_matrices.get('lexicon')
    llm_matrix = machine_matrices.get('llm')
    high_reasons = {'人工编码不一致', '人工编码缺失', '人工参照缺失',
                    '参照编码缺失', 'LLM证据未校验', 'LLM多轮不一致', 'LLM多数决平票'}

    for case in cases:
        for vid in var_ids:
            reasons = []
            manual_vals = []
            manual_ev = ''
            if reference == 'manual' and use_humans:
                ms = ref_frame[(ref_frame['case_id'] == case) & (ref_frame['var_id'] == vid)]
                for coder in use_humans:
                    sub = ms[ms['coder'] == coder]
                    if sub.empty or sub['raw_value'].dropna().empty:
                        if '人工编码缺失' not in reasons:
                            reasons.append('人工编码缺失')
                    else:
                        manual_vals.append('%s=%d' % (coder, int(sub['raw_value'].dropna().iloc[0])))
                        if not manual_ev and str(sub['evidence'].iloc[0] or '').strip():
                            manual_ev = str(sub['evidence'].iloc[0]).strip()
                distinct_h = {v.split('=')[1] for v in manual_vals}
                if len(manual_vals) > 1 and len(distinct_h) > 1:
                    reasons.append('人工编码不一致')

            refv = _value_or_na(ref_matrix.loc[case, vid]) if case in ref_matrix.index else pd.NA
            if has_ref and pd.isna(refv):
                reasons.append('人工参照缺失' if reference == 'manual' else '参照编码缺失')

            lexv = pd.NA
            if lex_matrix is not None and case in lex_matrix.index:
                lexv = _value_or_na(lex_matrix.loc[case, vid])
                if pd.isna(lexv):
                    reasons.append('词典缺失')
                elif not pd.isna(refv) and int(lexv) != int(refv):
                    reasons.append(('人工与词典不一致' if reference == 'manual' else '参照与词典不一致'))

            llmv = pd.NA
            llm_vals = []
            llm_ev = ''
            llm_share = np.nan
            if 'llm' in present_set:
                ls = llm_long[(llm_long['case_id'] == case) & (llm_long['var_id'] == vid)]
                vals = [int(v) for v in ls['raw_value'].dropna().tolist()]
                llm_vals = vals
                if ls.empty or not vals:
                    reasons.append('LLM缺失')
                else:
                    if not llm_ev:
                        evs = [str(x).strip() for x in ls['evidence'].tolist() if str(x).strip()]
                        llm_ev = evs[0] if evs else ''
                    counts = pd.Series(vals).value_counts()
                    if len(counts) > 1:
                        reasons.append('LLM多轮不一致')
                    top = int(counts.iloc[0])
                    llm_share = top / float(len(vals))
                    if llm_share < float(llm_min_share) and 'LLM多轮不一致' not in reasons:
                        reasons.append('LLM稳定率低')
                    if 'verified' in ls.columns and (ls['verified'] == False).any():
                        reasons.append('LLM证据未校验')
                    if min_confidence is not None and 'confidence' in ls.columns:
                        confs = pd.to_numeric(ls['confidence'], errors='coerce').dropna()
                        if len(confs) and float(confs.min()) < float(min_confidence):
                            reasons.append('LLM置信度低')
                    if llm_matrix is not None and case in llm_matrix.index:
                        llmv = _value_or_na(llm_matrix.loc[case, vid])
                    if pd.isna(llmv) and len(counts) > 1:
                        reasons.append('LLM多数决平票')
                    if not pd.isna(refv) and not pd.isna(llmv) and int(llmv) != int(refv):
                        reasons.append(('人工与LLM不一致' if reference == 'manual' else '参照与LLM不一致'))
                    if not pd.isna(lexv) and not pd.isna(llmv) and int(llmv) != int(lexv):
                        reasons.append('词典与LLM不一致')

            if reasons:
                ordered = list(dict.fromkeys(reasons))
                priority = 'high' if any(x in high_reasons for x in ordered) else 'medium'
                review_rows.append({
                    'case_id': case, 'var_id': vid, 'role': role_of[vid],
                    'reference': refv, 'lexicon': lexv, 'llm': llmv,
                    'manual_values': '；'.join(manual_vals), 'llm_values': ','.join(str(v) for v in llm_vals),
                    'llm_share': llm_share, 'manual_evidence': manual_ev,
                    'llm_evidence': llm_ev, 'reasons': '；'.join(ordered),
                    'priority': priority,
                })

    review = pd.DataFrame(review_rows, columns=[
        'case_id', 'var_id', 'role', 'reference', 'lexicon', 'llm',
        'manual_values', 'llm_values', 'llm_share', 'manual_evidence',
        'llm_evidence', 'reasons', 'priority'])

    if not has_ref and reference == 'manual':
        notes.append('没有可用的参照编码，未做人工与机器对照')
    for m in machines:
        if m in METHODS and m != reference and m not in present:
            notes.append('长表里没有 %s 编码结果' % m)
    if not len(present):
        notes.append('长表没有编码记录')

    return {
        'long': frame,
        'coverage': coverage,
        'alpha': alpha,
        'alpha_notes': notes,
        'compare': compare,
        'confusion': confusion,
        'stability': stability,
        'review': review,
        'notes': notes,
    }