# -*- coding: utf-8 -*-
"""大模型内容分析编码：原始等级、逐字证据、原文回验与多轮稳定。

模型只输出 codebook 规定的原始测量值，不输出模糊隶属度。隶属度涉及
理论锚点与研究者判断，交给 calibrate 与 calibrate_frame；模型越权给
0 到 1 分数会把校准这一步悄悄吞掉。

证据句必须能在原文逐字找到，找不到就标 verified=False 并进复核队列，
不因为模型说得像原文就采信。零值与最低等级按无证据处理，避免逼模型
为否定判断编造引用。
"""

import inspect
import json
import re
import time

import numpy as np
import pandas as pd

from ._codebook import _coerce_codebook, var_range
from ._coding import (CODING_COLUMNS, _coerce_texts, _int_array, make_coding_long,
                      normalize_text, verify_evidence)

_JSON_FENCE = re.compile(r'```(?:json)?\s*(.*?)```', re.S)
_EVIDENCE_SEP = ' || '

SYSTEM_PROMPT = (
    '你是文本内容分析编码员。只依据给定文本与变量判据作判断，不补充原文没有的信息，'
    '不做评论。输出必须是JSON，不要加解释性前后缀。'
)


def _value_text(r):
    kind = r['kind']
    lo = int(r['min_value'])
    hi = None if pd.isna(r['max_value']) else int(r['max_value'])
    if kind == 'binary':
        return '二值，0为未出现，1为明确出现'
    if kind == 'ordinal':
        return '有序等级，整数 %d 到 %d' % (lo, hi)
    return '出现次数，整数不小于 %d%s' % (lo, '' if hi is None else '，不超过 %d' % hi)


def _variable_section(book):
    blocks = []
    for _, r in book.iterrows():
        lines = ['%s：%s' % (r['var_id'], r['var_name'])]
        lines.append('角色：%s' % ('条件' if r['role'] == 'condition' else '结果'))
        lines.append('测量类型与取值：%s' % _value_text(r))
        lines.append('定义：%s' % r['definition'])
        if r['rubric']:
            parts = []
            for k in sorted(r['rubric']):
                parts.append('%s=%s' % (k, r['rubric'][k]))
            lines.append('等级判据：%s' % '；'.join(parts))
        if r['terms']:
            lines.append('典型表述：%s' % '、'.join(r['terms']))
        if r['excludes']:
            lines.append('不算：%s' % '、'.join(r['excludes']))
        if r['example_high']:
            lines.append('高例或正例：%s' % r['example_high'])
        if r['example_low']:
            lines.append('低例或反例：%s' % r['example_low'])
        if r['notes']:
            lines.append('备注：%s' % r['notes'])
        blocks.append('\n'.join(lines))
    return '\n\n'.join(blocks)


def build_coding_prompt(text, book, max_chars=8000):
    """拼内容分析编码提示，固定四段：任务、判据、证据规则、输出格式。"""
    book = _coerce_codebook(book)
    body = normalize_text(text)
    truncated = len(body) > int(max_chars)
    if truncated:
        body = body[:int(max_chars)]
    task = ('任务：只依据下面文本，对每个变量给出原始测量值。'
            '不要输出0到1的模糊隶属度，不要做变量校准。'
            '每一个变量都必须给出值，不得漏项。')
    if truncated:
        task += '\n注意：原文超过%d字，只提供前%d字，未看到的部分不要猜测。' % (int(max_chars), int(max_chars))
    evidence_rule = ('证据规则：原始值大于0时必须摘录原文证据句，逐字来自文本，不得改写、不得拼接，'
                     '多条证据用数组给出。原始值等于0时证据通常留空数组；如果原文有明确否定表述，'
                     '可以摘录逐字证据，但不得编造句子。'
                     '计数变量只统计文本中明确出现且可定位的次数，并给出至少一条证据；'
                     '有序变量必须严格按等级判据选一个整数。')
    fmt = ('输出格式：{"items":[{"var_id":"变量编号","raw_value":0,"evidence":["原文证据句"],'
           '"confidence":0.8,"note":""}]}。'
           'var_id 必须与下面编号逐字一致，raw_value 必须是整数，confidence 在0到1之间。')
    user = '\n\n'.join([
        '【任务】\n' + task,
        '【判据】\n' + _variable_section(book),
        '【证据规则】\n' + evidence_rule,
        '【输出】\n' + fmt,
        '【文本】\n' + body,
    ])
    return [{'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': user}]


def _slice_between(text, a, b):
    i, j = text.find(a), text.rfind(b)
    return text[i:j + 1] if 0 <= i < j else ''


def _first_json(text):
    for candidate in (text.strip(), _slice_between(text, '[', ']'), _slice_between(text, '{', '}')):
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
    return None


def parse_coding_output(content):
    """从模型回复中解析条目，容忍代码围栏、裸数组与前后废话。"""
    if isinstance(content, (list, dict)):
        data = content
    else:
        text = str(content or '')
        m = _JSON_FENCE.search(text)
        if m:
            text = m.group(1)
        data = _first_json(text)
        if data is None:
            start = text.find('{')
            while start >= 0 and data is None:
                depth = 0
                for i in range(start, len(text)):
                    if text[i] == '{':
                        depth += 1
                    elif text[i] == '}':
                        depth -= 1
                        if depth == 0:
                            try:
                                data = json.loads(text[start:i + 1])
                            except json.JSONDecodeError:
                                data = None
                            break
                start = text.find('{', start + 1)
        if data is None:
            return []

    if isinstance(data, dict):
        items = data.get('items')
        if items is None:
            for key in ('results', 'data', 'annotations'):
                if isinstance(data.get(key), list):
                    items = data[key]
                    break
        if items is None and 'var_id' in data:
            items = [data]
        data = items
    if not isinstance(data, list):
        return []
    return [d for d in data if isinstance(d, dict)]


def _evidence_list(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        out = [str(v).strip() for v in value if str(v).strip()]
        return out
    text = str(value).strip()
    if not text:
        return []
    if _EVIDENCE_SEP in text:
        return [x.strip() for x in text.split(_EVIDENCE_SEP) if x.strip()]
    return [text]


def validate_coding_items(items, book, strict=True):
    """校验模型条目：编号、原始值范围、证据、置信度与重复项。"""
    book = _coerce_codebook(book)
    known = book['var_id'].tolist()
    known_set = set(known)
    clean = {}
    invalid = []
    for it in items:
        var = str(it.get('var_id') or it.get('id') or '').strip()
        if var not in known_set:
            invalid.append({'var_id': var, 'reason': '编号不在变量表内', 'raw': it})
            continue
        if var in clean:
            invalid.append({'var_id': var, 'reason': '同一编号重复返回', 'raw': it})
            continue
        v = it.get('raw_value', it.get('value'))
        if isinstance(v, (bool, np.bool_)):
            invalid.append({'var_id': var, 'reason': '值不是整数', 'raw': it})
            continue
        if isinstance(v, str):
            v = v.strip()
        try:
            fv = float(v)
        except (TypeError, ValueError):
            invalid.append({'var_id': var, 'reason': '值不是整数', 'raw': it})
            continue
        if not np.isfinite(fv) or not float(fv).is_integer():
            invalid.append({'var_id': var, 'reason': '值不是整数', 'raw': it})
            continue
        iv = int(fv)
        lo, hi = var_range(book, var)
        if iv < lo or (hi is not None and iv > hi):
            invalid.append({'var_id': var, 'reason': '值%d超出范围%d到%s'
                            % (iv, lo, '不限' if hi is None else hi), 'raw': it})
            continue
        ev = _evidence_list(it.get('evidence'))
        if iv > 0 and not ev:
            invalid.append({'var_id': var, 'reason': '正值没有证据句', 'raw': it})
            continue
        conf = it.get('confidence')
        if conf is None or str(conf).strip() == '':
            conf_f = np.nan
        elif isinstance(conf, (bool, np.bool_)):
            invalid.append({'var_id': var, 'reason': '置信度不是数值', 'raw': it})
            continue
        else:
            try:
                conf_f = float(conf)
            except (TypeError, ValueError):
                invalid.append({'var_id': var, 'reason': '置信度不是数值', 'raw': it})
                continue
            if not np.isfinite(conf_f) or conf_f < 0.0 or conf_f > 1.0:
                invalid.append({'var_id': var, 'reason': '置信度不在0到1之间', 'raw': it})
                continue
        clean[var] = {
            'raw_value': iv,
            'evidence': ev,
            'confidence': conf_f,
            'note': str(it.get('note') or '').strip(),
        }
    missing = [v for v in known if v not in clean]
    if strict and (invalid or missing):
        raise ValueError('模型编码有 %d 条不合格，缺 %d 个变量：%s'
                         % (len(invalid), len(missing),
                            '；'.join(['%s %s' % (d['var_id'], d['reason']) for d in invalid[:6]]
                                      + ['缺 %s' % v for v in missing[:6]])))
    return {'clean': clean, 'invalid': invalid, 'missing': missing}


def _call(backend, messages, temperature, json_mode):
    try:
        sig = inspect.signature(backend)
    except (TypeError, ValueError):
        sig = None
    if sig is not None:
        params = sig.parameters
        var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        kwargs = {}
        if var_kw or 'temperature' in params:
            kwargs['temperature'] = temperature
        if var_kw or 'json_mode' in params:
            kwargs['json_mode'] = json_mode
        return backend(messages, **kwargs)
    try:
        return backend(messages, temperature=temperature, json_mode=json_mode)
    except TypeError:
        return backend(messages)


def llm_code(texts, book, backend, case_ids=None, runs=1, temperature=0.0,
             max_chars=8000, json_mode=True, strict=False, verify=True,
             sleep=0.0, coder='llm'):
    """逐案例逐轮调用 backend，产出原始量表上的编码长表。

    Parameters
    ----------
    texts : list of str or dict
        文本序列或 ``{case_id: 文本}``。
    book : DataFrame
        codebook 返回的变量体系。
    backend : callable
        ``backend(messages, temperature=..., json_mode=...)`` 返回模型回复
        字符串或结构化对象。包内不发网络请求，凭据与模型选择由调用者负责。
    case_ids : list, optional
        与 texts 对齐的案例编号。
    runs : int
        同一案例重复采样轮数，大于1才能测稳定率。
    temperature : float
        采样温度。主分析建议0，稳定性压力测试可另设非零温度。
    max_chars : int
        单篇送入模型的字符上限。
    json_mode : bool
        透传给 backend。
    strict : bool
        有不合格条目或缺失变量时是否抛错。
    verify : bool
        是否做证据回原文校验。
    sleep : float
        每次调用后的等待秒数。
    coder : str
        写入 coder 列的名称，方便区分模型版本。

    Returns
    -------
    dict
        long、invalid、missing、summary、raw。
    """
    book = _coerce_codebook(book)
    if not callable(backend):
        raise TypeError('backend 需要可调用对象，收到 %r' % type(backend).__name__)
    if isinstance(runs, (bool, np.bool_)):
        raise ValueError('runs 必须是正整数')
    try:
        fr = float(runs)
    except (TypeError, ValueError):
        raise ValueError('runs 必须是正整数，收到 %r' % (runs,))
    if not np.isfinite(fr) or not fr.is_integer() or int(fr) < 1:
        raise ValueError('runs 必须是正整数，收到 %r' % (runs,))
    runs = int(fr)
    if isinstance(max_chars, (bool, np.bool_)):
        raise ValueError('max_chars 必须是正整数')
    try:
        mc = float(max_chars)
    except (TypeError, ValueError):
        raise ValueError('max_chars 必须是正整数，收到 %r' % (max_chars,))
    if not np.isfinite(mc) or not mc.is_integer() or int(mc) < 1:
        raise ValueError('max_chars 必须是正整数，收到 %r' % (max_chars,))
    max_chars = int(mc)
    if sleep is not None:
        try:
            sleep = float(sleep)
        except (TypeError, ValueError):
            raise ValueError('sleep 必须是非负数，收到 %r' % (sleep,))
        if not np.isfinite(sleep) or sleep < 0:
            raise ValueError('sleep 必须是非负数，收到 %r' % (sleep,))
    coder = str(coder).strip() if coder is not None else ''
    if not coder:
        raise ValueError('coder 不能为空')
    pairs = _coerce_texts(texts, case_ids=case_ids)

    rows = []
    invalid_rows = []
    missing_rows = []
    raw_rows = []
    summary = []
    var_ids = book['var_id'].tolist()
    role_of = dict(zip(book['var_id'], book['role']))
    n_vars = len(var_ids)

    for case, text in pairs:
        n_clean = 0
        n_bad = 0
        n_missing = 0
        n_unverified = 0
        body = normalize_text(text)
        for run in range(1, runs + 1):
            messages = build_coding_prompt(text, book, max_chars=max_chars)
            reply = _call(backend, messages, temperature, json_mode)
            if sleep:
                time.sleep(sleep)
            items = parse_coding_output(reply)
            res = validate_coding_items(items, book, strict=strict)
            raw_rows.append({'case_id': case, 'run': run,
                             'content': reply if isinstance(reply, str)
                             else json.dumps(reply, ensure_ascii=False, default=str)[:8000]})
            for var, rec in res['clean'].items():
                evs = rec['evidence']
                if verify and evs:
                    oks = [verify_evidence(body, e) for e in evs]
                    ok = all(x is True for x in oks)
                else:
                    ok = True
                if not ok:
                    n_unverified += 1
                note = rec['note']
                if not ok:
                    note = (note + '；证据未在原文找到').strip('；')
                rows.append({
                    'case_id': case,
                    'var_id': var,
                    'role': role_of[var],
                    'method': 'llm',
                    'coder': coder,
                    'run': run,
                    'raw_value': rec['raw_value'],
                    'evidence': _EVIDENCE_SEP.join(evs),
                    'locator': '',
                    'verified': bool(ok),
                    'confidence': rec['confidence'],
                    'note': note,
                })
                n_clean += 1
            for d in res['invalid']:
                n_bad += 1
                invalid_rows.append({'case_id': case, 'run': run, 'var_id': d['var_id'],
                                     'reason': d['reason'],
                                     'raw': json.dumps(d['raw'], ensure_ascii=False)[:1000]})
            for var in res['missing']:
                n_missing += 1
                missing_rows.append({'case_id': case, 'run': run, 'var_id': var})
        summary.append({'case_id': case, 'runs': runs, 'n_expected': n_vars * runs,
                        'n_clean': n_clean, 'n_invalid': n_bad,
                        'n_missing': n_missing, 'n_unverified': n_unverified})

    if rows:
        long = make_coding_long(rows, book)
    else:
        long = make_coding_long([], book)
    return {
        'long': long,
        'invalid': pd.DataFrame(invalid_rows, columns=['case_id', 'run', 'var_id', 'reason', 'raw']),
        'missing': pd.DataFrame(missing_rows, columns=['case_id', 'run', 'var_id']),
        'summary': pd.DataFrame(summary, columns=['case_id', 'runs', 'n_expected', 'n_clean',
                                                  'n_invalid', 'n_missing', 'n_unverified']),
        'raw': pd.DataFrame(raw_rows, columns=['case_id', 'run', 'content']),
    }


def llm_coding_stability(long, book=None):
    """按案例乘变量算多轮一致率与等级离散度。"""
    frame = pd.DataFrame(long)
    if frame.empty:
        return {'table': pd.DataFrame(), 'by_var': pd.DataFrame(), 'overall': np.nan,
                'n_cells': 0, 'n_tested': 0, 'n_unstable': 0,
                'notes': ['没有LLM编码结果']}
    if book is not None:
        frame = make_coding_long(frame, book)
    elif not {'case_id', 'var_id', 'method', 'raw_value'} <= set(frame.columns):
        raise ValueError('需要带 case_id、var_id、method、raw_value 的规范长表，或传 book')
    frame = frame[frame['method'] == 'llm']
    if frame.empty:
        return {'table': pd.DataFrame(), 'by_var': pd.DataFrame(), 'overall': np.nan,
                'n_cells': 0, 'n_tested': 0, 'n_unstable': 0,
                'notes': ['没有LLM编码结果']}

    rows = []
    for (case, var), g in frame.groupby(['case_id', 'var_id'], sort=False):
        vals = [int(v) for v in g['raw_value'].dropna().tolist()]
        n_rows = int(len(g))
        n_vals = len(vals)
        if 'run' in g.columns:
            tested = int(g['run'].dropna().nunique()) > 1
        else:
            tested = n_rows > 1
        if vals:
            counts = pd.Series(vals).value_counts()
            top = int(counts.iloc[0])
            share = top / float(n_vals)
            majority = int(counts.index[0]) if top * 2 > n_vals else pd.NA
            distinct = int(len(counts))
            spread = int(max(vals) - min(vals))
            delta = (float(np.mean([abs(v - int(counts.index[0])) for v in vals]))
                     if not pd.isna(majority) else np.nan)
        else:
            top, share, majority, distinct, spread, delta = 0, np.nan, pd.NA, 0, pd.NA, np.nan
        stable = bool(tested and n_vals == n_rows and distinct == 1)
        rows.append({
            'case_id': case, 'var_id': var, 'n_rows': n_rows, 'n_values': n_vals,
            'majority': majority, 'share': share, 'n_distinct': distinct,
            'spread': spread, 'mean_abs_delta': delta,
            'tested': tested, 'stable': stable,
            'unstable': bool(tested and not stable),
        })
    table = pd.DataFrame(rows)
    tested = table[table['tested']]
    overall = float(tested['share'].mean()) if len(tested) else np.nan
    by_var = (table.groupby('var_id')
              .agg(n_cells=('stable', 'size'), n_tested=('tested', 'sum'),
                   n_unstable=('unstable', 'sum'),
                   mean_share=('share', 'mean'))
              .reset_index())
    notes = []
    if not len(tested):
        notes.append('每格只有一轮，未测稳定率')
    elif overall < 0.8:
        notes.append('整体多轮一致率低于0.8，需扩大复核或调整判据')
    return {'table': table, 'by_var': by_var, 'overall': overall,
            'n_cells': int(len(table)), 'n_tested': int(len(tested)),
            'n_unstable': int(table['unstable'].sum()),
            'notes': notes}