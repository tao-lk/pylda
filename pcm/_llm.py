# -*- coding: utf-8 -*-
"""LLM编码：提示四段式、结构化输出、证据回原文校验、多轮稳定性。

这一层不内置任何网络调用，只接受调用者给的 backend 可调用对象。这样
凭据不进库，模型可替换，测试可离线跑桩函数。

最要紧的一条是证据回原文校验。模型给出的证据句如果在原文里找不到，
这一格就不算数，无论它判的是1还是0。没有这道闸，LLM的产出只是听起
来合理的说法，无法复核，也无法写进论文的方法节。

零值不要求证据句：判「没提及」本来就没有句子可引，硬要它编一句出来
反而是在奖励幻觉。
"""

import json
import re
import time

import numpy as np
import pandas as pd

from ._lexicon import normalize
from ._schema import _coerce_schema

_JSON_FENCE = re.compile(r'```(?:json)?\s*(.*?)```', re.S)
_TRUE = {1, '1', True, 'true', 'True', '是', '有'}
_FALSE = {0, '0', False, 'false', 'False', '否', '无'}

SYSTEM_PROMPT = (
    '你是政策文本编码员。只做判定，不做评论，不补充原文没有的信息。'
    '输出必须是JSON，不要加解释性前后缀。'
)


def _items_section(schema, measure):
    lines = []
    for _, r in schema.iterrows():
        parts = ['%s %s：%s' % (r['var_id'], r['var_name'], r['definition'])]
        if r['terms']:
            parts.append('典型表述：%s' % '、'.join(r['terms']))
        if r['excludes']:
            parts.append('不算：%s' % '、'.join(r['excludes']))
        if r['example_yes']:
            parts.append('正例：%s' % r['example_yes'])
        if r['example_no']:
            parts.append('反例：%s' % r['example_no'])
        lines.append('\n'.join(parts))
    head = ('判定口径：%s。' % ('文本是否明确提到该事项，提到记1，未提记0')
            if measure == 'mention'
            else '文本对该事项的立场，支持记1，反对或限制记0，未提记0')
    return head + '\n\n' + '\n\n'.join(lines)


def build_prompt(text, schema, measure='mention', max_chars=6000):
    """拼提示。四段固定：任务、判据、例子、输出格式。

    四段分开写不是为了好看。任务段定口径，判据段定边界，例子段压住
    模型自由发挥，输出段让解析稳定。缺任何一段，同一份文本换一次调用
    就会给出不同结论。

    Parameters
    ----------
    text : str
        单篇文本。超长按 ``max_chars`` 截断并在提示里说明截断位置。
    schema : DataFrame or dict
        变量表，其 definition、terms、excludes 与正反例直接进提示。
    measure : {'mention', 'stance'}
        判定口径。
    max_chars : int
        单篇字符上限。截断位置写进提示，让模型知道后半段没看到。

    Returns
    -------
    list of dict
        OpenAI风格 messages，可直接喂给兼容接口。
    """
    schema = _coerce_schema(schema)
    body = normalize(text)
    truncated = len(body) > max_chars
    if truncated:
        body = body[:max_chars]
    task = ('任务：逐条判断给定文本对下列每个二级变量应记1还是0。'
            '每条都要给出原文中的证据句，证据句必须逐字来自文本，不得改写、'
            '不得合并两句。判0时证据句留空。')
    if truncated:
        task += '\n注意：原文超过%d字，只提供前%d字，未出现的表述按未提及处理，并在note里注明可能截断。' % (max_chars, max_chars)
    fmt = ('输出格式：{"items":[{"var_id":"X1:1","value":1,"evidence":"原文句子",'
           '"confidence":0.8,"note":""}]}。'
           'var_id必须与下面给出的编号逐字一致，不要新增编号，不要漏项。')

    user = '\n\n'.join([
        '【任务】\n' + task,
        '【判据】\n' + _items_section(schema, measure),
        '【例子】\n正例是应当记1的表述，反例是看起来相关但应当记0的表述。'
        '碰到介于两者之间的，按典型表述是否出现、是否被排除项覆盖来判断。',
        '【输出】\n' + fmt,
        '【文本】\n' + body,
    ])
    return [{'role': 'system', 'content': SYSTEM_PROMPT},
            {'role': 'user', 'content': user}]


def _slice_between(text, open_ch, close_ch):
    a, b = text.find(open_ch), text.rfind(close_ch)
    return text[a:b + 1] if 0 <= a < b else ''


def _first_json(text):
    """按整体、数组、对象三种切法各试一次。

    模型不总是照提示包一层 {"items": [...]}，实测 glm-4-flash 直接吐裸
    数组。只认顶层对象会把九条读完只剩一条，且看起来像模型偷懒没给全，
    很难查。所以数组整体解析要放在花括号扫描之前。
    """
    for candidate in (text.strip(), _slice_between(text, '[', ']'),
                      _slice_between(text, '{', '}')):
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            continue
    return None


def parse_llm_output(content, schema=None):
    """从模型回复里抠出条目。容忍代码围栏、裸数组与前后废话。

    Parameters
    ----------
    content : str, list or dict
        模型回复。已是结构化对象时原样接收。
    schema : DataFrame, optional
        当前只用于形状提示，不参与解析。

    Returns
    -------
    list of dict
        原样条目，值未做类型清洗，交给 :func:`validate_items`。
    """
    if isinstance(content, (list, dict)):
        data = content
    else:
        text = str(content or '')
        m = _JSON_FENCE.search(text)
        if m:
            text = m.group(1)
        data = _first_json(text)
        if data is None:
            # 前面带解释、括号又配不平的情况，退到逐个对象扫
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
        if items is None and all(k in data for k in ('var_id', 'value')):
            items = [data]
        data = items
    if not isinstance(data, list):
        return []
    return [d for d in data if isinstance(d, dict)]


def _coerce_value(v):
    if isinstance(v, bool):
        return int(v)
    if v in _TRUE:
        return 1
    if v in _FALSE:
        return 0
    try:
        fv = float(v)
    except (TypeError, ValueError):
        return None
    if fv in (0.0, 1.0):
        return int(fv)
    return None


def validate_items(items, schema, strict=True):
    """校验条目：编号在表内、值只能是0或1、证据字段存在。

    Returns
    -------
    dict
        clean 可用的格子，invalid 问题清单，missing 未返回的编号。
    """
    schema = _coerce_schema(schema)
    known = schema['var_id'].tolist()
    known_set = set(known)
    clean = {}
    invalid = []
    for it in items:
        var = str(it.get('var_id') or it.get('id') or '').strip()
        if var not in known_set:
            invalid.append({'var_id': var, 'reason': '编号不在变量表内', 'raw': it})
            continue
        value = _coerce_value(it.get('value'))
        if value is None:
            invalid.append({'var_id': var, 'reason': '值不是0或1', 'raw': it})
            continue
        evidence = str(it.get('evidence') or '').strip()
        if value == 1 and not evidence:
            invalid.append({'var_id': var, 'reason': '记1但没有证据句', 'raw': it})
            continue
        conf = it.get('confidence')
        try:
            conf = float(conf) if conf is not None and conf != '' else np.nan
        except (TypeError, ValueError):
            conf = np.nan
        clean[var] = {
            'value': value,
            'evidence': evidence,
            'confidence': conf,
            'note': str(it.get('note') or '').strip(),
        }
    missing = [v for v in known if v not in clean]

    if strict and invalid:
        raise ValueError('LLM输出有 %d 条不合格：%s'
                         % (len(invalid), '；'.join('%s %s' % (d['var_id'], d['reason'])
                                                    for d in invalid[:5])))
    return {'clean': clean, 'invalid': invalid, 'missing': missing}


def _verify(text, evidence):
    """证据句是否逐字出现在原文。返回 True、False 或 None（无需校验）。"""
    ev = normalize(evidence)
    if not ev:
        return None
    body = normalize(text)
    if ev in body:
        return True
    # 模型常把句末标点换掉或删掉引号，去掉标点再比一次，仍要求字面一致
    strip = re.compile(r'[\s，。；：、,.;:!?！？"\'“”‘’（）()\[\]【】]')
    return strip.sub('', ev) in strip.sub('', body)


def _call(backend, messages, temperature, json_mode):
    try:
        return backend(messages, temperature=temperature, json_mode=json_mode)
    except TypeError:
        return backend(messages)


def llm_encode(texts, schema, backend, doc_ids=None, measure='mention',
               runs=1, temperature=0.0, max_chars=6000, json_mode=True,
               strict=False, verify=True, sleep=0.0):
    """逐篇逐轮调用 backend，产出编码长表。

    Parameters
    ----------
    texts : list of str or dict
        文本序列或 ``{doc_id: 文本}``。
    schema : DataFrame or dict
        变量表。
    backend : callable
        ``backend(messages, temperature=..., json_mode=...)`` 返回模型回复
        字符串，或已解析的字典。只接受可调用对象，不接受模型名，凭据与
        网络由调用者负责。
    doc_ids : list, optional
        与 texts 对齐的编号。
    measure : {'mention', 'stance'}
        判定口径。
    runs : int
        同一文本的重复采样轮数。大于1时同一格会有多个值，稳定性由此算。
    temperature : float
        采样温度。0 是默认值，做稳定性检验时可调到 0.7 看结论是否漂移。
    max_chars : int
        单篇送入模型的字符上限。
    json_mode : bool
        透传给 backend。支持 response_format 的接口应置 True。
    strict : bool
        输出不合格时抛错。默认 False，把问题记进 invalid 表继续跑，批量
        任务不因一篇报废而中断。
    verify : bool
        是否做证据回原文校验。
    sleep : float
        每次调用之间的等待秒数，给有速率限制的接口留余量。

    Returns
    -------
    dict
        long 编码长表，invalid 不合格条目，missing 未返回格子，summary
        逐篇统计，raw 原始回复。
    """
    schema = _coerce_schema(schema)
    if measure not in ('mention', 'stance'):
        raise ValueError("measure 只接受 mention 与 stance，收到 %r" % (measure,))
    if not callable(backend):
        raise TypeError('backend 需要可调用对象，收到 %r' % type(backend).__name__)
    runs = int(runs)
    if runs < 1:
        raise ValueError('runs 至少为1')

    if isinstance(texts, dict):
        pairs = [(str(k), v) for k, v in texts.items()]
    else:
        seq = list(texts)
        ids = (['t%d' % (i + 1) for i in range(len(seq))] if doc_ids is None
               else [str(d) for d in doc_ids])
        if len(ids) != len(seq):
            raise ValueError('doc_ids 有 %d 个，texts 有 %d 条' % (len(ids), len(seq)))
        pairs = list(zip(ids, seq))

    rows = []
    invalid_rows = []
    missing_rows = []
    raw_rows = []
    summary = []

    for doc, text in pairs:
        n_ok = 0
        n_bad = 0
        unverified = 0
        for run in range(1, runs + 1):
            messages = build_prompt(text, schema, measure=measure, max_chars=max_chars)
            reply = _call(backend, messages, temperature, json_mode)
            if sleep:
                time.sleep(sleep)
            items = parse_llm_output(reply, schema)
            res = validate_items(items, schema, strict=strict)
            raw_rows.append({'doc_id': doc, 'run': run,
                             'content': reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False)[:4000]})

            for var, rec in res['clean'].items():
                ok = _verify(text, rec['evidence']) if verify else None
                if ok is False:
                    unverified += 1
                if rec['evidence']:
                    hits = normalize(text).count(normalize(rec['evidence']))
                else:
                    hits = 0
                note = rec['note']
                if ok is False:
                    note = (note + '；证据未在原文找到').strip('；')
                rows.append({
                    'doc_id': doc,
                    'var_id': var,
                    'dim_id': schema.loc[schema['var_id'] == var, 'dim_id'].iloc[0],
                    'measure': measure,
                    'method': 'llm',
                    'coder': 'llm',
                    'run': run,
                    'value': rec['value'],
                    'evidence': rec['evidence'],
                    'locator': '',
                    'confidence': rec['confidence'],
                    'verified': ok if ok is not None else True,
                    'n_hits': hits,
                    'note': note,
                })
                n_ok += 1
            for d in res['invalid']:
                n_bad += 1
                invalid_rows.append({'doc_id': doc, 'run': run,
                                     'var_id': d['var_id'], 'reason': d['reason']})
            for var in res['missing']:
                missing_rows.append({'doc_id': doc, 'run': run, 'var_id': var})

        summary.append({'doc_id': doc, 'n_cells': n_ok, 'n_invalid': n_bad,
                        'n_unverified': unverified, 'n_missing': len(
                            [m for m in missing_rows if m['doc_id'] == doc])})

    long = pd.DataFrame(rows)
    if long.empty:
        long = pd.DataFrame(columns=['doc_id', 'var_id', 'dim_id', 'measure', 'method',
                                     'coder', 'run', 'value', 'evidence', 'locator',
                                     'confidence', 'verified', 'n_hits', 'note'])
    return {
        'long': long,
        'invalid': pd.DataFrame(invalid_rows, columns=['doc_id', 'run', 'var_id', 'reason']),
        'missing': pd.DataFrame(missing_rows, columns=['doc_id', 'run', 'var_id']),
        'summary': pd.DataFrame(summary),
        'raw': pd.DataFrame(raw_rows),
    }


def llm_stability(long):
    """逐格算多轮一致率，并给出整体稳定度。

    一致率取多数值占比，不是两两一致对数。三及三轮以上时两两一致的
    定义有歧义，占比没有。只有一轮时全部记1.0，不代表稳定，代表没测。
    """
    frame = pd.DataFrame(long)
    if frame.empty:
        return {'table': pd.DataFrame(), 'overall': np.nan, 'n_unstable': 0,
                'notes': ['没有LLM编码结果']}
    frame = frame[frame['method'] == 'llm']
    rows = []
    for (doc, var), g in frame.groupby(['doc_id', 'var_id'], sort=False):
        vals = [int(v) for v in g['value'].dropna().tolist()]
        if not vals:
            continue
        counts = pd.Series(vals).value_counts()
        share = float(counts.iloc[0]) / len(vals)
        rows.append({'doc_id': doc, 'var_id': var, 'n_runs': len(vals),
                     'majority': int(counts.index[0]), 'share': share,
                     'unstable': len(vals) > 1 and share < 1.0})
    table = pd.DataFrame(rows)
    if table.empty:
        return {'table': table, 'overall': np.nan, 'n_unstable': 0, 'notes': []}
    multi = table[table['n_runs'] > 1]
    overall = float(multi['share'].mean()) if len(multi) else np.nan
    notes = []
    if not len(multi):
        notes.append('只有一轮，稳定度未测')
    else:
        notes.append('%d 格做过重复采样，平均多数占比 %.3f' % (len(multi), overall))
        n_bad = int(multi['unstable'].sum())
        if n_bad:
            notes.append('%d 格在重复采样下不一致，应进复核队列' % n_bad)
    return {'table': table, 'overall': overall,
            'n_unstable': int(table['unstable'].sum()), 'notes': notes}