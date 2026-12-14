# -*- coding: utf-8 -*-
"""词典法编码：词表匹配、长词优先、否定窗口只对立场生效。

词典法的价位在可复现与可审计，它判不了反讽、条件句与省略。定位是
给样本打底与给出可举证的命中位置，不是替代人读原文。因此这里只做
字面匹配，不做同义扩展、不做句法分析、不做隐含语义推断，这些超出
字面匹配能做到的范围，硬模仿只会让人误以为机器读懂了。

长词优先的原因很直接：词表里同时有「补贴」与「补贴标准」时，先匹
配短词会让长词的命中永远归到短词上，词频统计随之失真。命中的区间
会被占用，后续匹配跳过已占区间。
"""

import re
import unicodedata

import numpy as np
import pandas as pd

from ._schema import _coerce_schema, matrix_frame

_WS = re.compile(r'\s+')
_ASCII_WORD = re.compile(r'[0-9A-Za-z]')

# 否定词只在 stance 上生效。mention 问的是有没有提到，否定句同样提到
# 了该事项，所以否定不改变 mention 的判定。
NEGATORS = ('不', '未', '无', '非', '没有', '尚未', '暂不', '不再', '禁止',
            '严禁', '杜绝', '不得', '不予', 'not', 'no', 'never', 'without')
NEGATION_WINDOW = 6


def normalize(text):
    """NFKC归一加空白折叠。

    全角括号、全角数字与不间断空格在公文里很常见，不归一就等于同一
    个词在词表和人眼里是两个词。只做这一层，不做繁简转换与同义替换，
    因为那会改变字面，命中位置就不可复核了。
    """
    if text is None:
        return ''
    s = unicodedata.normalize('NFKC', str(text))
    s = s.replace('\u3000', ' ')
    return _WS.sub(' ', s).strip()


def _is_ascii_edge(term):
    return bool(_ASCII_WORD.match(term[0])) or bool(_ASCII_WORD.search(term[-1]))


def _find_term(text, term, taken):
    """找未被占用的命中区间，返回起点列表。

    英文与数字词要求两侧不是字母数字，否则 art 会在 part 里命中。中文
    不加这一层，中文没有词边界，加了反而漏。
    """
    spans = []
    start = 0
    n = len(term)
    ascii_edge = _is_ascii_edge(term)
    while True:
        pos = text.find(term, start)
        if pos < 0:
            break
        end = pos + n
        ok = True
        if ascii_edge:
            if pos > 0 and _ASCII_WORD.match(text[pos - 1]):
                ok = False
            if end < len(text) and _ASCII_WORD.match(text[end]):
                ok = False
        if ok and any(pos < b and end > a for a, b in taken):
            ok = False
        if ok:
            spans.append(pos)
            taken.add((pos, end))
        start = pos + 1
    return spans


def _negated(text, pos, term_len):
    left = text[max(0, pos - NEGATION_WINDOW):pos]
    tail = left[-3:]
    return any(neg in tail for neg in NEGATORS)


def lexicon_encode(texts, schema, terms=None, doc_ids=None, measure='mention',
                   negate=False, require_context=False):
    """用词表给一批文本打二值。

    Parameters
    ----------
    texts : list of str or dict
        文本序列，或 ``{doc_id: 文本}``。
    schema : DataFrame or dict
        变量表。词表默认取每行的 terms 列。
    terms : dict, optional
        ``{var_id: [词, ...]}``，覆盖变量表里的词表。用于同一套维度换
        不同词表做敏感性分析。
    doc_ids : list, optional
        与 texts 对齐的编号，不给就按 t1、t2 顺序编号。
    measure : {'mention', 'stance'}
        stance 时否定词会把1改判为0，mention 时不会。
    negate : bool
        是否启用否定窗口。measure 为 stance 时默认该开，这里仍需显式
        传 True，避免调用者不知道发生了改判。
    require_context : bool
        词表里带空格的词组是否要求整体出现。默认 False，词组按整串匹
        配，拆词不命中。

    Returns
    -------
    dict
        long 编码长表，hits 逐条命中明细，coverage 逐变量覆盖率，
        notes 说明。
    """
    schema = _coerce_schema(schema)
    if measure not in ('mention', 'stance'):
        raise ValueError("measure 只接受 mention 与 stance，收到 %r" % (measure,))

    if isinstance(texts, dict):
        docs = [str(k) for k in texts]
        corpus = {str(k): normalize(v) for k, v in texts.items()}
    else:
        seq = list(texts)
        if doc_ids is None:
            docs = ['t%d' % (i + 1) for i in range(len(seq))]
        else:
            docs = [str(d) for d in doc_ids]
            if len(docs) != len(seq):
                raise ValueError('doc_ids 有 %d 个，texts 有 %d 条' % (len(docs), len(seq)))
        corpus = {d: normalize(t) for d, t in zip(docs, seq)}

    vocab = {}
    for _, r in schema.iterrows():
        override = (terms or {}).get(r['var_id'])
        words = [normalize(w) for w in (override if override is not None else r['terms'])]
        vocab[r['var_id']] = [w for w in dict.fromkeys(words) if w]

    rows = []
    hit_rows = []
    cover = []
    for var in schema['var_id']:
        words = sorted(vocab[var], key=len, reverse=True)
        n_hit_docs = 0
        n_terms_hit = set()
        for doc in docs:
            text = corpus[doc]
            taken = set()
            matched = []
            for w in words:
                if not w:
                    continue
                for pos in _find_term(text, w, taken):
                    matched.append((pos, w))
                    n_terms_hit.add(w)
            matched.sort()
            value = 1 if matched else 0
            if matched and negate and measure == 'stance':
                head = matched[0]
                if _negated(text, head[0], len(head[1])):
                    value = 0
            if value == 1:
                n_hit_docs += 1
            first = matched[0] if matched else None
            rows.append({
                'doc_id': doc,
                'var_id': var,
                'dim_id': schema.loc[schema['var_id'] == var, 'dim_id'].iloc[0],
                'measure': measure,
                'method': 'lexicon',
                'coder': 'lexicon',
                'run': 1,
                'value': value,
                'evidence': first[1] if first else '',
                'locator': 'char:%d' % first[0] if first else '',
                'confidence': np.nan,
                'verified': True,
                'n_hits': len(matched),
                'note': '',
            })
            for pos, w in matched:
                hit_rows.append({'doc_id': doc, 'var_id': var, 'term': w,
                                 'position': pos, 'n_matches': len(matched)})
        cover.append({
            'var_id': var,
            'n_terms': len(words),
            'terms_hit': len(n_terms_hit),
            'coverage': n_hit_docs / float(len(docs)) if docs else np.nan,
            'dead_terms': [w for w in words if w not in n_terms_hit],
        })

    notes = []
    if not docs:
        notes.append('没有文本，全部变量未编码')
    coverage = pd.DataFrame(cover)
    if len(coverage):
        dead = [v for v in coverage['var_id'].tolist()
                if coverage.loc[coverage['var_id'] == v, 'coverage'].iloc[0] == 0]
        if dead:
            notes.append('%d 个变量在全样本零命中，可能是词表没有覆盖领域表述：%s'
                         % (len(dead), '、'.join(dead[:8])))
        empty = [v for v in coverage['var_id'].tolist()
                 if coverage.loc[coverage['var_id'] == v, 'n_terms'].iloc[0] == 0]
        if empty:
            notes.append('%d 个变量没有词表，按未提及处理：%s' % (len(empty), '、'.join(empty[:8])))
    if negate and measure == 'mention':
        notes.append('measure 为 mention 时否定窗口不生效，提到即记1')

    long = pd.DataFrame(rows)
    return {
        'long': long,
        'hits': pd.DataFrame(hit_rows),
        'coverage': coverage,
        'notes': notes,
    }


def lexicon_matrix(texts, schema, terms=None, doc_ids=None, **kwargs):
    """只要矩阵的捷径。列顺序按变量表，行按输入顺序。"""
    schema = _coerce_schema(schema)
    res = lexicon_encode(texts, schema, terms=terms, doc_ids=doc_ids, **kwargs)
    long = res['long']
    docs = list(dict.fromkeys(long['doc_id'].tolist()))
    table = long.pivot_table(index='doc_id', columns='var_id', values='value',
                             aggfunc='first', observed=False)
    table = table.reindex(index=pd.Index(docs, name='doc_id'),
                          columns=schema['var_id'].tolist())
    matrix = pd.DataFrame({c: pd.array(table[c].tolist(), dtype='Int64')
                           for c in table.columns}, index=table.index)
    matrix.attrs['hits'] = res['hits']
    matrix.attrs['coverage'] = res['coverage']
    return matrix


def lexicon_audit(long, schema=None):
    """词典编码的逐格复核表：命中词、次数、位置。

    给人工抽样复核用。抽查二十格看命中词对不对，比通读全部文本便宜得
    多，也足以发现词表系统性偏宽或偏窄。
    """
    frame = pd.DataFrame(long) if not isinstance(long, pd.DataFrame) else long.copy()
    frame = frame[frame['method'] == 'lexicon']
    if frame.empty:
        return pd.DataFrame(columns=['doc_id', 'var_id', 'value', 'evidence',
                                     'n_hits', 'locator'])
    out = frame[['doc_id', 'var_id', 'value', 'evidence', 'n_hits', 'locator']].copy()
    if schema is not None:
        schema = _coerce_schema(schema)
        names = dict(zip(schema['var_id'], schema['var_name']))
        out.insert(2, 'var_name', out['var_id'].map(names))
    return out.sort_values(['doc_id', 'var_id']).reset_index(drop=True)