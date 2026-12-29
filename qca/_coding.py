# -*- coding: utf-8 -*-
"""内容分析编码长表、词典编码、人工表与原始值矩阵。

三种编码法共用一张长表，值域是 codebook 规定的原始量表，不是校准后
的模糊隶属度。词典、人工、LLM 都只写原始值，校准留给 calibrate 与
calibrate_frame，这样来源之间才能按同一把尺子比一致率。

缺方法不是错误。没有人工就看不了人工信度，没有 LLM 就没有模型预标注，
但原始值矩阵、校准与真值表照样能跑，缺的格子保持缺失，不静默补零。
"""

import re
import unicodedata

import numpy as np
import pandas as pd

from ._codebook import _as_int_tuple, _as_terms, _coerce_codebook, var_range

CODING_COLUMNS = ['case_id', 'var_id', 'role', 'method', 'coder', 'run',
                  'raw_value', 'evidence', 'locator', 'verified',
                  'confidence', 'note']

METHODS = ('lexicon', 'manual', 'llm')
ADJUDICATOR_CODERS = ('final', 'adjudicated', 'adjudicator', 'referee', '裁决', '终审')

_WS = re.compile(r'\s+')
_ASCII_WORD = re.compile(r'[0-9A-Za-z]')
_PUNCT = re.compile(r'[\s，。；：、,.;:!?！？"\'“”‘’（）()\[\]【】]')


def normalize_text(text):
    """NFKC归一与空白折叠，不做繁简转换与同义替换。"""
    if text is None:
        return ''
    s = unicodedata.normalize('NFKC', str(text))
    s = s.replace('\u3000', ' ')
    return _WS.sub(' ', s).strip()


def verify_evidence(text, evidence):
    """证据句是否逐字出现在原文。空证据返回 None。"""
    ev = normalize_text(evidence)
    if not ev:
        return None
    body = normalize_text(text)
    if ev in body:
        return True
    return _PUNCT.sub('', ev) in _PUNCT.sub('', body)


def _int_array(values):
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


def _bool_array(values):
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
        if isinstance(v, (bool, np.bool_)):
            out.append(bool(v))
        elif v in (0, 1):
            out.append(bool(v))
        else:
            raise ValueError('verified 只接受布尔值与缺失，收到 %r' % (v,))
    return pd.array(out, dtype='boolean')


def _value_int(v, var_id, book):
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(v, (bool, np.bool_)):
        raise ValueError('%s 的 raw_value 不能是布尔值' % var_id)
    if isinstance(v, str):
        text = v.strip()
        if not text:
            return None
        try:
            fv = float(text)
        except ValueError:
            raise ValueError('%s 的 raw_value 必须是整数，收到 %r' % (var_id, v))
    else:
        try:
            fv = float(v)
        except (TypeError, ValueError):
            raise ValueError('%s 的 raw_value 必须是整数，收到 %r' % (var_id, v))
    if not np.isfinite(fv) or not float(fv).is_integer():
        raise ValueError('%s 的 raw_value 必须是整数，收到 %r' % (var_id, v))
    iv = int(fv)
    lo, hi = var_range(book, var_id)
    if iv < lo or (hi is not None and iv > hi):
        raise ValueError('%s 的 raw_value=%d 越界，允许范围 %d 到 %s'
                         % (var_id, iv, lo, '不限' if hi is None else hi))
    return iv


def make_coding_long(records, book):
    """把任意来源的编码记录整理成规范长表。

    Parameters
    ----------
    records : DataFrame or list of dict
        至少要有 case_id、var_id、method、raw_value 四列。raw_value 允许缺失。
    book : DataFrame
        codebook 返回的变量体系。

    Returns
    -------
    pandas.DataFrame
        列顺序固定为 CODING_COLUMNS，raw_value 为可空整数。
    """
    book = _coerce_codebook(book)
    if isinstance(records, pd.DataFrame):
        frame = records.copy()
    else:
        frame = pd.DataFrame(list(records))
    if frame.empty:
        out = pd.DataFrame({c: [] for c in CODING_COLUMNS})
        out['run'] = _int_array([])
        out['raw_value'] = _int_array([])
        out['verified'] = pd.array([], dtype='boolean')
        out.attrs['schema_hash'] = book.attrs.get('schema_hash')
        return out

    for col in ('case_id', 'var_id', 'method', 'raw_value'):
        if col not in frame.columns:
            raise ValueError('编码长表缺少列 %s' % col)

    frame['case_id'] = frame['case_id'].fillna('').astype(str).str.strip()
    frame['var_id'] = frame['var_id'].astype(str).str.strip()
    if (frame['case_id'] == '').any():
        raise ValueError('case_id 不能为空')

    known = set(book['var_id'])
    unknown = sorted(set(frame['var_id']) - known)
    if unknown:
        raise ValueError('长表里有变量表外的编号：%s' % '、'.join(unknown[:8]))
    role_of = dict(zip(book['var_id'], book['role']))
    frame['role'] = frame['var_id'].map(role_of)

    frame['method'] = frame['method'].fillna('').astype(str).str.strip()
    bad = sorted(set(frame['method']) - set(METHODS))
    if bad:
        raise ValueError("method 只接受 lexicon、manual、llm，收到：%s" % '、'.join(bad))

    if 'coder' not in frame.columns:
        frame['coder'] = frame['method']
    frame['coder'] = frame['coder'].fillna(frame['method']).astype(str).str.strip()
    frame.loc[frame['coder'] == '', 'coder'] = frame.loc[frame['coder'] == '', 'method']

    if 'run' not in frame.columns:
        frame['run'] = 1
    runs = []
    for v in frame['run'].tolist():
        if v is None:
            runs.append(1)
            continue
        try:
            if pd.isna(v):
                runs.append(1)
                continue
        except (TypeError, ValueError):
            pass
        try:
            fv = float(v)
        except (TypeError, ValueError):
            raise ValueError('run 必须是正整数，收到 %r' % (v,))
        if not np.isfinite(fv) or not float(fv).is_integer() or int(fv) < 1:
            raise ValueError('run 必须是正整数，收到 %r' % (v,))
        runs.append(int(fv))
    frame['run'] = _int_array(runs)

    vals = []
    for var, v in zip(frame['var_id'].tolist(), frame['raw_value'].tolist()):
        vals.append(_value_int(v, var, book))
    frame['raw_value'] = _int_array(vals)

    for col in ('evidence', 'locator', 'note'):
        if col not in frame.columns:
            frame[col] = ''
        frame[col] = frame[col].fillna('').astype(str)
    frame['locator'] = frame['locator'].fillna('').astype(str)

    if 'confidence' not in frame.columns:
        frame['confidence'] = np.nan
    sec = frame['confidence'].astype(object)

    def _conf_blank(v):
        if v is None:
            return True
        if isinstance(v, str):
            return not v.strip()
        try:
            return bool(pd.isna(v))
        except (TypeError, ValueError):
            return False

    nonblank = sec.apply(_conf_blank).eq(False)
    conf = pd.to_numeric(sec.where(nonblank, np.nan), errors='coerce').astype(float)
    bad_type = nonblank & conf.isna()
    if bad_type.any():
        raise ValueError('confidence 必须是数值，收到非数值 %r'
                         % sec[bad_type].tolist()[:5])
    bad_conf = conf.notna() & ((conf < 0.0) | (conf > 1.0))
    if bad_conf.any():
        raise ValueError('confidence 必须在0到1之间，收到越界值 %r'
                         % conf[bad_conf].tolist()[:5])
    frame['confidence'] = conf

    if 'verified' not in frame.columns:
        frame['verified'] = pd.NA
    frame['verified'] = _bool_array(frame['verified'].tolist())

    out = frame[CODING_COLUMNS].reset_index(drop=True)
    out.attrs['schema_hash'] = book.attrs.get('schema_hash')
    return out


def _coerce_texts(texts, case_ids=None):
    if isinstance(texts, str):
        raise TypeError('texts 需要按案例组织的文本序列或字典，不能直接传单个字符串')
    if isinstance(texts, dict):
        pairs = [(str(k), v) for k, v in texts.items()]
        if case_ids is not None:
            ids = [str(x) for x in case_ids]
            if ids != [k for k, _ in pairs]:
                raise ValueError('texts 为字典时 case_ids 必须与键的顺序一致；不需要时不要传 case_ids')
        ids = [k for k, _ in pairs]
        if len(set(ids)) != len(ids):
            raise ValueError('texts 的案例编号重复')
        if any(not x.strip() for x in ids):
            raise ValueError('case_id 不能含空值')
        return pairs
    seq = list(texts)
    if case_ids is None:
        ids = ['c%d' % (i + 1) for i in range(len(seq))]
    else:
        ids = [str(x) for x in case_ids]
        if len(ids) != len(seq):
            raise ValueError('case_ids 有 %d 个，texts 有 %d 条' % (len(ids), len(seq)))
    if len(set(ids)) != len(ids):
        raise ValueError('case_ids 有重复')
    if any(not x.strip() for x in ids):
        raise ValueError('case_ids 不能含空值')
    return list(zip(ids, seq))


def _finder(text, term, taken):
    spans = []
    start = 0
    n = len(term)
    ascii_edge = bool(_ASCII_WORD.match(term[0])) or bool(_ASCII_WORD.search(term[-1]))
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


def _ordinal_from_count(count, cuts, min_value):
    level = int(min_value)
    for cut in cuts:
        if count >= cut:
            level += 1
    return level


def lexicon_code(texts, book, terms=None, cutpoints=None, case_ids=None, casefold=True):
    """词典法编码：只做字面匹配，输出原始量表上的值与命中明细。

    二元变量按是否命中记0或1，计数变量记非重叠命中次数，有序变量按
    codebook 的 lexicon_cutpoints 映射到等级。词典不判断否定、反讽与
    隐含语义，命中只说明字面出现。

    Parameters
    ----------
    texts : dict or list of str
        ``{case_id: 文本}`` 或文本序列。
    book : DataFrame
        codebook 返回的变量体系。
    terms : dict, optional
        ``{var_id: [词, ...]}``，覆盖 codebook 词表，用于敏感性分析。
    cutpoints : dict, optional
        ``{var_id: (cut1, ...)}``，覆盖有序变量的词典切点。
    case_ids : list, optional
        与 texts 对齐的案例编号。
    casefold : bool
        是否忽略英文大小写。中文不受影响。

    Returns
    -------
    dict
        long 规范长表，hits 命中明细，coverage 逐变量覆盖率，notes 说明。
    """
    book = _coerce_codebook(book)
    pairs = _coerce_texts(texts, case_ids=case_ids)
    docs = [k for k, _ in pairs]
    corpus = {}
    for k, v in pairs:
        s = normalize_text(v)
        corpus[k] = s.casefold() if casefold else s

    vocab = {}
    missing_terms = []
    for _, r in book.iterrows():
        vid = r['var_id']
        override = (terms or {}).get(vid)
        words = [normalize_text(w) for w in
                 (_as_terms(override) if override is not None else r['terms'])]
        words = [w for w in dict.fromkeys(words) if w]
        if not words:
            missing_terms.append(vid)
        vocab[vid] = words
    if missing_terms:
        raise ValueError('以下变量没有词典词表，先补 terms 或传 terms 覆盖：%s'
                         % '、'.join(missing_terms))

    cuts = {}
    for _, r in book.iterrows():
        vid = r['var_id']
        if r['kind'] == 'ordinal':
            override = (cutpoints or {}).get(vid)
            use = (_as_int_tuple(override, 'lexicon_cutpoints', vid)
                   if override is not None else tuple(r['lexicon_cutpoints']))
            need = int(r['max_value']) - int(r['min_value'])
            if len(use) != need:
                raise ValueError('%s 的词典切点需要 %d 个，收到 %d 个'
                                 % (vid, need, len(use)))
            if any(x <= 0 for x in use) or any(b <= a for a, b in zip(use, use[1:])):
                raise ValueError('%s 的词典切点必须是严格递增正整数' % vid)
            cuts[vid] = tuple(use)

    rows = []
    hit_rows = []
    cover = []
    for _, r in book.iterrows():
        vid = r['var_id']
        words = sorted(vocab[vid], key=len, reverse=True)
        n_hit_cases = 0
        terms_hit = set()
        for doc in docs:
            body = corpus[doc]
            taken = set()
            matched = []
            for w in words:
                needle = w.casefold() if casefold else w
                for pos in _finder(body, needle, taken):
                    matched.append((pos, w))
                    terms_hit.add(w)
            matched.sort()
            count = len(matched)
            if r['kind'] == 'binary':
                value = 1 if count else 0
            elif r['kind'] == 'count':
                value = count
            else:
                value = _ordinal_from_count(count, cuts[vid], r['min_value'])
            if count:
                n_hit_cases += 1
            terms_seen = []
            for _, w in matched:
                if w not in terms_seen:
                    terms_seen.append(w)
            rows.append({
                'case_id': doc,
                'var_id': vid,
                'role': r['role'],
                'method': 'lexicon',
                'coder': 'lexicon',
                'run': 1,
                'raw_value': value,
                'evidence': '、'.join(terms_seen),
                'locator': ';'.join('char:%d' % p for p, _ in matched),
                'verified': True,
                'confidence': np.nan,
                'note': '' if r['kind'] != 'ordinal' else '命中%d次，按词典切点映射为等级%d' % (count, value),
            })
            for pos, w in matched:
                hit_rows.append({'case_id': doc, 'var_id': vid, 'term': w,
                                 'position': pos, 'n_matches': count})
        cover.append({
            'var_id': vid,
            'var_name': r['var_name'],
            'kind': r['kind'],
            'n_terms': len(words),
            'terms_hit': len(terms_hit),
            'coverage': n_hit_cases / float(len(docs)) if docs else np.nan,
            'dead_terms': [w for w in words if w not in terms_hit],
        })

    notes = []
    if not docs:
        notes.append('没有文本，未生成编码')
    coverage = pd.DataFrame(cover)
    if len(coverage):
        dead = coverage.loc[coverage['coverage'] == 0, 'var_id'].tolist() if docs else []
        if dead:
            notes.append('全样本零命中的变量：%s' % '、'.join(dead))
    long = make_coding_long(rows, book)
    hits = pd.DataFrame(hit_rows, columns=['case_id', 'var_id', 'term', 'position', 'n_matches'])
    return {'long': long, 'hits': hits, 'coverage': coverage, 'notes': notes}


def manual_sheet(book, case_ids, coders=('h1', 'h2')):
    """生成人工编码骨架，值留空，强制保留证据列。

    骨架按编码者分开，互不可见。LLM 预标注不要先给人工看，否则一致率
    会被锚定污染。
    """
    book = _coerce_codebook(book)
    if isinstance(case_ids, str):
        raise TypeError('case_ids 需要案例编号列表，不能直接传单个字符串')
    cases = [str(x).strip() for x in case_ids]
    if not cases:
        raise ValueError('case_ids 不能为空')
    if len(set(cases)) != len(cases):
        raise ValueError('case_ids 有重复')
    if any(not x for x in cases):
        raise ValueError('case_ids 不能含空值')
    if isinstance(coders, str):
        coder_list = [coders]
    else:
        coder_list = [str(c).strip() for c in coders]
    if not coder_list:
        raise ValueError('至少需要一位人工编码者')
    if any(not c for c in coder_list):
        raise ValueError('coder 不能为空')
    if len(set(coder_list)) != len(coder_list):
        raise ValueError('coders 有重复')

    rows = []
    for coder in coder_list:
        for case in cases:
            for _, r in book.iterrows():
                rows.append({
                    'case_id': case, 'var_id': r['var_id'], 'role': r['role'],
                    'method': 'manual', 'coder': coder, 'run': 1,
                    'raw_value': None, 'evidence': '', 'locator': '',
                    'verified': pd.NA, 'confidence': np.nan, 'note': '',
                })
    out = make_coding_long(rows, book)
    out.attrs['expected_coders'] = tuple(coder_list)
    out.attrs['case_ids'] = tuple(cases)
    return out


def manual_check(sheet, book, expected_coders=2, texts=None, coders=None, case_ids=None):
    """检查人工编码表的完整性、取值范围与证据可用性。"""
    book = _coerce_codebook(book)
    raw = pd.DataFrame(sheet)
    if raw.empty:
        return {
            'ok': False, 'long': make_coding_long(raw, book),
            'invalid': pd.DataFrame(columns=['case_id', 'var_id', 'coder', 'reason']),
            'missing': pd.DataFrame(columns=['case_id', 'var_id', 'coder', 'reason']),
            'unverified': pd.DataFrame(columns=['case_id', 'var_id', 'coder', 'evidence']),
            'summary': pd.DataFrame(columns=['coder', 'n_cells', 'n_expected', 'n_filled', 'n_blank']),
            'issues': ['人工表为空'],
        }
    if 'method' in raw.columns:
        m = raw['method'].fillna('').astype(str).str.strip()
        ignored = int((m != 'manual').sum())
        if ignored:
            raw = raw[m == 'manual'].copy()
    else:
        ignored = 0
        raw['method'] = 'manual'
    frame = make_coding_long(raw, book)
    if coders is not None:
        use_coders = [str(c) for c in coders]
        frame = frame[frame['coder'].isin(use_coders)].copy()
    else:
        use_coders = list(dict.fromkeys(frame['coder'].tolist()))

    issues = []
    if ignored:
        issues.append('已忽略 %d 条非人工编码记录' % ignored)
    if expected_coders is not None and len(use_coders) < int(expected_coders):
        issues.append('只有 %d 位人工编码者，少于期望的 %d 位' % (len(use_coders), int(expected_coders)))

    expected_cases = ([str(x).strip() for x in case_ids] if case_ids is not None
                      else list(dict.fromkeys(frame['case_id'].tolist())))
    var_ids = book['var_id'].tolist()

    invalid_rows = []
    dup = frame[frame.duplicated(subset=['case_id', 'var_id', 'coder'], keep=False)]
    for _, r in dup.iterrows():
        invalid_rows.append({'case_id': r['case_id'], 'var_id': r['var_id'],
                             'coder': r['coder'], 'reason': '同一编码者同一格重复'})

    missing_rows = []
    for coder in use_coders:
        for case in expected_cases:
            for vid in var_ids:
                sub = frame[(frame['case_id'] == case) & (frame['var_id'] == vid) & (frame['coder'] == coder)]
                if sub.empty:
                    missing_rows.append({'case_id': case, 'var_id': vid, 'coder': coder, 'reason': '缺行'})
                elif sub['raw_value'].isna().all():
                    missing_rows.append({'case_id': case, 'var_id': vid, 'coder': coder, 'reason': '未填值'})

    text_map = None
    if texts is not None:
        if isinstance(texts, dict):
            text_map = {str(k): v for k, v in texts.items()}
        else:
            seq = list(texts)
            if len(seq) != len(expected_cases):
                raise ValueError('texts 有 %d 条，expected_cases 有 %d 个'
                                 % (len(seq), len(expected_cases)))
            text_map = dict(zip(expected_cases, seq))

    unverified_rows = []
    for _, r in frame.iterrows():
        if pd.isna(r['raw_value']):
            continue
        ev = str(r['evidence'] or '').strip()
        if int(r['raw_value']) > 0 and not ev:
            invalid_rows.append({'case_id': r['case_id'], 'var_id': r['var_id'], 'coder': r['coder'],
                                 'reason': '正等级缺证据'})
            continue
        if ev and texts is not None and r['case_id'] in text_map:
            ok = verify_evidence(text_map[r['case_id']], ev)
            if ok is False:
                unverified_rows.append({'case_id': r['case_id'], 'var_id': r['var_id'],
                                        'coder': r['coder'], 'evidence': ev})

    summary_rows = []
    for coder in use_coders:
        sub = frame[frame['coder'] == coder]
        n_exp = len(expected_cases) * len(var_ids)
        summary_rows.append({
            'coder': coder,
            'n_cells': int(len(sub)),
            'n_expected': int(n_exp),
            'n_filled': int(sub['raw_value'].notna().sum()),
            'n_blank': int(sub['raw_value'].isna().sum()),
        })

    invalid = pd.DataFrame(invalid_rows, columns=['case_id', 'var_id', 'coder', 'reason'])
    missing = pd.DataFrame(missing_rows, columns=['case_id', 'var_id', 'coder', 'reason'])
    unverified = pd.DataFrame(unverified_rows, columns=['case_id', 'var_id', 'coder', 'evidence'])
    ok = (not issues) and invalid.empty and missing.empty and unverified.empty
    return {'ok': bool(ok), 'long': frame, 'invalid': invalid, 'missing': missing,
            'unverified': unverified, 'summary': pd.DataFrame(summary_rows),
            'issues': issues}


def _majority(values):
    vals = [int(v) for v in values if v is not None and not pd.isna(v)]
    if not vals:
        return None, 0.0
    s = pd.Series(vals)
    counts = s.value_counts()
    top = counts.index[0]
    hit = int(counts.iloc[0])
    share = hit / float(len(vals))
    if hit * 2 > len(vals):
        return int(top), share
    return None, share


def to_raw_matrix(long, book, method='manual', coder=None, fill=None, case_ids=None):
    """把编码长表收成案例乘变量的原始值矩阵。

    同一格有多位编码者或多轮采样时按多数决，平票留缺失。人工表里出现
    final、adjudicated 等裁决者时，裁决值优先，其余格用独立编码者多数决。
    缺格默认保留缺失，不静默补零。

    Parameters
    ----------
    long : DataFrame
        编码长表。
    book : DataFrame
        codebook 变量体系。
    method : {'manual', 'lexicon', 'llm'}
        取哪一种方法。
    coder : str, optional
        只看某位编码者。用于取单人复核表。
    fill : int, optional
        显式填缺的值，必须落在对应变量原始范围内，补了多少格记在 attrs['filled']。
    case_ids : list, optional
        指定输出行序与完整案例集合。缺省取长表里出现的案例。

    Returns
    -------
    pandas.DataFrame
        行为 case_id，列按 codebook 顺序，值为可空整数。
    """
    book = _coerce_codebook(book)
    frame = make_coding_long(long, book)
    if method not in METHODS:
        raise ValueError("method 只接受 manual、lexicon、llm，收到 %r" % (method,))
    frame = frame[frame['method'] == method]
    if coder is not None:
        frame = frame[frame['coder'] == str(coder)]

    if case_ids is not None:
        cases = [str(x) for x in case_ids]
        if len(set(cases)) != len(cases):
            raise ValueError('case_ids 有重复')
    else:
        cases = list(dict.fromkeys(frame['case_id'].tolist()))
    cols = book['var_id'].tolist()
    data = {c: [] for c in cols}
    ties = []
    adjudicated = 0
    for case in cases:
        for vid in cols:
            sub = frame[(frame['case_id'] == case) & (frame['var_id'] == vid)]
            values = []
            if method == 'manual' and coder is None and not sub.empty:
                adj = sub[sub['coder'].isin(ADJUDICATOR_CODERS) & sub['raw_value'].notna()]
                if len(adj) > 1 and adj['raw_value'].nunique() > 1:
                    ties.append({'case_id': case, 'var_id': vid, 'reason': '多个裁决者取值不一致'})
                    value = None
                    data[vid].append(value)
                    continue
                if len(adj) >= 1:
                    values = [adj['raw_value'].iloc[0]]
                    adjudicated += 1
            if not values:
                if not sub.empty and sub['raw_value'].notna().any():
                    value, _ = _majority(sub['raw_value'].tolist())
                    if value is None:
                        ties.append({'case_id': case, 'var_id': vid, 'reason': '多数决平票'})
                else:
                    value = None
            else:
                value = int(values[0])
            data[vid].append(value)

    out = pd.DataFrame({c: _int_array(data[c]) for c in cols},
                       index=pd.Index(cases, name='case_id'))
    out.attrs['schema_hash'] = book.attrs.get('schema_hash')
    out.attrs['method'] = method
    out.attrs['coder'] = None if coder is None else str(coder)
    out.attrs['ties'] = ties
    out.attrs['adjudicated_cells'] = int(adjudicated)
    out.attrs['filled'] = 0
    if fill is not None and not (isinstance(fill, str) and fill.strip().lower() in ('none', 'nan', '')):
        if bool(pd.isna(fill)):
            fill = None
    else:
        fill = None
    if fill is not None:
        n_filled = 0
        for vid in cols:
            if out[vid].isna().any():
                iv = _value_int(fill, vid, book)
                mask = out[vid].isna()
                n_filled += int(mask.sum())
                col = out[vid].tolist()
                out[vid] = _int_array([iv if pd.isna(x) else x for x in col])
        out.attrs['filled'] = n_filled
    return out