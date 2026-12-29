# -*- coding: utf-8 -*-
"""内容分析变量体系：条件、结果、原始量表与校准锚点。

fsQCA 上游的编码对象是原始变量，进入真值表的是校准后的条件。两者
共用一个编号会在论文与表之间造成歧义，所以这里每条变量只记录原始
测量的定义、等级判据、词典与锚点，条件名在写作时由原始变量派生。

校验分两级。结构性错误直接抛错，例如缺少定义、有序等级判据不全、
锚点不严格递增、条件超过十个。建议性缺项只记入 attrs['issues']，
例如没有词典词表、没有正反例、没有校准锚点，因为只用人工编码的
研究不必被迫填词典字段。
"""

import hashlib
import json
import re

import numpy as np
import pandas as pd

COLUMNS = ['var_id', 'var_name', 'role', 'kind', 'min_value', 'max_value',
           'definition', 'rubric', 'terms', 'excludes', 'example_high',
           'example_low', 'lexicon_cutpoints', 'anchors', 'notes']

_ROLE_ALIASES = {
    'condition': 'condition', 'conditions': 'condition', '条件': 'condition',
    '前因条件': 'condition', '前因': 'condition',
    'outcome': 'outcome', 'outcomes': 'outcome', '结果': 'outcome',
    '结果变量': 'outcome',
}

_KIND_ALIASES = {
    'binary': 'binary', 'bin': 'binary', '二值': 'binary', '二分': 'binary',
    'ordinal': 'ordinal', 'ordered': 'ordinal', '有序': 'ordinal', '等级': 'ordinal',
    'count': 'count', 'frequency': 'count', '频次': 'count', '计数': 'count',
}

_FIELD_ALIASES = {
    'var_name': ('var_name', 'name', '名称', '变量名'),
    'role': ('role', '角色', '类型'),
    'kind': ('kind', 'scale', 'type', '测量类型', '量表类型'),
    'min_value': ('min_value', 'min', '最小值'),
    'max_value': ('max_value', 'max', '最大值'),
    'definition': ('definition', '定义', '说明', 'desc'),
    'rubric': ('rubric', 'levels', '判据', '等级判据', '等级定义'),
    'terms': ('terms', '词表', '关键词', '典型表述'),
    'excludes': ('excludes', 'exclude', '排除项', '排除'),
    'example_high': ('example_high', 'example_yes', '正例', '高例'),
    'example_low': ('example_low', 'example_no', '反例', '低例'),
    'lexicon_cutpoints': ('lexicon_cutpoints', 'cutpoints', '词典切点', '切点'),
    'anchors': ('anchors', '锚点', '校准锚点'),
    'notes': ('notes', 'note', '备注'),
}

_TERM_SPLIT = re.compile(r'[、，,;；/|\n]+')


def _pick(obj, canon):
    for key in _FIELD_ALIASES.get(canon, (canon,)):
        if key in obj:
            return obj[key]
    return None


def _is_blank(value):
    if value is None:
        return True
    if isinstance(value, (list, tuple, dict, set, np.ndarray)):
        return False
    try:
        if bool(pd.isna(value)):
            return True
    except (TypeError, ValueError):
        pass
    return isinstance(value, str) and not value.strip()


def _as_terms(value):
    if _is_blank(value):
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(v).strip() for v in value if str(v).strip()]
    return [t.strip() for t in _TERM_SPLIT.split(str(value)) if t.strip()]


def _as_dict(value):
    if _is_blank(value):
        return {}
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        text = value.strip()
        try:
            got = json.loads(text)
        except (ValueError, TypeError):
            return {}
        return got if isinstance(got, dict) else {}
    return {}


def _as_rubric(value, min_value, max_value, kind):
    if _is_blank(value):
        if kind == 'binary':
            return {0: '未出现', 1: '明确出现'}
        return {}
    if isinstance(value, (list, tuple)):
        return {min_value + i: str(v) for i, v in enumerate(value)}
    raw = _as_dict(value)
    out = {}
    for k, v in raw.items():
        try:
            ik = int(k)
        except (TypeError, ValueError):
            raise ValueError('等级判据的键必须是整数，收到 %r' % k)
        out[ik] = str(v).strip()
    return out


def _as_int(value, field, var_id, allow_none=True):
    if _is_blank(value):
        if allow_none:
            return None
        raise ValueError('%s 的 %s 不能为空' % (var_id, field))
    if isinstance(value, bool):
        raise ValueError('%s 的 %s 必须是整数，收到布尔值' % (var_id, field))
    try:
        fv = float(value)
    except (TypeError, ValueError):
        raise ValueError('%s 的 %s 必须是整数，收到 %r' % (var_id, field, value))
    if not np.isfinite(fv) or not float(fv).is_integer():
        raise ValueError('%s 的 %s 必须是整数，收到 %r' % (var_id, field, value))
    return int(fv)


def _as_int_tuple(value, field, var_id):
    if _is_blank(value):
        return ()
    if isinstance(value, str):
        text = value.strip()
        try:
            got = json.loads(text)
        except (ValueError, TypeError):
            got = [x for x in re.split(r'[,\s，、;；]+', text) if x]
    else:
        got = value
    if not isinstance(got, (list, tuple)):
        raise ValueError('%s 的 %s 必须是整数序列' % (var_id, field))
    out = []
    for x in got:
        if isinstance(x, bool):
            raise ValueError('%s 的 %s 不能含布尔值' % (var_id, field))
        try:
            fx = float(x)
        except (TypeError, ValueError):
            raise ValueError('%s 的 %s 必须是整数序列，收到 %r' % (var_id, field, x))
        if not np.isfinite(fx) or not float(fx).is_integer():
            raise ValueError('%s 的 %s 必须是整数序列，收到 %r' % (var_id, field, x))
        out.append(int(fx))
    return tuple(out)


def _as_anchors(value, var_id):
    if _is_blank(value):
        return None
    if isinstance(value, str):
        text = value.strip()
        try:
            got = json.loads(text)
        except (ValueError, TypeError):
            got = [x for x in re.split(r'[,\s，、;；]+', text) if x]
    else:
        got = value
    if not isinstance(got, (list, tuple)) or len(got) != 3:
        raise ValueError('%s 的 anchors 需要三个数，依次是完全不隶属、交叉点、完全隶属' % var_id)
    try:
        vals = tuple(float(x) for x in got)
    except (TypeError, ValueError):
        raise ValueError('%s 的 anchors 必须是数值三元组' % var_id)
    if any(not np.isfinite(v) for v in vals):
        raise ValueError('%s 的 anchors 必须是有限数值' % var_id)
    if not (vals[0] < vals[1] < vals[2]):
        raise ValueError('%s 的 anchors 必须严格递增，收到 %r' % (var_id, vals))
    return vals


def _spec_rows(spec):
    if isinstance(spec, pd.DataFrame):
        frame = spec.copy()
        if 'var_id' not in frame.columns:
            raise ValueError('变量表缺少 var_id 列')
        return frame.to_dict('records'), True
    if isinstance(spec, (list, tuple)):
        rows = []
        for i, obj in enumerate(spec):
            if not isinstance(obj, dict):
                raise TypeError('第 %d 条变量需要字典，收到 %r' % (i + 1, type(obj).__name__))
            if not str(obj.get('var_id') or '').strip():
                raise ValueError('第 %d 条变量缺少 var_id' % (i + 1))
            rows.append(dict(obj))
        return rows, False
    if isinstance(spec, dict):
        if not spec:
            raise ValueError('变量表为空')
        rows = []
        for key, obj in spec.items():
            if isinstance(obj, str):
                row = {'definition': obj}
            elif isinstance(obj, dict):
                row = dict(obj)
            else:
                raise TypeError('变量 %r 需要字典或字符串，收到 %r' % (key, type(obj).__name__))
            row.setdefault('var_id', str(key))
            rows.append(row)
        return rows, False
    raise TypeError('spec 需要字典、列表或 DataFrame，收到 %r' % type(spec).__name__)


def _canonical_row(raw, from_frame=False):
    def value_of(field):
        if from_frame:
            if field in raw:
                return raw.get(field)
            for alias in _FIELD_ALIASES.get(field, ()):
                if alias in raw:
                    return raw.get(alias)
            return None
        return _pick(raw, field)

    var_id = str(raw.get('var_id') if 'var_id' in raw else value_of('var_id') or '').strip()
    if not var_id:
        raise ValueError('变量缺少 var_id')
    var_name = str(value_of('var_name') or var_id).strip()
    role_raw = value_of('role')
    role = _ROLE_ALIASES.get(str(role_raw).strip().lower() if isinstance(role_raw, str) else role_raw)
    if role is None:
        raise ValueError('%s 的 role 只接受 condition 或 outcome，收到 %r' % (var_id, role_raw))
    kind_raw = value_of('kind')
    kind_key = str(kind_raw).strip().lower() if isinstance(kind_raw, str) else kind_raw
    kind = _KIND_ALIASES.get(kind_key)
    if kind is None:
        raise ValueError('%s 的 kind 只接受 binary、ordinal 或 count，收到 %r' % (var_id, kind_raw))

    min_value = _as_int(value_of('min_value'), 'min_value', var_id)
    max_value = _as_int(value_of('max_value'), 'max_value', var_id)
    if kind == 'binary':
        if min_value is not None and min_value != 0:
            raise ValueError('%s 是二值变量，min_value 只能为0' % var_id)
        if max_value is not None and max_value != 1:
            raise ValueError('%s 是二值变量，max_value 只能为1' % var_id)
        min_value, max_value = 0, 1
    elif kind == 'ordinal':
        if min_value is None:
            min_value = 0
        if max_value is None:
            raise ValueError('%s 是有序变量，必须给 max_value' % var_id)
        if max_value <= min_value:
            raise ValueError('%s 的 max_value 必须大于 min_value' % var_id)
    else:
        if min_value is None:
            min_value = 0
        if min_value < 0:
            raise ValueError('%s 是计数变量，min_value 不能为负' % var_id)
        if max_value is not None and max_value < min_value:
            raise ValueError('%s 的 max_value 不能小于 min_value' % var_id)

    rubric = _as_rubric(value_of('rubric'), min_value, max_value, kind)
    terms = _as_terms(value_of('terms'))
    excludes = _as_terms(value_of('excludes'))
    cuts = _as_int_tuple(value_of('lexicon_cutpoints'), 'lexicon_cutpoints', var_id)
    anchors = _as_anchors(value_of('anchors'), var_id)

    return {
        'var_id': var_id,
        'var_name': var_name,
        'role': role,
        'kind': kind,
        'min_value': int(min_value),
        'max_value': np.nan if max_value is None else int(max_value),
        'definition': '' if _is_blank(value_of('definition')) else str(value_of('definition')).strip(),
        'rubric': rubric,
        'terms': terms,
        'excludes': excludes,
        'example_high': '' if _is_blank(value_of('example_high')) else str(value_of('example_high')).strip(),
        'example_low': '' if _is_blank(value_of('example_low')) else str(value_of('example_low')).strip(),
        'lexicon_cutpoints': cuts,
        'anchors': anchors,
        'notes': '' if _is_blank(value_of('notes')) else str(value_of('notes')).strip(),
    }


def _hash_book(frame):
    payload = []
    for _, r in frame.iterrows():
        rubric = {str(k): r['rubric'][k] for k in sorted(r['rubric'])}
        anchors = None if r['anchors'] is None else list(r['anchors'])
        cuts = list(r['lexicon_cutpoints'])
        payload.append([r['var_id'], r['role'], r['kind'], int(r['min_value']),
                        None if pd.isna(r['max_value']) else int(r['max_value']),
                        r['definition'], rubric, list(r['terms']), list(r['excludes']),
                        r['example_high'], r['example_low'], cuts, anchors])
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]


def codebook(spec, strict=True, max_conditions=10):
    """建立并校验内容分析变量体系。

    Parameters
    ----------
    spec : dict, list or pandas.DataFrame
        字典以 var_id 为键，值为变量描述。字段可写中文别名。必需字段为
        role、kind、definition，有序变量还必须给 max_value 与覆盖全部
        等级的 rubric。可选字段有 terms、excludes、example_high、
        example_low、lexicon_cutpoints、anchors、notes。
    strict : bool
        跨行与结构校验是否抛错。为 False 时把这些错误写入 attrs['errors']
        并返回，逐行字段解析错误仍然直接抛错。
    max_conditions : int
        fsQCA 条件数上限，超过记为结构性错误。

    Returns
    -------
    pandas.DataFrame
        每行一个原始变量，列顺序固定为 COLUMNS。attrs 记录 condition_ids、
        outcome_ids、outcome、anchors、schema_hash、errors 与 issues。
    """
    rows, from_frame = _spec_rows(spec)
    canon = [_canonical_row(r, from_frame=from_frame) for r in rows]
    frame = pd.DataFrame(canon, columns=COLUMNS)

    errors = []
    issues = []
    dup = frame.loc[frame['var_id'].duplicated(), 'var_id'].tolist()
    if dup:
        errors.append('变量编号重复：%s' % '、'.join(sorted(set(dup))))

    roles = frame['role'].value_counts().to_dict()
    if roles.get('outcome', 0) != 1:
        errors.append('必须恰好有一个 role 为 outcome 的结果变量，当前有 %d 个' % roles.get('outcome', 0))
    n_cond = int(roles.get('condition', 0))
    if n_cond < 1:
        errors.append('至少需要一个 role 为 condition 的条件变量')
    if n_cond > int(max_conditions):
        errors.append('条件变量有 %d 个，超过 fsQCA 上限 %d 个' % (n_cond, int(max_conditions)))

    for i, r in frame.iterrows():
        vid = r['var_id']
        if not r['definition']:
            errors.append('%s 缺 definition' % vid)
        if r['kind'] in ('binary', 'ordinal'):
            need = set(range(int(r['min_value']), int(r['max_value']) + 1))
            got = set(r['rubric'].keys())
            missing = sorted(need - got)
            extra = sorted(got - need)
            if missing:
                errors.append('%s 的 rubric 缺少等级：%s' % (vid, '、'.join(str(x) for x in missing)))
            if extra:
                errors.append('%s 的 rubric 含越界等级：%s' % (vid, '、'.join(str(x) for x in extra)))
            if any(not str(r['rubric'][k]).strip() for k in got if k in need):
                errors.append('%s 的 rubric 有空白等级判据' % vid)
        if r['terms'] and r['excludes'] and set(r['terms']) == set(r['excludes']):
            errors.append('%s 的 terms 与 excludes 完全相同，等于全排除' % vid)

        cuts = r['lexicon_cutpoints']
        if cuts:
            if r['kind'] != 'ordinal':
                errors.append('%s 不是有序变量，不能设置 lexicon_cutpoints' % vid)
            else:
                need_n = int(r['max_value']) - int(r['min_value'])
                if len(cuts) != need_n:
                    errors.append('%s 的 lexicon_cutpoints 需要 %d 个切点，收到 %d 个'
                                  % (vid, need_n, len(cuts)))
                elif any(x <= 0 for x in cuts) or any(b <= a for a, b in zip(cuts, cuts[1:])):
                    errors.append('%s 的 lexicon_cutpoints 必须是严格递增正整数' % vid)

        anchors = r['anchors']
        if anchors is not None:
            lo = float(r['min_value'])
            hi = None if pd.isna(r['max_value']) else float(r['max_value'])
            if anchors[0] < lo or (hi is not None and anchors[2] > hi):
                issues.append('%s 的 anchors 超出原始量表范围 %s 到 %s，校准时会按缩放后的尺度处理'
                              % (vid, r['min_value'], '不限' if hi is None else r['max_value']))

        if not r['terms']:
            issues.append('%s 没有词典词表，不能直接使用 lexicon_code' % vid)
        elif r['kind'] == 'ordinal' and not cuts:
            issues.append('%s 是有序变量且给了词表，但缺 lexicon_cutpoints，词典法无法映射等级' % vid)
        if not r['excludes']:
            issues.append('%s 没有排除项，模型编码边界可能偏宽' % vid)
        if not r['example_high'] or not r['example_low']:
            issues.append('%s 缺正例或反例，模型编码的锚定样本不完整' % vid)
        if anchors is None:
            issues.append('%s 没有校准锚点，不能使用 calibrate_coded' % vid)

    if errors and strict:
        raise ValueError('变量体系未通过校验：\n- ' + '\n- '.join(errors))

    order = frame['var_id'].tolist()
    cond_ids = frame.loc[frame['role'] == 'condition', 'var_id'].tolist()
    out_ids = frame.loc[frame['role'] == 'outcome', 'var_id'].tolist()
    anchors = {r['var_id']: r['anchors'] for _, r in frame.iterrows() if r['anchors'] is not None}
    frame.attrs.update({
        'var_order': order,
        'condition_ids': cond_ids,
        'outcome_ids': out_ids,
        'outcome': out_ids[0] if len(out_ids) == 1 else None,
        'anchors': anchors,
        'n_vars': int(len(frame)),
        'n_conditions': int(len(cond_ids)),
        'schema_hash': _hash_book(frame),
        'errors': errors,
        'issues': issues,
        'max_conditions': int(max_conditions),
    })
    return frame


def _coerce_codebook(book, strict=False):
    if isinstance(book, pd.DataFrame) and set(COLUMNS) <= set(book.columns):
        frame = book.copy()
        frame.attrs.update(book.attrs)
        if 'var_order' not in frame.attrs:
            frame.attrs['var_order'] = frame['var_id'].tolist()
        if 'condition_ids' not in frame.attrs:
            frame.attrs['condition_ids'] = frame.loc[frame['role'] == 'condition', 'var_id'].tolist()
        if 'outcome_ids' not in frame.attrs:
            frame.attrs['outcome_ids'] = frame.loc[frame['role'] == 'outcome', 'var_id'].tolist()
        if 'outcome' not in frame.attrs:
            oid = frame.attrs['outcome_ids']
            frame.attrs['outcome'] = oid[0] if len(oid) == 1 else None
        if 'anchors' not in frame.attrs:
            frame.attrs['anchors'] = {r['var_id']: r['anchors'] for _, r in frame.iterrows()
                                      if r['anchors'] is not None}
        return frame
    return codebook(book, strict=strict)


def var_range(book, var_id):
    """返回某变量的原始取值范围，上界为 None 表示不限。"""
    book = _coerce_codebook(book)
    row = book.loc[book['var_id'] == var_id]
    if row.empty:
        raise KeyError('变量表里没有 %s' % var_id)
    r = row.iloc[0]
    lo = int(r['min_value'])
    hi = None if pd.isna(r['max_value']) else int(r['max_value'])
    return lo, hi
