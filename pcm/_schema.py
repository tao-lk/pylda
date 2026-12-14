# -*- coding: utf-8 -*-
"""变量体系的结构校验与维度筛选。

PMC的框架只有五条可原样引用：K个一级变量、二级变量取0或1、一级得分
为二级变量的算术平均、指数为一级得分之和、九个一级变量按列填入3×3
方阵。维度不能照搬原文献，原文献的十维测的是政策建模类论文的质量，
不是政策文本，所以这一层只做结构校验与筛选建议，不预设任何领域维度。

五项字段缺一不可，没有典型表述就出不了词表，没有排除项与正反例就
判不了边界，这些都不是排版要求，缺哪项后面都跑不通。
"""

import hashlib
import json
import re

import numpy as np
import pandas as pd

COLUMNS = ['dim_id', 'dim_name', 'var_id', 'var_name', 'definition',
           'terms', 'excludes', 'example_yes', 'example_no', 'no_sub']

# 字段别名，中文键直接可用，避免使用者为了过校验先翻译一遍
FIELD_ALIASES = {
    'definition': ('definition', '定义', '说明', 'desc'),
    'terms': ('terms', '典型表述', '包含表述', '包含', 'keywords', '关键词'),
    'excludes': ('excludes', 'exclude', '排除项', '排除', '排他'),
    'example_yes': ('example_yes', '正例', 'example'),
    'example_no': ('example_no', '反例'),
    'no_sub': ('no_sub', '无二级', 'single'),
}

REQUIRED = ('definition', 'terms', 'excludes', 'example_yes', 'example_no')

_TERM_SPLIT = re.compile(r'[、，,;；/|\n]+')
_DIM_KEY = re.compile(r'^\s*(X\d+)\s*[:：]?\s*(.*)$')
_VAR_KEY = re.compile(r'^\s*(X\d+:\d+)\s*[:：]?\s*(.*)$')


def _as_terms(value):
    """统一成词列表。字符串按顿号逗号分号斜杠切，空串归空表。"""
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(v).strip() for v in value if str(v).strip()]
    text = str(value).strip()
    if not text:
        return []
    return [t.strip() for t in _TERM_SPLIT.split(text) if t.strip()]


def _parse_dim_key(key, i):
    text = str(key).strip()
    m = _DIM_KEY.match(text)
    if m:
        return m.group(1), (m.group(2).strip() or m.group(1))
    return 'X%d' % (i + 1), text or 'X%d' % (i + 1)


def _parse_var_key(key, dim_id, j):
    text = str(key).strip()
    m = _VAR_KEY.match(text)
    if m:
        return m.group(1), (m.group(2).strip() or m.group(1))
    return '%s:%d' % (dim_id, j + 1), text


def _var_fields(obj):
    """把单个二级变量的描述摊成规范字段。字符串当定义，列表当典型表述。"""
    if isinstance(obj, str):
        return {'definition': obj}
    if isinstance(obj, (list, tuple)):
        return {'terms': list(obj)}
    if not isinstance(obj, dict):
        raise TypeError('二级变量需要字典、字符串或词列表，收到 %r'
                        % type(obj).__name__)
    out = {}
    for canon, aliases in FIELD_ALIASES.items():
        for alias in aliases:
            if alias in obj:
                out[canon] = obj[alias]
                break
    return out


def _rows_from_dict(spec):
    rows = []
    for i, (dim_key, obj) in enumerate(spec.items()):
        dim_id, dim_name = _parse_dim_key(dim_key, i)
        if isinstance(obj, dict) and 'vars' in obj:
            if obj.get('name'):
                dim_name = str(obj['name'])
            if obj.get('dim_id'):
                dim_id = str(obj['dim_id'])
            inner = obj['vars']
            items = list(inner.items()) if isinstance(inner, dict) else list(enumerate(inner))
        elif isinstance(obj, (list, tuple)):
            items = list(enumerate(obj))
        elif isinstance(obj, dict):
            items = list(obj.items())
        else:
            raise TypeError('维度 %r 需要字典或列表，收到 %r' % (dim_key, type(obj).__name__))

        for j, (var_key, var_obj) in enumerate(items):
            if isinstance(var_obj, dict):
                var_id = str(var_obj.get('var_id') or '').strip()
                var_name = str(var_obj.get('name') or '').strip()
            else:
                var_id = var_name = ''
            if not var_id:
                var_id, auto_name = _parse_var_key(var_key, dim_id, j)
                var_name = var_name or auto_name
            fields = _var_fields(var_obj)
            rows.append({
                'dim_id': dim_id,
                'dim_name': dim_name,
                'var_id': var_id,
                'var_name': var_name,
                'definition': str(fields.get('definition') or '').strip(),
                'terms': _as_terms(fields.get('terms')),
                'excludes': _as_terms(fields.get('excludes')),
                'example_yes': str(fields.get('example_yes') or '').strip(),
                'example_no': str(fields.get('example_no') or '').strip(),
                'no_sub': bool(fields.get('no_sub') or False),
            })
    return rows


def _rows_from_frame(frame):
    missing = [c for c in ('dim_id', 'var_id') if c not in frame.columns]
    if missing:
        raise ValueError('长表缺少列：%s' % '、'.join(missing))
    frame = frame.copy()
    for col in COLUMNS:
        if col not in frame.columns:
            frame[col] = [] if col in ('terms', 'excludes') else ''
    frame['dim_name'] = frame.apply(
        lambda r: str(r['dim_name']).strip() if str(r['dim_name']).strip() else str(r['dim_id']), axis=1)
    frame['var_name'] = frame.apply(
        lambda r: str(r['var_name']).strip() if str(r['var_name']).strip() else str(r['var_id']), axis=1)
    frame['definition'] = frame['definition'].fillna('').astype(str).str.strip()
    frame['example_yes'] = frame['example_yes'].fillna('').astype(str).str.strip()
    frame['example_no'] = frame['example_no'].fillna('').astype(str).str.strip()
    frame['terms'] = frame['terms'].map(_as_terms)
    frame['excludes'] = frame['excludes'].map(_as_terms)
    frame['no_sub'] = frame['no_sub'].fillna(False).astype(bool)
    return frame[COLUMNS].to_dict('records')


def _validate(frame, min_sub, fields, strict):
    issues = []
    dup = frame['var_id'][frame['var_id'].duplicated()].tolist()
    if dup:
        issues.append('二级变量编号重复：%s' % '、'.join(sorted(set(dup))))

    for _, r in frame.iterrows():
        if ':' in r['var_id'] and r['var_id'].split(':')[0] != r['dim_id']:
            issues.append('%s 的编号前缀与所属维度 %s 不一致' % (r['var_id'], r['dim_id']))

    for dim_id, g in frame.groupby('dim_id', sort=False):
        no_sub = bool(g['no_sub'].any())
        n = len(g)
        if no_sub and n != 1:
            issues.append('维度 %s 标了无二级变量，却配了 %d 个，只能留一个' % (dim_id, n))
        elif not no_sub and n < min_sub:
            issues.append('维度 %s 只有 %d 个二级变量，少于 %d 个，得分会退化成粗粒度'
                          % (dim_id, n, min_sub))

    for _, r in frame.iterrows():
        for f in fields:
            value = r[f]
            empty = (len(value) == 0) if isinstance(value, list) else not str(value).strip()
            if empty:
                issues.append('%s 缺字段 %s' % (r['var_id'], f))
        if r['terms'] and r['excludes'] and set(r['terms']) == set(r['excludes']):
            issues.append('%s 的排除项与典型表述完全相同，等于全排除' % r['var_id'])

    if issues and strict:
        raise ValueError('变量表未通过校验：\n- ' + '\n- '.join(issues))
    return issues


def variable_table(spec, min_sub=3, fields=None, strict=True):
    """把维度表整理成规范长表并校验。

    Parameters
    ----------
    spec : dict or pandas.DataFrame
        ``{维度: {二级变量: {字段: 值}}}``。维度键可写 ``'X1'`` 或
        ``'X1 政策性质'``；二级变量键可写 ``'预测性'`` 或 ``'X1:1 预测性'``。
        也可以直接给已经规范化的长表。
    min_sub : int, default 3
        每个维度最少的二级变量个数。少于三个时该维得分退化成三档以内，
        曲面与阈值都会失真，所以默认拦住。
    fields : tuple of str, optional
        需要校验的字段子集，缺省校验五项：definition、terms、excludes、
        example_yes、example_no。
    strict : bool, default True
        校验不过时抛错。为 False 时照常返回，问题写进 ``attrs['issues']``。

    Returns
    -------
    pandas.DataFrame
        每个二级变量一行，列含 dim_id、dim_name、var_id、var_name、
        definition、terms、excludes、example_yes、example_no、no_sub。
        ``attrs`` 另记 dims、dim_names、var_order、n_dims、n_vars、
        schema_hash 与 issues。
    """
    if isinstance(spec, pd.DataFrame):
        rows = _rows_from_frame(spec)
    elif isinstance(spec, dict):
        if not spec:
            raise ValueError('维度表为空')
        rows = _rows_from_dict(spec)
    else:
        raise TypeError('spec 需要字典或 DataFrame，收到 %r' % type(spec).__name__)

    frame = pd.DataFrame(rows, columns=COLUMNS)
    check_fields = tuple(fields) if fields else REQUIRED
    unknown = [f for f in check_fields if f not in REQUIRED]
    if unknown:
        raise ValueError('fields 里有未知字段：%s' % '、'.join(unknown))

    issues = _validate(frame, min_sub, check_fields, strict)
    frame.attrs.update(_schema_attrs(frame))
    frame.attrs['issues'] = issues
    frame.attrs['min_sub'] = int(min_sub)
    return frame


def _schema_attrs(frame):
    dims = list(dict.fromkeys(frame['dim_id'].tolist()))
    names = dict(zip(frame['dim_id'], frame['dim_name']))
    return {
        'dims': dims,
        'dim_names': names,
        'var_order': frame['var_id'].tolist(),
        'n_dims': len(dims),
        'n_vars': int(len(frame)),
        'schema_hash': _hash_schema(frame),
    }


def _hash_schema(frame):
    payload = []
    for _, r in frame.iterrows():
        payload.append([r['dim_id'], r['var_id'], r['definition'],
                        list(r['terms']), list(r['excludes'])])
    text = json.dumps(payload, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]


def _coerce_schema(schema, min_sub=1, strict=False):
    """收下规范长表或原始字典，一律给回带 attrs 的长表。

    内部调用不再要求每维三个二级变量，那是给使用者的门槛，不是给
    index 与 surface 的。strict 默认 False，校验问题不阻断计算。
    """
    if isinstance(schema, pd.DataFrame) and set(COLUMNS) <= set(schema.columns):
        frame = schema.copy()
        frame.attrs.update(_schema_attrs(frame))
        frame.attrs.setdefault('issues', [])
        return frame
    return variable_table(schema, min_sub=min_sub, strict=strict)


def dims_of(schema):
    """维度顺序。"""
    schema = _coerce_schema(schema)
    return list(schema.attrs.get('dims') or list(dict.fromkeys(schema['dim_id'])))


def vars_of(schema, dim=None):
    """二级变量顺序，可按维度过滤。"""
    schema = _coerce_schema(schema)
    if dim is None:
        return schema['var_id'].tolist()
    return schema.loc[schema['dim_id'] == dim, 'var_id'].tolist()


def schema_hash(schema):
    schema = _coerce_schema(schema)
    return schema.attrs.get('schema_hash') or _hash_schema(schema)


def screen_dimensions(matrix, schema, min_coverage=0.2, max_coverage=0.98,
                      min_variance=0.01):
    """按样本覆盖率与方差给出留删建议。

    覆盖率取文档级：某维度在其二级变量上至少命中一个，该文档算覆盖。
    用文档级而不是格级，是因为格级覆盖率随该维变量个数波动，跨维度
    不可比。零命中维度直接建议剔除，接近全命中且几乎没有波动的维度
    只提示，不自动删，是否删要由研究设计决定。

    Parameters
    ----------
    matrix : DataFrame or array_like
        文档乘二级变量，值0或1，缺失留NaN。
    schema : DataFrame or dict
        :func:`variable_table` 的返回值或原始维度表。
    min_coverage, max_coverage, min_variance : float
        剔除、近似常量两条线与方差下限。

    Returns
    -------
    dict
        table 逐维指标，keep 保留清单，drop_zero 建议剔除，near_constant
        提示清单，notes 说明。
    """
    schema = _coerce_schema(schema)
    frame = matrix_frame(matrix, schema)
    rows = []
    for dim_id, g in schema.groupby('dim_id', sort=False):
        cols = [c for c in g['var_id'].tolist() if c in frame.columns]
        sub = frame[cols].astype('float64')
        score = sub.mean(axis=1, skipna=False)
        present = (score.fillna(0.0) > 0)
        cov_doc = float(present.mean()) if len(frame) else np.nan
        cells = sub.to_numpy(dtype='float64')
        cov_cell = float(np.nanmean(cells)) if cells.size else np.nan
        std = float(np.nanstd(score.to_numpy(dtype='float64'))) if len(frame) else np.nan
        mean = float(np.nanmean(score.to_numpy(dtype='float64'))) if len(frame) else np.nan

        if np.isfinite(cov_doc) and cov_doc < min_coverage:
            verdict, reason = 'zero_variance', '文档覆盖率 %.2f 低于 %.2f，该维在全样本近乎不出现' % (cov_doc, min_coverage)
        elif np.isfinite(cov_doc) and cov_doc >= max_coverage and np.isfinite(std) and std < min_variance:
            verdict, reason = 'near_constant', '文档覆盖率 %.2f 且标准差 %.3f，几乎没有区分度' % (cov_doc, std)
        elif not np.isfinite(cov_doc):
            verdict, reason = 'unknown', '该维没有可用列'
        else:
            verdict, reason = 'keep', ''

        rows.append({
            'dim_id': dim_id,
            'dim_name': g['dim_name'].iloc[0],
            'n_vars': len(cols),
            'coverage_doc': cov_doc,
            'coverage_cell': cov_cell,
            'mean_score': mean,
            'std_score': std,
            'verdict': verdict,
            'reason': reason,
        })

    table = pd.DataFrame(rows)
    keep = table.loc[table['verdict'] == 'keep', 'dim_id'].tolist()
    drop_zero = table.loc[table['verdict'] == 'zero_variance', 'dim_id'].tolist()
    near = table.loc[table['verdict'] == 'near_constant', 'dim_id'].tolist()

    notes = []
    if drop_zero:
        notes.append('%d 个维度全样本零命中，建议剔除：%s' % (len(drop_zero), '、'.join(drop_zero)))
    if near:
        notes.append('%d 个维度接近常量，是否剔除由研究设计决定：%s' % (len(near), '、'.join(near)))
    if not drop_zero and not near:
        notes.append('所有维度都有区分度，无需剔除')

    return {
        'table': table,
        'keep': keep,
        'drop_zero': drop_zero,
        'near_constant': near,
        'notes': notes,
    }


def matrix_frame(matrix, schema):
    """把矩阵统一成以 var_id 为列、doc_id 为行的 DataFrame。

    ndarray 按 schema 的变量顺序补列名。缺列直接报错，不静默补零，
    否则零方差与指数都会在不知情的情况下算错。
    """
    schema = _coerce_schema(schema)
    order = schema['var_id'].tolist()
    if isinstance(matrix, pd.DataFrame):
        frame = matrix.copy()
        missing = [c for c in order if c not in frame.columns]
        if missing:
            raise ValueError('矩阵缺列：%s' % '、'.join(missing[:8]))
        extra = [c for c in frame.columns if c not in order]
        if extra:
            raise ValueError('矩阵多出变量表里没有的列：%s' % '、'.join(map(str, extra[:8])))
        return frame[order]
    arr = np.asarray(matrix)
    if arr.ndim != 2:
        raise ValueError('矩阵需要二维，收到 %d 维' % arr.ndim)
    if arr.shape[1] != len(order):
        raise ValueError('矩阵有 %d 列，变量表有 %d 个二级变量' % (arr.shape[1], len(order)))
    return pd.DataFrame(arr, columns=order)