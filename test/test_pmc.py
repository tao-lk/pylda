# -*- coding: utf-8 -*-
"""pmc 包的公式与行为测试。

断言都对着手算结果或原文献刊出的数字写，不拿实现自己的输出当标准。
Estrada 2011 表5 的十维得分直接抄进测试：X1 有七个二级变量、X5 有八
个，用 6/7 与 5/8 反算 0.86 与 0.62，能同时校验分母取的是该维全部
二级变量，而不是固定十等分。
"""

import json

import numpy as np
import pandas as pd
import pytest

from pylda import pmc


def _small_schema(dims=3, vars_per_dim=3):
    spec = {}
    for i in range(1, dims + 1):
        inner = {}
        for j in range(1, vars_per_dim + 1):
            vid = 'X%d:%d' % (i, j)
            inner[vid] = {'definition': '%s 的定义' % vid,
                          'terms': '词%d%d' % (i, j),
                          'excludes': '排%d%d' % (i, j),
                          'example_yes': '正例%d%d' % (i, j),
                          'example_no': '反例%d%d' % (i, j)}
        spec['X%d 维度%d' % (i, i)] = {'name': '维度%d' % i, 'vars': inner}
    return spec


def _estrada_schema():
    """十维，二级变量个数照表4：7、6、6、6、8、3、3、8、3、1。"""
    counts = [7, 6, 6, 6, 8, 3, 3, 8, 3, 1]
    spec = {}
    for i, n in enumerate(counts, start=1):
        inner = {}
        for j in range(1, n + 1):
            vid = 'X%d:%d' % (i, j)
            inner[vid] = {'definition': '变量 %s' % vid, 'terms': '甲%d%d' % (i, j),
                          'excludes': '乙%d%d' % (i, j),
                          'example_yes': '有', 'example_no': '无',
                          'no_sub': n == 1}
        spec['X%d' % i] = {'name': '一级%d' % i, 'vars': inner}
    return spec


def _estrada_matrix(counts_per_doc):
    """按每维命中个数造 0/1 矩阵，命中排在前，不命中排在后。"""
    schema = pmc.variable_table(_estrada_schema(), min_sub=1)
    rows = {}
    for k, counts in enumerate(counts_per_doc, start=1):
        row = {}
        for dim, n_hit in zip(schema['dim_id'].unique(), counts):
            cols = schema.loc[schema['dim_id'] == dim, 'var_id'].tolist()
            for pos, col in enumerate(cols):
                row[col] = 1 if pos < n_hit else 0
        rows['P%d' % k] = row
    return pd.DataFrame(rows).T.reindex(columns=schema['var_id'])


def test_variable_table_parses_dict():
    schema = pmc.variable_table(_small_schema())
    assert schema.attrs['n_dims'] == 3
    assert schema.attrs['n_vars'] == 9
    assert schema.attrs['dims'] == ['X1', 'X2', 'X3']
    assert schema.attrs['dim_names']['X2'] == '维度2'
    assert schema.attrs['issues'] == []
    assert schema.loc[schema['var_id'] == 'X1:2', 'terms'].iloc[0] == ['词12']


def test_variable_table_hash_changes_with_terms():
    a = pmc.variable_table(_small_schema())
    spec = _small_schema()
    spec['X1 维度1']['vars']['X1:1']['terms'] = '改过的词'
    b = pmc.variable_table(spec)
    assert pmc.schema_hash(a) != pmc.schema_hash(b)
    assert pmc.schema_hash(a) == pmc.schema_hash(pmc.variable_table(_small_schema()))


def test_variable_table_rejects_missing_field():
    spec = _small_schema()
    del spec['X1 维度1']['vars']['X1:1']['excludes']
    with pytest.raises(ValueError, match='缺字段'):
        pmc.variable_table(spec)


def test_variable_table_min_sub():
    spec = _small_schema()
    spec['X1 维度1']['vars'] = {'X1:1': spec['X1 维度1']['vars']['X1:1']}
    with pytest.raises(ValueError, match='少于 3 个'):
        pmc.variable_table(spec, min_sub=3)
    ok = pmc.variable_table(spec, min_sub=1)
    assert len(ok) == 7


def test_variable_table_from_frame_roundtrip():
    schema = pmc.variable_table(_small_schema())
    again = pmc.variable_table(schema)
    assert pmc.schema_hash(schema) == pmc.schema_hash(again)


def test_normalize_fullwidth():
    assert pmc.normalize('（Ａ）补贴\u3000标准') == '(A)补贴 标准'


def test_lexicon_longest_match_wins():
    schema = pmc.variable_table(_small_schema())
    res = pmc.lexicon_encode(['按补贴标准执行'], schema,
                             terms={'X1:1': ['补贴', '补贴标准']})
    row = res['long'].query("var_id == 'X1:1'").iloc[0]
    assert row['value'] == 1
    assert row['evidence'] == '补贴标准'
    assert row['n_hits'] == 1


def test_lexicon_ascii_boundary():
    schema = pmc.variable_table(_small_schema())
    res = pmc.lexicon_encode(['part of the article', 'the art show'], schema,
                             terms={'X1:1': ['art']})
    vals = res['long'].query("var_id == 'X1:1'")['value'].tolist()
    assert vals == [0, 1]


def test_lexicon_negation_only_for_stance():
    schema = pmc.variable_table(_small_schema())
    text = ['不给予补贴']
    mention = pmc.lexicon_encode(text, schema, terms={'X1:1': ['补贴']},
                                 measure='mention', negate=True)
    stance = pmc.lexicon_encode(text, schema, terms={'X1:1': ['补贴']},
                                measure='stance', negate=True)
    assert mention['long'].query("var_id == 'X1:1'")['value'].iloc[0] == 1
    assert stance['long'].query("var_id == 'X1:1'")['value'].iloc[0] == 0


def test_lexicon_zero_hit_note():
    schema = pmc.variable_table(_small_schema())
    res = pmc.lexicon_encode(['全部无关'], schema)
    assert any('零命中' in n for n in res['notes'])
    assert (res['long']['value'] == 0).all()


def test_manual_sheet_and_check():
    schema = pmc.variable_table(_small_schema())
    sheet = pmc.manual_sheet(schema, ['d1', 'd2'], coders=('a', 'b'))
    assert len(sheet) == 2 * 9 * 2
    blank = pmc.manual_check(sheet, schema)
    assert '还有 18 个判定单元未填' in blank['notes'][0]

    filled = sheet.copy()
    filled['value'] = 1
    filled['evidence'] = '证据'
    assert pmc.manual_check(filled, schema)['ok']

    no_ev = filled.copy()
    no_ev.loc[0, 'evidence'] = ''
    report = pmc.manual_check(no_ev, schema)
    assert not report['ok']
    assert any('没有证据句' in s for s in report['issues'])

    bad_val = filled.copy()
    bad_val['value'] = 2
    with pytest.raises(ValueError, match='只接受 0 与 1'):
        pmc.make_long(bad_val, schema=schema)


def test_make_long_rejects_bad_method_and_measure():
    base = {'doc_id': 'd', 'var_id': 'X1:1', 'value': 1}
    with pytest.raises(ValueError, match='method 只接受'):
        pmc.make_long([dict(base, method='human')])
    with pytest.raises(ValueError, match='measure 只接受'):
        pmc.make_long([dict(base, method='manual', measure='feeling')])


def test_llm_parse_tolerates_fence_and_chatter():
    raw = '好的，结果如下：\n```json\n{"items":[{"var_id":"X1:1","value":1,"evidence":"补贴"}]}\n```'
    items = pmc.parse_llm_output(raw)
    assert len(items) == 1 and items[0]['var_id'] == 'X1:1'
    assert pmc.parse_llm_output('完全不是JSON') == []


def test_llm_validate_items():
    schema = pmc.variable_table(_small_schema())
    items = [{'var_id': 'X1:1', 'value': 1, 'evidence': '句子'},
             {'var_id': 'X1:2', 'value': 2, 'evidence': ''},
             {'var_id': 'X9:9', 'value': 1, 'evidence': '句子'}]
    res = pmc.validate_items(items, schema, strict=False)
    assert set(res['clean']) == {'X1:1'}
    assert len(res['invalid']) == 2
    assert len(res['missing']) == 8
    with pytest.raises(ValueError, match='不合格'):
        pmc.validate_items(items, schema, strict=True)


def _stub_backend(text_terms, bad_evidence_var=None):
    def backend(messages, **kwargs):
        body = messages[-1]['content'].split('【文本】', 1)[-1]
        items = []
        for var, term in text_terms.items():
            hit = term in body
            items.append({'var_id': var, 'value': 1 if hit else 0,
                          'evidence': term if hit else '', 'confidence': 0.9})
        if bad_evidence_var:
            items[0] = {'var_id': bad_evidence_var, 'value': 1,
                        'evidence': '原文里没有这句', 'confidence': 0.9}
        return json.dumps({'items': items}, ensure_ascii=False)

    return backend


def test_llm_encode_marks_unverified_evidence():
    schema = pmc.variable_table(_small_schema())
    terms = {v: t[0] for v, t in zip(schema['var_id'], schema['terms'])}
    backend = _stub_backend(terms, bad_evidence_var='X1:1')
    res = pmc.llm_encode({'d1': '给予补贴'}, schema, backend)
    assert len(res['long']) == 9
    row = res['long'].query("var_id == 'X1:1'").iloc[0]
    assert row['value'] == 1
    assert bool(row['verified']) is False
    assert '证据未在原文找到' in row['note']
    assert res['summary'].iloc[0]['n_unverified'] == 1


def test_llm_encode_flags_missing_items():
    schema = pmc.variable_table(_small_schema())

    def backend(messages, **kwargs):
        return json.dumps({'items': [{'var_id': 'X1:1', 'value': 0, 'evidence': ''}]})

    res = pmc.llm_encode(['无关文本'], schema, backend)
    assert len(res['missing']) == 8
    assert len(res['long']) == 1


def test_llm_stability_across_runs():
    schema = pmc.variable_table(_small_schema())
    calls = {'n': 0}

    def backend(messages, **kwargs):
        calls['n'] += 1
        value = 1 if calls['n'] % 2 else 0
        return json.dumps({'items': [{'var_id': 'X1:1', 'value': value,
                                      'evidence': '句子' if value else ''}]})

    res = pmc.llm_encode(['句子'], schema, backend, runs=2)
    stab = pmc.llm_stability(res['long'])
    assert stab['overall'] == pytest.approx(0.5)
    assert stab['n_unstable'] == 1


def test_llm_parse_bare_array():
    """glm-4-flash 会直接吐裸数组，不包 items，这条路径必须能读全。"""
    schema = pmc.variable_table(_small_schema())
    raw = json.dumps([{'var_id': 'X1:1', 'value': 1, 'evidence': '句子'},
                      {'var_id': 'X1:2', 'value': 0, 'evidence': ''}])
    items = pmc.parse_llm_output(raw)
    assert len(items) == 2

    def backend(messages, **kwargs):
        return raw

    res = pmc.llm_encode(['句子'], schema, backend)
    assert len(res['long']) == 2
    assert len(res['missing']) == 7


def _three_method_long(schema, manual, lex, llm):
    rows = []
    var = schema['var_id'].iloc[0]
    for method, value in (('manual', manual), ('lexicon', lex), ('llm', llm)):
        if value is None:
            continue
        rows.append({'doc_id': 'd1', 'var_id': var, 'method': method, 'value': value,
                     'measure': 'mention'})
    return pmc.make_long(rows, schema=schema)


def test_consensus_rules():
    schema = pmc.variable_table(_small_schema())
    majority = pmc.consensus(_three_method_long(schema, 1, 1, 0), schema=schema)
    var = schema['var_id'].iloc[0]
    assert int(majority['matrix'].loc['d1', var]) == 1

    tie = pmc.consensus(_three_method_long(schema, None, 1, 0), schema=schema)
    assert pd.isna(tie['matrix'].loc['d1', var])
    assert len(tie['pending']) == 1
    assert tie['pending']['reason'].iloc[0] == '平票且无人工可回退'

    tie_manual = pmc.consensus(_three_method_long(schema, 0, 1, 1), schema=schema)
    assert int(tie_manual['matrix'].loc['d1', var]) == 1
    assert tie_manual['provenance']['source'].iloc[0] == 'majority'

    first = pmc.consensus(_three_method_long(schema, 0, 1, 1), rule='manual_first',
                          schema=schema)
    assert int(first['matrix'].loc['d1', var]) == 0

    any_one = pmc.consensus(_three_method_long(schema, 0, 0, 1), rule='any_one',
                            schema=schema)
    assert int(any_one['matrix'].loc['d1', var]) == 1

    strict = pmc.consensus(_three_method_long(schema, 1, 1, 0), rule='strict',
                           schema=schema)
    assert pd.isna(strict['matrix'].loc['d1', var])


def test_consensus_refuses_mixed_measure():
    schema = pmc.variable_table(_small_schema())
    rows = [{'doc_id': 'd1', 'var_id': 'X1:1', 'method': 'manual', 'value': 1,
             'measure': 'mention'},
            {'doc_id': 'd1', 'var_id': 'X1:1', 'method': 'llm', 'value': 1,
             'measure': 'stance'}]
    with pytest.raises(ValueError, match='两种口径'):
        pmc.consensus(pmc.make_long(rows, schema=schema), schema=schema)


def test_to_matrix_keeps_missing_by_default():
    schema = pmc.variable_table(_small_schema())
    rows = [{'doc_id': 'd1', 'var_id': 'X1:1', 'method': 'manual', 'value': 1}]
    long = pmc.make_long(rows, schema=schema)
    mat = pmc.to_matrix(long, method='manual', schema=schema)
    assert int(mat.loc['d1', 'X1:1']) == 1
    assert pd.isna(mat.loc['d1', 'X1:2'])
    filled = pmc.to_matrix(long, method='manual', schema=schema, fill=0)
    assert filled.attrs['filled'] == 8
    assert int(filled.loc['d1', 'X1:2']) == 0


def test_score_table_missing_modes():
    schema = pmc.variable_table(_small_schema())
    cols = schema['var_id'].tolist()
    values = [1, 0, pd.NA] + [0] * 6
    mat = pd.DataFrame([values], index=pd.Index(['d1'], name='doc_id'), columns=cols)
    zero = pmc.score_table(mat, schema, missing='zero')
    row = zero.query("dim_id == 'X1'").iloc[0]
    assert row['score'] == pytest.approx(1 / 3)
    assert row['imputed'] == 1
    assert row['complete'] is False or row['complete'] == False

    nan = pmc.score_table(mat, schema, missing='nan')
    assert np.isnan(nan.query("dim_id == 'X1'")['score'].iloc[0])

    partial = pmc.score_table(mat, schema, missing='partial')
    assert partial.query("dim_id == 'X1'")['score'].iloc[0] == pytest.approx(0.5)


def test_estrada_dimension_means_match_table5():
    counts = [6, 5, 3, 5, 5, 3, 3, 5, 3, 0]
    mat = _estrada_matrix([counts])
    schema = pmc.variable_table(_estrada_schema(), min_sub=1)
    scores = pmc.score_table(mat, schema)
    got = [round(v, 2) for v in scores['score'].tolist()]
    assert got == [0.86, 0.83, 0.50, 0.83, 0.62, 1.00, 1.00, 0.62, 1.00, 0.00]


def test_estrada_index_is_sum_of_dimension_scores():
    published = {
        'P1': [0.86, 0.83, 0.50, 0.83, 0.62, 1.00, 1.00, 0.62, 1.00, 0.00],
        'P2': [0.43, 0.67, 0.50, 0.67, 0.25, 1.00, 0.67, 0.62, 1.00, 1.00],
        'P3': [0.43, 0.67, 0.00, 0.33, 0.12, 1.00, 0.00, 0.50, 1.00, 1.00],
    }
    rows = []
    for doc, vals in published.items():
        for i, v in enumerate(vals, start=1):
            rows.append({'doc_id': doc, 'dim_id': 'X%d' % i, 'score': v})
    scores = pd.DataFrame(rows)
    idx = pmc.pmc_index(scores).set_index('doc_id')
    for doc, vals in published.items():
        assert idx.loc[doc, 'pmc'] == pytest.approx(sum(vals))
    # 原文 Total 行写的是 7、7、4，与表5 十个得分之和 7.26、6.84、5.06 不等，
    # 属原文自身的口径不一致，这里不照着抄，只锁公式
    assert idx.loc['P1', 'pmc'] == pytest.approx(7.26, abs=0.02)


def test_grade_uses_ratio_not_raw_sum():
    idx = pd.DataFrame({'doc_id': ['a', 'b', 'c'], 'pmc': [9.0, 7.5, 4.0],
                        'n_dims': [10, 10, 10]})
    g = pmc.grade(idx).set_index('doc_id')
    assert g.loc['a', 'grade'] == 'perfect'
    assert g.loc['b', 'grade'] == 'good'
    assert g.loc['c', 'grade'] == 'low'
    assert g.loc['c', 'ratio'] == pytest.approx(0.4)
    raw = pmc.grade(idx, scale='0-10').set_index('doc_id')
    assert raw.loc['b', 'grade'] == 'good'
    custom = pmc.grade(idx, thresholds={'高': 0.7, '低': -1.0}).set_index('doc_id')
    assert custom.loc['a', 'grade'] == '高'


def test_surface_fills_by_column():
    scores = pd.DataFrame({
        'doc_id': ['d1'] * 9,
        'dim_id': ['X%d' % i for i in range(1, 10)],
        'score': [float(i) for i in range(1, 10)],
    })
    res = pmc.surface(scores)
    assert res['grid'].shape == (1, 3, 3)
    assert np.allclose(res['grid'][0], [[1, 4, 7], [2, 5, 8], [3, 6, 9]])
    order = ['X%d' % i for i in range(1, 10)]
    shifted = pmc.surface(scores, order=order[::-1])
    assert np.allclose(shifted['grid'][0], [[9, 6, 3], [8, 5, 2], [7, 4, 1]])


def test_surface_requires_nine_dims():
    schema = pmc.variable_table(_small_schema())
    mat = pmc.to_matrix(
        pmc.make_long([{'doc_id': 'd1', 'var_id': 'X1:1', 'method': 'manual',
                        'value': 1}], schema=schema), method='manual', schema=schema, fill=0)
    scores = pmc.score_table(mat, schema)
    with pytest.raises(ValueError, match='九个'):
        pmc.surface(scores)


def test_polarity_and_concavity():
    def make(vals, doc='d1'):
        return pd.DataFrame({
            'doc_id': [doc] * 9,
            'dim_id': ['X%d' % i for i in range(1, 10)],
            'score': [float(v) for v in vals],
        })

    flat = pmc.surface_gap(make([0.5] * 9))
    assert flat['gap'].iloc[0] == pytest.approx(0.0)

    high = pmc.polarity(make([1.0] * 9))
    assert high['balance'].iloc[0] == pytest.approx(1.0)
    assert high['side'].iloc[0] == '偏有'

    dip = [1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0]
    con = pmc.concavity(make(dip))
    assert con['concavity'].iloc[0] > 0
    assert con['shape'].iloc[0] == '塌陷'

    peak = pmc.concavity(make([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]))
    assert peak['concavity'].iloc[0] < 0
    assert peak['shape'].iloc[0] == '凸起'


def test_alpha_matches_hand_computation():
    wide = pd.DataFrame({'a': [1, 1, 1, 1, 0, 0, 0, 0, 1, 1],
                         'b': [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]})
    res = pmc.alpha(wide)
    # 20 个配对判定里 4 个不一致，n1=18、n2=2，Do=0.2、De=1-2*18*2/20/19=0.8105
    assert res['alpha'] == pytest.approx(0.62, abs=1e-9)
    assert res['n_values'] == 20

    flipped = pd.DataFrame({'a': [1] * 10, 'b': [0] * 10})
    assert pmc.alpha(flipped)['alpha'] == pytest.approx(-0.9)

    single = pd.DataFrame({'a': [1, 1], 'b': [1, 1]})
    assert np.isnan(pmc.alpha(single)['alpha'])

    wide2 = pd.DataFrame({'a': [1, 1, 0, 0], 'b': [1, 0, 1, 0]})
    assert pmc.alpha(wide2)['alpha'] == pytest.approx(0.125)


def test_alpha_ordinal_runs():
    rng = np.random.default_rng(42)
    wide = pd.DataFrame(rng.integers(1, 6, size=(20, 3)),
                        columns=['a', 'b', 'c'])
    res = pmc.alpha(wide, level='ordinal')
    assert -1.0 <= res['alpha'] <= 1.0


def _perfect_long(schema):
    rows = []
    for var in schema['var_id']:
        for method in ('manual', 'lexicon'):
            rows.append({'doc_id': 'd1', 'var_id': var, 'method': method, 'value': 1})
    return pmc.make_long(rows, schema=schema)


def _mixed_long(schema, flip=()):
    """人工与词典完全一致、正负各半的多格子长表，避免边际退化。"""
    rows = []
    for i, var in enumerate(schema['var_id']):
        value = i % 2
        rows.append({'doc_id': 'd1', 'var_id': var, 'method': 'manual', 'value': value})
        rows.append({'doc_id': 'd1', 'var_id': var, 'method': 'lexicon',
                     'value': 1 - value if 'lexicon' in flip else value})
        rows.append({'doc_id': 'd1', 'var_id': var, 'method': 'llm',
                     'value': 1 - value if 'llm' in flip else value})
    return pmc.make_long(rows, schema=schema)


def test_compare_perfect_and_inverted():
    schema = pmc.variable_table(_small_schema())
    res = pmc.compare(_mixed_long(schema), truth='manual', machine=('lexicon',))
    row = res['table'].iloc[0]
    assert row['f1'] == pytest.approx(1.0)
    assert row['kappa'] == pytest.approx(1.0)
    assert row['fp'] == 0 and row['fn'] == 0
    assert len(res['mismatch']) == 0

    inv = pmc.compare(_mixed_long(schema, flip=('llm',)), truth='manual',
                      machine=('llm',))
    row = inv['table'].iloc[0]
    assert row['precision'] == pytest.approx(0.0)
    assert row['recall'] == pytest.approx(0.0)
    # 九格正负不齐，完全反判时 kappa 落到 -0.98 而不是 -1，边际不齐就该如此
    assert row['kappa'] < -0.9

    both = pmc.compare(_mixed_long(schema, flip=('llm',)), truth='manual',
                       machine=('lexicon', 'llm'))
    assert set(both['table']['method']) == {'lexicon', 'llm'}
    assert set(both['pairwise'].columns) == {'a', 'b', 'n_cells', 'agree'}


def test_compare_degenerate_marginals_gives_nan_kappa():
    """全部记1时 kappa 无定义，返回缺失而不是编一个数。"""
    schema = pmc.variable_table(_small_schema())
    res = pmc.compare(_perfect_long(schema), truth='manual', machine=('lexicon',))
    assert res['table'].iloc[0]['f1'] == pytest.approx(1.0)
    assert np.isnan(res['table'].iloc[0]['kappa'])


def test_agreement_table_by_dim():
    schema = pmc.variable_table(_small_schema())
    long = _perfect_long(schema)
    table = pmc.agreement_table(long, by='dim_id')
    assert len(table) == 3
    assert (table['manual~lexicon'] == 1.0).all()


def test_review_queue_picks_conflicts():
    schema = pmc.variable_table(_small_schema())
    rows = [{'doc_id': 'd1', 'var_id': 'X1:1', 'method': 'manual', 'value': 1},
            {'doc_id': 'd1', 'var_id': 'X1:1', 'method': 'lexicon', 'value': 1},
            {'doc_id': 'd1', 'var_id': 'X1:1', 'method': 'llm', 'value': 0},
            {'doc_id': 'd1', 'var_id': 'X1:2', 'method': 'manual', 'value': 0},
            {'doc_id': 'd1', 'var_id': 'X1:2', 'method': 'lexicon', 'value': 0},
            {'doc_id': 'd1', 'var_id': 'X1:2', 'method': 'llm', 'value': 0}]
    queue = pmc.review_queue(pmc.make_long(rows, schema=schema), schema=schema)
    assert len(queue) == 1
    assert queue['var_id'].iloc[0] == 'X1:1'
    assert '词典与LLM相反' in queue['reasons'].iloc[0]


def test_screen_dimensions_flags_zero_variance():
    schema = pmc.variable_table(_small_schema())
    mat = pd.DataFrame(0, index=['d1', 'd2'], columns=schema['var_id'])
    mat.loc['d1', 'X1:1'] = 1
    res = pmc.screen_dimensions(mat, schema)
    assert 'X2' in res['drop_zero'] and 'X3' in res['drop_zero']
    assert 'X1' in res['keep']


def test_only_lexicon_path_can_finish():
    """只做词典法也要能一路算到曲面。"""
    schema = pmc.variable_table(_small_schema())
    lex = pmc.lexicon_encode({'d1': '词11 与 词21'}, schema)
    cons = pmc.consensus(lex['long'], schema=schema)
    scores = pmc.score_table(cons['matrix'], schema)
    idx = pmc.pmc_index(scores)
    assert idx['pmc'].iloc[0] == pytest.approx(2 / 3)


def test_plots_write_files(tmp_path):
    schema = pmc.variable_table(_small_schema(dims=9))
    mat = pd.DataFrame(1, index=['d1', 'd2'], columns=schema['var_id'])
    scores = pmc.score_table(mat, schema)
    idx = pmc.pmc_index(scores)
    res = pmc.compare(_mixed_long(pmc.variable_table(_small_schema())),
                      truth='manual', machine=('lexicon', 'llm'))
    figures = {
        'surface.png': pmc.plot_surface(scores, doc='d1'),
        'scores.png': pmc.plot_scores(scores),
        'index.png': pmc.plot_pmc(idx),
        'compare.png': pmc.plot_compare(res),
    }
    for name, (fig, ax) in figures.items():
        assert ax is not None
        fig.savefig(tmp_path / name, dpi=120, bbox_inches='tight')
        assert (tmp_path / name).stat().st_size > 1000


def test_plot_surface3d_carries_table_and_grade(tmp_path):
    """三维曲面必须自带九维分表与指数等级，读者不另翻表就能下判断。"""
    schema = pmc.variable_table(_small_schema(dims=9))
    mat = pd.DataFrame(1, index=['d1'], columns=schema['var_id'])
    scores = pmc.score_table(mat, schema)
    fig, ax = pmc.plot_surface3d(scores, doc='d1')
    assert hasattr(ax, 'plot_surface')
    # 分表是另一根二维轴，画布上至少两轴
    assert len(fig.axes) >= 2
    texts = [t.get_text() for a in fig.axes for t in a.texts]
    assert any(t.startswith('X1') for t in texts)
    # 指数与等级写在标题下行的副标题里，不在分表底部重复
    heads = [t.get_text() for t in fig.texts]
    assert any('PMC' in t for t in heads)
    fig.savefig(tmp_path / 'surface3d.png', dpi=110, bbox_inches='tight')
    assert (tmp_path / 'surface3d.png').stat().st_size > 5000


def test_plot_surface3d_borrowed_axis_returns_it():
    """嵌进别人画布时按给定轴画，不另建画布。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    schema = pmc.variable_table(_small_schema(dims=9))
    mat = pd.DataFrame(1, index=['d1'], columns=schema['var_id'])
    scores = pmc.score_table(mat, schema)
    fig = plt.figure(figsize=(4.6, 4.2))
    ax = fig.add_subplot(111, projection='3d')
    out_fig, out_ax = pmc.plot_surface3d(scores, doc='d1', ax=ax, table=False)
    assert out_ax is ax and out_fig is fig
    plt.close(fig)


def test_plot_surface3d_rejects_planar_axis():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    schema = pmc.variable_table(_small_schema(dims=9))
    mat = pd.DataFrame(1, index=['d1'], columns=schema['var_id'])
    scores = pmc.score_table(mat, schema)
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match='三维轴'):
        pmc.plot_surface3d(scores, doc='d1', ax=ax)
    plt.close(fig)


def test_plot_surface3d_faceted_shares_one_colorbar(tmp_path):
    """四份政策拼成两列，共享一条色条与同一 z 轴刻度。"""
    schema = pmc.variable_table(_small_schema(dims=9))
    docs = ['d1', 'd2', 'd3', 'd4']
    mat = pd.DataFrame(1, index=docs, columns=schema['var_id'])
    mat.iloc[1, :4] = 0
    mat.iloc[2, 4:7] = 0
    mat.iloc[3, 7:] = 0
    scores = pmc.score_table(mat, schema)
    fig, axes = pmc.plot_surface3d(scores, faceted=True)
    assert isinstance(axes, list) and len(axes) == 4
    assert all(hasattr(a, 'plot_surface') for a in axes)
    for a in axes:
        assert a.get_zlim() == pytest.approx((-0.02, 1.02))
    # 四格共用一条色条
    bars = [a for a in fig.axes if getattr(a, 'get_ylabel', None) and a not in axes]
    assert len(bars) == 1
    fig.savefig(tmp_path / 'facet.png', dpi=100, bbox_inches='tight')
    assert (tmp_path / 'facet.png').stat().st_size > 5000


def test_plot_surface3d_view_presets():
    """视角预设改俯仰，显式传值优先于预设。"""
    schema = pmc.variable_table(_small_schema(dims=9))
    mat = pd.DataFrame(1, index=['d1'], columns=schema['var_id'])
    scores = pmc.score_table(mat, schema)
    _, ax_iso = pmc.plot_surface3d(scores, doc='d1', table=False, view='iso')
    _, ax_top = pmc.plot_surface3d(scores, doc='d1', table=False, view='top')
    assert ax_iso.elev != ax_top.elev
    _, ax_given = pmc.plot_surface3d(scores, doc='d1', table=False, elev=20.0)
    assert ax_given.elev == pytest.approx(20.0)


def test_plot_surface3d_marks_every_vertex_with_its_id():
    """九个格点都要挂维度编号，曲面与左栏分表才连得起来。"""
    schema = pmc.variable_table(_small_schema(dims=9))
    mat = pd.DataFrame(1, index=['d1'], columns=schema['var_id'])
    scores = pmc.score_table(mat, schema)
    _, ax = pmc.plot_surface3d(scores, doc='d1')
    tags = [t.get_text() for t in ax.texts]
    assert sorted(tags) == ['X%d' % i for i in range(1, 10)]


def test_plot_surface3d_faceted_labels_values_by_default():
    """拼版每格没有分表，格点默认带分值，且排成两行不横向挤压。"""
    schema = pmc.variable_table(_small_schema(dims=9))
    docs = ['d1', 'd2']
    mat = pd.DataFrame(1, index=docs, columns=schema['var_id'])
    scores = pmc.score_table(mat, schema)
    _, axes = pmc.plot_surface3d(scores, faceted=True)
    for ax in axes:
        tags = [t.get_text() for t in ax.texts]
        assert len(tags) == 9
        assert all('\n' in t for t in tags)
        assert sorted(t.split('\n')[0] for t in tags) == ['X%d' % i for i in range(1, 10)]


def test_plot_surface_rejects_short_schema():
    schema = pmc.variable_table(_small_schema())
    mat = pd.DataFrame(1, index=['d1'], columns=schema['var_id'])
    scores = pmc.score_table(mat, schema)
    with pytest.raises(ValueError, match='九个'):
        pmc.plot_surface(scores)


def test_plot_pmc_ref_lines_scale_by_dims():
    """分级线按维度数换算到指数刻度，硬画 0.9/0.7/0.5 会全挤在原点。"""
    schema = pmc.variable_table(_small_schema(dims=9))
    mat = pd.DataFrame(1, index=['d1'], columns=schema['var_id'])
    idx = pmc.pmc_index(pmc.score_table(mat, schema))
    _, ax = pmc.plot_pmc(idx)
    xs = sorted(round(float(line.get_xdata()[0]), 2) for line in ax.get_lines())
    assert xs == [4.5, 6.3, 8.1]


def test_plot_pmc_ref_lines_off_when_dims_mix():
    """维度数不一致时阈值对不上同一刻度，宁可不画。"""
    schema = pmc.variable_table(_small_schema(dims=9))
    mat = pd.DataFrame(1, index=['d1', 'd2'], columns=schema['var_id'])
    idx = pmc.pmc_index(pmc.score_table(mat, schema))
    idx.loc[idx.index[1], 'n_dims'] = 12
    _, ax = pmc.plot_pmc(idx)
    assert list(ax.get_lines()) == []


def test_plot_tick_labels_carry_cjk_font():
    """刻度标签不吃 rcParams，必须逐个体挂字体，否则中文出方块。"""
    from pylda.pmc._plot import _font

    family = _font(8).get_family()[0]
    schema = pmc.variable_table(_small_schema(dims=9))
    mat = pd.DataFrame(1, index=['d1'], columns=schema['var_id'])
    scores = pmc.score_table(mat, schema)
    idx = pmc.pmc_index(scores)
    for _, ax in (pmc.plot_surface(scores, doc='d1'), pmc.plot_scores(scores),
                  pmc.plot_pmc(idx)):
        labels = list(ax.get_xticklabels()) + list(ax.get_yticklabels())
        assert labels
        for lab in labels:
            assert lab.get_fontproperties().get_family()[0] == family


def test_plot_scores_marks_missing_cells():
    """缺值在双向色阶上是白色，与 0.5 分不开，必须另打标记。"""
    schema = pmc.variable_table(_small_schema(dims=9))
    mat = pd.DataFrame(1, index=['d1'], columns=schema['var_id'])
    scores = pmc.score_table(mat, schema, missing='partial')
    scores.loc[:2, 'score'] = np.nan
    _, ax = pmc.plot_scores(scores)
    hatched = [p for p in ax.patches if getattr(p, 'get_hatch', lambda: '')()]
    assert len(hatched) == 3


def test_plot_scores_footnote_has_official_style_and_fits():
    """X1~X9 对照行直接开参数，旧脚本按首项文字定位仍只找到一个对象。"""
    import matplotlib.pyplot as plt

    schema = pmc.variable_table(_small_schema(dims=9))
    mat = pd.DataFrame(1, index=['d1'], columns=schema['var_id'])
    scores = pmc.score_table(mat, schema)
    fig, ax = pmc.plot_scores(scores, fontsize=11)
    notes = [t for t in ax.texts if t.get_text().startswith('X1 ')]
    assert len(notes) == 1
    foot = notes[0]
    assert foot.get_fontsize() == pytest.approx(11 * 0.96, abs=0.05)
    assert foot.get_color() == '#1A1A1A'
    assert '\n' in foot.get_text()
    fig.canvas.draw()
    box = foot.get_window_extent(fig.canvas.get_renderer())
    assert box.y0 >= 0 and box.x1 <= fig.bbox.x1

    fig2, ax2 = pmc.plot_scores(scores, footnote_size=10.5,
                                footnote_color='#123456')
    foot2 = [t for t in ax2.texts if t.get_text().startswith('X1 ')][0]
    assert foot2.get_fontsize() == pytest.approx(10.5, abs=0.05)
    assert foot2.get_color() == '#123456'
    plt.close(fig)
    plt.close(fig2)


def test_plot_surface3d_footer_style_params():
    """三维图底部维度行同样开放字号与颜色，旧 footer 行为保持可用。"""
    import matplotlib.pyplot as plt

    schema = pmc.variable_table(_small_schema(dims=9))
    mat = pd.DataFrame(1, index=['d1'], columns=schema['var_id'])
    scores = pmc.score_table(mat, schema)
    fig, _ = pmc.plot_surface3d(scores, doc='d1')
    foot = [t for t in fig.texts if t.get_text().startswith('X1 ')]
    assert len(foot) == 1 and foot[0].get_color() == '#1A1A1A'
    fig2, _ = pmc.plot_surface3d(scores, doc='d1', footer_size=10.5,
                                 footer_color='#123456')
    foot2 = [t for t in fig2.texts if t.get_text().startswith('X1 ')][0]
    assert foot2.get_fontsize() == pytest.approx(10.5, abs=0.05)
    assert foot2.get_color() == '#123456'
    fig3, _ = pmc.plot_surface3d(scores, doc='d1', footer=False)
    assert not [t for t in fig3.texts if t.get_text().startswith('X1 ')]
    for f in (fig, fig2, fig3):
        plt.close(f)


def test_plot_surface3d_footer_sits_under_dim_table():
    """三维图有左栏分表时，维度对照排在分表下方，画布底边不再被拉长。"""
    import matplotlib.pyplot as plt

    schema = pmc.variable_table(_small_schema(dims=9))
    mat = pd.DataFrame(1, index=['d1'], columns=schema['var_id'])
    scores = pmc.score_table(mat, schema)
    fig, _ = pmc.plot_surface3d(scores, doc='d1')
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    foot = [t for t in fig.texts if t.get_text().startswith('X1 ')][0]
    foot_box = foot.get_window_extent(renderer)
    table_box = fig.axes[-1].get_window_extent(renderer)
    assert foot_box.x0 >= table_box.x0 and foot_box.x1 <= table_box.x1
    assert foot_box.y1 <= table_box.y0
    plt.close(fig)


def test_plot_radar_compare_styles_and_selection():
    """多政策雷达自动区分颜色线型标记，可按 docs 选子集并生成图例。"""
    import matplotlib.pyplot as plt

    plt.close('all')
    schema = pmc.variable_table(_small_schema(dims=9))
    mat = pd.DataFrame(1, index=['d1', 'd2', 'd3'], columns=schema['var_id'])
    for dim in schema['dim_id'].unique()[5:]:
        mat.loc['d2', schema.loc[schema['dim_id'] == dim, 'var_id']] = 0
    mat.loc['d3', :] = 0
    scores = pmc.score_table(mat, schema)
    fig, ax = pmc.plot_radar_compare(scores, docs=['d1', 'd2', 'd3'])
    lines = ax.get_lines()
    assert len(lines) == 3
    assert len({line.get_color() for line in lines}) == 3
    assert len({line.get_linestyle() for line in lines}) == 3
    assert len({line.get_marker() for line in lines}) == 3
    assert [t.get_text() for t in fig.legends[0].get_texts()] == ['d1', 'd2', 'd3']

    fig2, _ = pmc.plot_radar_compare(scores, docs=['d3', 'd1'], lang='en',
                                     legend=False)
    assert len(fig2.axes[0].get_lines()) == 2
    assert fig2.axes[0].get_title() == 'PMC radar comparison'
    assert not fig2.legends
    with pytest.raises(ValueError):
        pmc.plot_radar_compare(scores, docs=['missing'])
    plt.close(fig)
    plt.close(fig2)


def test_plot_radar_layout_keeps_legend_and_title_close():
    """对比雷达图例放到圆下方居中，标题贴住顶部维度标签，不留大块空白。"""
    import matplotlib.pyplot as plt

    plt.close('all')
    schema = pmc.variable_table(_small_schema(dims=9))
    mat = pd.DataFrame(1, index=['d1', 'd2', 'd3'], columns=schema['var_id'])
    scores = pmc.score_table(mat, schema)
    fig, ax = pmc.plot_radar_compare(scores, docs=['d1', 'd2', 'd3'])
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    box = ax.get_window_extent(renderer)
    leg = fig.legends[0].get_window_extent(renderer)
    assert leg.y1 < box.y0
    assert abs((leg.x0 + leg.x1) / 2.0
               - (fig.bbox.x0 + fig.bbox.x1) / 2.0) < 2.0
    top = max(lab.get_window_extent(renderer).y1 for lab in ax.get_xticklabels()
              if lab.get_text())
    title = ax.title.get_window_extent(renderer)
    assert title.y0 > top
    assert title.y0 - top < 14.0 * fig.dpi / 72.0
    plt.close(fig)


def test_plot_radar_draws_text_above_data():
    """雷达图文字统一在数据层之上，避免填充与折线盖住刻度或顶点标值。"""
    import matplotlib.pyplot as plt

    plt.close('all')
    schema = pmc.variable_table(_small_schema(dims=9))
    mat = pd.DataFrame(1, index=['d1'], columns=schema['var_id'])
    scores = pmc.score_table(mat, schema)
    fig, ax = pmc.plot_radar(scores, doc='d1', values=True)
    data_z = max(max(line.get_zorder() for line in ax.lines),
                 max(coll.get_zorder() for coll in ax.collections))
    texts = (list(ax.get_xticklabels()) + list(ax.get_yticklabels())
             + list(ax.texts) + [ax.title])
    assert len(ax.texts) == 9
    assert all(t.get_zorder() > data_z for t in texts)
    plt.close(fig)


def test_pmc_plots_switch_fixed_labels_to_english():
    """固定文案与分级短名都随 lang 切换，不残留中文默认词。"""
    import matplotlib.pyplot as plt

    plt.close('all')
    schema = pmc.variable_table(_small_schema(dims=9))
    mat = pd.DataFrame(1, index=['d1', 'd2'], columns=schema['var_id'])
    scores = pmc.score_table(mat, schema)

    fig, ax = pmc.plot_radar(scores, doc='d1', lang='en', values=True)
    assert ax.get_title() == 'PMC radar d1'

    fig2, ax2 = pmc.plot_scores(scores, lang='en')
    assert ax2.get_title() == 'First-level score'
    assert ax2.get_xlabel() == 'First-level variable'

    fig3, _ = pmc.plot_surface3d(scores, doc='d1', lang='en')
    fixed = [t.get_text() for t in fig3.texts]
    assert any('PMC 3-D surface d1' in s for s in fixed)
    assert any('PMC index 9.00' in s and 'excellent' in s for s in fixed)
    assert not any('优' in s or 'PMC指数' in s for s in fixed)

    fig4, axes = pmc.plot_surface3d(scores, lang='en', faceted=True)
    heads = [a.get_title() for a in axes]
    assert all('excellent' in h for h in heads)
    for f in (fig, fig2, fig3, fig4):
        plt.close(f)


def test_plot_surface3d_total_order_counts_hidden_dim():
    """三维曲面只画九维，total_order 可把第十维计入总分且不显示。"""
    import matplotlib.pyplot as plt

    plt.close('all')
    schema = pmc.variable_table(_small_schema(dims=10))
    mat = pd.DataFrame(1, index=['d1'], columns=schema['var_id'])
    scores = pmc.score_table(mat, schema)
    dims = list(dict.fromkeys(scores['dim_id']))
    fig, _ = pmc.plot_surface3d(scores, doc='d1', order=dims[:9])
    assert any('9.00' in t.get_text() for t in fig.texts)
    fig2, _ = pmc.plot_surface3d(scores, doc='d1', order=dims[:9],
                                 total_order=dims)
    assert any('10.00' in t.get_text() for t in fig2.texts)
    assert not any('X10' in t.get_text() for t in fig2.texts)
    assert not any('X10' in t.get_text() for t in fig2.axes[0].texts)
    with pytest.raises(ValueError):
        pmc.plot_surface3d(scores, doc='d1', order=dims[:9],
                           total_order=dims[1:])
    plt.close(fig)
    plt.close(fig2)


def test_plot_compare_survives_undefined_metrics():
    """分母为零时精确率与 F1 是 NaN，柱画不出来但不能把整组柱挤出轴外。"""
    table = pd.DataFrame([{
        'method': 'lexicon', 'n_cells': 6, 'agree': 0.5, 'precision': np.nan,
        'recall': 0.0, 'f1': np.nan, 'kappa': np.nan,
        'tp': 0, 'fp': 0, 'fn': 6, 'tn': 0,
    }])
    _, ax = pmc.plot_compare({'table': table})
    x0, x1 = ax.get_xlim()
    assert x0 <= -0.26 and x1 >= 0.26
    assert any(t.get_text() == '—' for t in ax.texts)
    assert any('κ' not in lab.get_text() for lab in ax.get_xticklabels())