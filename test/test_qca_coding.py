# -*- coding: utf-8 -*-
"""qca 内容分析编码层测试：变量体系、三法长表、信度复核与校准。"""

import json

import numpy as np
import pandas as pd
import pytest

from pylda import qca


def _book_spec():
    return {
        'x': {'name': '数字化', 'role': 'condition', 'kind': 'ordinal',
              'max_value': 2, 'definition': '案例数字化建设的推进程度',
              'rubric': {0: '未涉及', 1: '有单点措施', 2: '有系统部署'},
              'terms': ['数字化', '数字技术', '数字平台'], 'lexicon_cutpoints': (1, 2),
              'excludes': ['仅提及信息化规划'], 'example_high': '全面推进数字化平台建设',
              'example_low': '文本未涉及数字化', 'anchors': (0, 1, 2)},
        'z': {'name': '协同', 'role': 'condition', 'kind': 'binary',
              'definition': '是否建立跨部门协同机制', 'terms': ['协同', '合作'],
              'excludes': ['独立实施'], 'example_high': '建立跨部门协同机制',
              'example_low': '各部门独立推进', 'anchors': (0, 0.5, 1)},
        'n': {'name': '补贴次数', 'role': 'condition', 'kind': 'count',
              'definition': '文本明确提到的财政补贴或税收优惠次数',
              'terms': ['财政补贴', '税收优惠'], 'excludes': ['普惠性减免原则表述'],
              'example_high': '对智能制造项目给予财政补贴和税收优惠',
              'example_low': '未提及具体补贴工具', 'anchors': (0, 1, 2)},
        'y': {'name': '绩效', 'role': 'outcome', 'kind': 'ordinal', 'max_value': 2,
              'definition': '政策目标的绩效提升程度',
              'rubric': {0: '未提绩效', 1: '有绩效目标', 2: '有可量化绩效目标'},
              'terms': ['绩效', '成效'], 'lexicon_cutpoints': (1, 2),
              'excludes': ['成本控制'], 'example_high': '绩效目标显著并明确量化',
              'example_low': '未提出绩效目标', 'anchors': (0, 1, 2)},
    }


def _book():
    return qca.codebook(_book_spec())


def _manual_values():
    # 2 cases × 4 vars × 2 coders，c2 的 z 故意不一致，c1 的 x 有 final 裁决
    return {
        ('c1', 'x'): {'h1': 2, 'h2': 1},
        ('c1', 'z'): {'h1': 1, 'h2': 1},
        ('c1', 'n'): {'h1': 2, 'h2': 2},
        ('c1', 'y'): {'h1': 2, 'h2': 2},
        ('c2', 'x'): {'h1': 1, 'h2': 1},
        ('c2', 'z'): {'h1': 0, 'h2': 0},
        ('c2', 'n'): {'h1': 0, 'h2': 0},
        ('c2', 'y'): {'h1': 1, 'h2': 1},
    }


def _filled_manual(book, coders=('h1', 'h2'), with_final=False):
    texts = {'c1': '全面推进数字化平台建设，建立协同机制，给予财政补贴和税收优惠，绩效目标显著',
             'c2': '数字技术应用，各部门独立推进，绩效提升'}
    sheet = qca.manual_sheet(book, list(texts), coders=coders)
    rows = []
    values = _manual_values()
    for _, r in sheet.iterrows():
        v = values[(r['case_id'], r['var_id'])][r['coder']]
        ev = texts[r['case_id']] if v > 0 else ''
        d = r.to_dict()
        d['raw_value'] = v
        d['evidence'] = ev
        rows.append(d)
    if with_final:
        for coder, case, var, value in [('final', 'c1', 'x', 2)]:
            rows.append({'case_id': case, 'var_id': var, 'method': 'manual',
                         'coder': coder, 'raw_value': value,
                         'evidence': texts[case]})
    return qca.make_coding_long(rows, book), texts


def test_codebook_accepts_dict_and_frame_and_records_hash():
    book = _book()
    assert book['var_id'].tolist() == ['x', 'z', 'n', 'y']
    assert book.attrs['condition_ids'] == ['x', 'z', 'n']
    assert book.attrs['outcome'] == 'y'
    assert len(book.attrs['schema_hash']) == 16
    assert book.attrs['anchors']['x'] == (0, 1, 2)
    frame = pd.DataFrame([
        {'var_id': 'a', 'role': '条件', 'kind': '二值', 'definition': '甲', 'rubric': {0: '无', 1: '有'}},
        {'var_id': 'b', 'role': '结果', 'kind': '二值', 'definition': '乙', 'rubric': {0: '无', 1: '有'}},
    ])
    got = qca.codebook(frame)
    assert got.attrs['outcome'] == 'b'
    assert got.loc[got['var_id'] == 'a', 'role'].iloc[0] == 'condition'


def test_codebook_rejects_structural_errors():
    bad = _book_spec()
    bad['y']['role'] = 'condition'
    with pytest.raises(ValueError, match='outcome'):
        qca.codebook(bad)

    bad = _book_spec()
    bad['x']['rubric'] = {0: '无', 2: '强'}
    with pytest.raises(ValueError, match='rubric'):
        qca.codebook(bad)

    bad = _book_spec()
    bad['z']['max_value'] = 2
    bad['z']['anchors'] = (0, 0.5, 2)
    with pytest.raises(ValueError, match='二值'):
        qca.codebook(bad)

    bad = _book_spec()
    bad['x']['anchors'] = (1, 1, 2)
    with pytest.raises(ValueError, match='严格递增'):
        qca.codebook(bad)

    bad = _book_spec()
    bad['x']['lexicon_cutpoints'] = (1,)
    with pytest.raises(ValueError, match='切点'):
        qca.codebook(bad)

    bad = _book_spec()
    bad['x']['excludes'] = list(bad['x']['terms'])
    with pytest.raises(ValueError, match='排除'):
        qca.codebook(bad)

    many = {'y': {'role': 'outcome', 'kind': 'binary', 'definition': '结果'}}
    for i in range(11):
        many['c%d' % i] = {'role': 'condition', 'kind': 'binary', 'definition': '条件'}
    with pytest.raises(ValueError, match='上限'):
        qca.codebook(many)


def test_codebook_soft_issues_do_not_block():
    book = qca.codebook({
        'c': {'role': 'condition', 'kind': 'binary', 'definition': '条件'},
        'y': {'role': 'outcome', 'kind': 'binary', 'definition': '结果'},
    })
    assert any('词典词表' in s for s in book.attrs['issues'])
    assert any('校准锚点' in s for s in book.attrs['issues'])


def test_make_coding_long_validates_columns_and_ranges():
    book = _book()
    rows = [{'case_id': 'a', 'var_id': 'x', 'method': 'manual', 'raw_value': 2,
             'evidence': '证据', 'confidence': 0.8}]
    long = qca.make_coding_long(rows, book)
    assert long.loc[0, 'role'] == 'condition'
    assert long.loc[0, 'coder'] == 'manual'
    assert long.loc[0, 'run'] == 1
    assert str(long['raw_value'].dtype) == 'Int64'

    with pytest.raises(ValueError, match='变量表外'):
        qca.make_coding_long([{'case_id': 'a', 'var_id': 'q', 'method': 'manual', 'raw_value': 1}], book)
    with pytest.raises(ValueError, match='越界'):
        qca.make_coding_long([{'case_id': 'a', 'var_id': 'x', 'method': 'manual', 'raw_value': 3}], book)
    with pytest.raises(ValueError, match='整数'):
        qca.make_coding_long([{'case_id': 'a', 'var_id': 'x', 'method': 'manual', 'raw_value': 1.5}], book)
    with pytest.raises(ValueError, match='confidence'):
        qca.make_coding_long([{'case_id': 'a', 'var_id': 'x', 'method': 'manual', 'raw_value': 1,
                               'confidence': 1.2}], book)
    with pytest.raises(ValueError, match='method'):
        qca.make_coding_long([{'case_id': 'a', 'var_id': 'x', 'method': 'model', 'raw_value': 1}], book)


def test_lexicon_code_counts_maps_and_audits():
    book = _book()
    texts = {
        'c1': '全面推进数字化，建设数字技术平台，并给予财政补贴和税收优惠，绩效目标显著',
        'c2': '数字技术应用，建立协同机制，绩效提升',
        'c3': '未涉及相关内容',
    }
    res = qca.lexicon_code(texts, book)
    long = res['long'].set_index(['case_id', 'var_id'])
    assert int(long.loc[('c1', 'x'), 'raw_value']) == 2
    assert int(long.loc[('c2', 'x'), 'raw_value']) == 1
    assert int(long.loc[('c3', 'x'), 'raw_value']) == 0
    assert int(long.loc[('c1', 'n'), 'raw_value']) == 2
    assert int(long.loc[('c2', 'y'), 'raw_value']) == 1
    assert bool(long.loc[('c1', 'x'), 'verified']) is True
    assert '数字化' in long.loc[('c1', 'x'), 'evidence']
    hit = res['hits'].query("case_id == 'c1' and var_id == 'x'")
    assert len(hit) == 2
    cov = res['coverage'].set_index('var_id')
    assert cov.loc['x', 'coverage'] == pytest.approx(2 / 3)
    assert cov.loc['n', 'coverage'] == pytest.approx(1 / 3)
    assert cov.loc['y', 'coverage'] == pytest.approx(2 / 3)


def test_lexicon_long_word_priority_and_overrides():
    spec = _book_spec()
    spec['x']['terms'] = ['补贴', '财政补贴']
    spec['x']['lexicon_cutpoints'] = (1, 2)
    book = qca.codebook(spec)
    res = qca.lexicon_code({'a': '财政补贴'}, book)
    row = res['long'].query("var_id == 'x'").iloc[0]
    assert int(row['raw_value']) == 1
    assert res['hits'].query("var_id == 'x'")['term'].tolist() == ['财政补贴']

    res2 = qca.lexicon_code({'a': '财政补贴和补贴'}, book, terms={'x': ['补贴']}, cutpoints={'x': (1, 2)})
    assert int(res2['long'].query("var_id == 'x'").iloc[0]['raw_value']) == 2
    res3 = qca.lexicon_code({'a': '财政补贴和补贴'}, book, terms={'x': ['补贴']}, cutpoints={'x': (1, 3)})
    assert int(res3['long'].query("var_id == 'x'").iloc[0]['raw_value']) == 1
    assert len(res2['hits'].query("var_id == 'x'")) == 2

    no_terms = qca.codebook({'c': {'role': 'condition', 'kind': 'binary', 'definition': '条件'},
                             'y': {'role': 'outcome', 'kind': 'binary', 'definition': '结果'}})
    with pytest.raises(ValueError, match='没有词典词表'):
        qca.lexicon_code({'a': '文本'}, no_terms)


def test_manual_sheet_and_manual_check():
    book = _book()
    texts = {'c1': '全面推进数字化平台建设，建立协同机制，给予财政补贴和税收优惠，绩效目标显著',
             'c2': '数字技术应用，各部门独立推进，绩效提升'}
    long, _ = _filled_manual(book)
    chk = qca.manual_check(long, book, texts=texts)
    assert chk['ok'] is True
    assert chk['summary']['n_filled'].tolist() == [8, 8]

    blank = qca.manual_sheet(book, list(texts), coders=('h1', 'h2'))
    chk_blank = qca.manual_check(blank, book, texts=texts)
    assert chk_blank['ok'] is False
    assert len(chk_blank['missing']) == 16
    assert any('少于期望' in s for s in qca.manual_check(blank, book, expected_coders=3)['issues'])

    bad = long.copy()
    idx = bad.index[(bad['case_id'] == 'c1') & (bad['var_id'] == 'x') & (bad['coder'] == 'h1')][0]
    bad.loc[idx, 'evidence'] = ''
    dup = pd.concat([bad, bad.iloc[[0]]], ignore_index=True)
    chk_bad = qca.manual_check(dup, book, texts=texts)
    assert chk_bad['ok'] is False
    assert not chk_bad['invalid'].empty
    assert any(chk_bad['invalid']['reason'] == '正等级缺证据')

    hallu = long.copy()
    idx = hallu.index[(hallu['case_id'] == 'c2') & (hallu['var_id'] == 'x') & (hallu['coder'] == 'h1')][0]
    hallu.loc[idx, 'evidence'] = '原文没有这句话'
    chk_hallu = qca.manual_check(hallu, book, texts=texts)
    assert len(chk_hallu['unverified']) == 1


def test_build_prompt_contains_schema_and_output_contract():
    book = _book()
    msgs = qca.build_coding_prompt('短文本', book, max_chars=5000)
    assert msgs[0]['role'] == 'system'
    text = msgs[1]['content']
    for vid in ['x', 'z', 'n', 'y']:
        assert vid in text
    assert '不要输出0到1的模糊隶属度' in text
    assert '证据规则' in text
    assert 'raw_value' in text
    assert '【文本】\n短文本' in text

    long_text = '甲' * 50
    msgs2 = qca.build_coding_prompt(long_text, book, max_chars=10)
    assert '只提供前10字' in msgs2[1]['content']
    assert msgs2[1]['content'].split('【文本】\n')[-1] == '甲' * 10


def test_parse_coding_output_variants():
    raw = json.dumps({'items': [{'var_id': 'x', 'raw_value': 2, 'evidence': ['原文']}]}, ensure_ascii=False)
    assert len(qca.parse_coding_output(raw)) == 1
    assert len(qca.parse_coding_output('```json\n' + raw + '\n```')) == 1
    assert len(qca.parse_coding_output('说明\n[{"var_id":"x","raw_value":0,"evidence":[]}]')) == 1
    assert len(qca.parse_coding_output({'results': [{'var_id': 'y', 'raw_value': 1}]})) == 1
    assert len(qca.parse_coding_output('{"var_id":"z","raw_value":1}')) == 1
    assert qca.parse_coding_output('完全不是JSON') == []


def test_validate_coding_items_rules():
    book = _book()
    items = [
        {'var_id': 'x', 'raw_value': 2, 'evidence': ['原文一'], 'confidence': 0.9},
        {'var_id': 'z', 'raw_value': 0, 'evidence': [], 'confidence': '0.8'},
        {'var_id': 'x', 'raw_value': 1, 'evidence': ['重复'], 'confidence': 0.8},
        {'var_id': 'q', 'raw_value': 1, 'evidence': ['未知'], 'confidence': 0.8},
        {'var_id': 'n', 'raw_value': 1.5, 'evidence': ['非整数'], 'confidence': 0.8},
        {'var_id': 'y', 'raw_value': 1, 'evidence': [], 'confidence': 0.8},
        {'var_id': 'y', 'raw_value': 2, 'evidence': ['超置信'], 'confidence': 1.1},
    ]
    res = qca.validate_coding_items(items, book, strict=False)
    assert set(res['clean']) == {'x', 'z'}
    assert len(res['invalid']) == 5
    assert set(res['missing']) == {'n', 'y'}
    with pytest.raises(ValueError, match='不合格'):
        qca.validate_coding_items(items, book, strict=True)


def test_llm_code_records_valid_invalid_and_unverified():
    book = _book()
    calls = {'n': 0}

    def backend(messages, **kwargs):
        calls['n'] += 1
        body = messages[-1]['content'].split('【文本】\n')[-1]
        if 'c2' in body or '数字技术' in body:
            return {'items': [
                {'var_id': 'x', 'raw_value': 1, 'evidence': [body], 'confidence': 0.8},
                {'var_id': 'z', 'raw_value': 0, 'evidence': [], 'confidence': 0.9},
                {'var_id': 'n', 'raw_value': 0, 'evidence': [], 'confidence': 0.9},
                {'var_id': 'y', 'raw_value': 1, 'evidence': [body], 'confidence': 0.8},
            ]}
        return json.dumps({'items': [
            {'var_id': 'x', 'raw_value': 2, 'evidence': [body], 'confidence': 0.9},
            {'var_id': 'z', 'raw_value': 9, 'evidence': [body], 'confidence': 0.9},
            {'var_id': 'n', 'raw_value': 1, 'evidence': ['编造的句子'], 'confidence': 0.7},
            {'var_id': 'y', 'raw_value': 2, 'evidence': [body], 'confidence': 0.9},
        ]}, ensure_ascii=False)

    res = qca.llm_code({'c1': '全面推进数字化平台建设，建立协同机制，给予财政补贴，绩效目标显著',
                        'c2': '数字技术应用，绩效提升'}, book, backend, runs=1)
    assert len(res['long']) == 7
    assert len(res['invalid']) == 1
    assert len(res['missing']) == 1
    row = res['long'].query("case_id == 'c1' and var_id == 'n'").iloc[0]
    assert bool(row['verified']) is False
    assert '证据未在原文找到' in row['note']
    assert res['summary'].loc[res['summary']['case_id'] == 'c1', 'n_unverified'].iloc[0] == 1
    assert res['summary']['n_expected'].tolist() == [4, 4]

    def missing_backend(messages, **kwargs):
        return json.dumps({'items': [{'var_id': 'x', 'raw_value': 0, 'evidence': []}]})

    res_missing = qca.llm_code(['无关文本'], book, missing_backend, strict=False)
    assert len(res_missing['missing']) == 3
    assert len(res_missing['long']) == 1
    with pytest.raises(ValueError, match='不合格'):
        qca.llm_code(['无关文本'], book, missing_backend, strict=True)


def test_llm_coding_stability_handles_runs_and_single_run():
    book = _book()
    calls = {'n': 0}

    def backend(messages, **kwargs):
        calls['n'] += 1
        val = 2 if calls['n'] % 2 else 1
        body = messages[-1]['content'].split('【文本】\n')[-1]
        return {'items': [
            {'var_id': 'x', 'raw_value': val, 'evidence': [body], 'confidence': 0.8},
            {'var_id': 'z', 'raw_value': 0, 'evidence': [], 'confidence': 0.8},
            {'var_id': 'n', 'raw_value': 0, 'evidence': [], 'confidence': 0.8},
            {'var_id': 'y', 'raw_value': 1, 'evidence': [body], 'confidence': 0.8},
        ]}

    res = qca.llm_code({'c1': '文本'}, book, backend, runs=2)
    stab = qca.llm_coding_stability(res['long'])
    row = stab['table'].query("case_id == 'c1' and var_id == 'x'").iloc[0]
    assert bool(row['stable']) is False
    assert bool(row['unstable']) is True
    assert row['share'] == pytest.approx(0.5)
    assert row['spread'] == 1
    assert stab['n_tested'] == 4
    assert stab['n_unstable'] == 1

    res1 = qca.llm_code({'c1': '文本'}, book, backend, runs=1)
    stab1 = qca.llm_coding_stability(res1['long'])
    assert np.isnan(stab1['overall'])
    assert stab1['n_unstable'] == 0
    assert any('只有一轮' in s for s in stab1['notes'])


def test_to_raw_matrix_majority_adjudication_and_fill():
    book = _book()
    long, _ = _filled_manual(book, with_final=True)
    raw = qca.to_raw_matrix(long, book, method='manual')
    assert int(raw.loc['c1', 'x']) == 2
    assert raw.attrs['adjudicated_cells'] == 1
    assert raw.loc['c1', 'z'] == 1
    assert raw.loc['c2', 'x'] == 1
    assert len(raw.attrs['ties']) == 0

    no_final, _ = _filled_manual(book)
    raw_tie = qca.to_raw_matrix(no_final, book, method='manual')
    assert pd.isna(raw_tie.loc['c1', 'x'])
    assert len(raw_tie.attrs['ties']) == 1

    coded = qca.to_raw_matrix(no_final, book, method='manual', coder='h2')
    assert int(coded.loc['c1', 'x']) == 1
    assert int(coded.loc['c2', 'z']) == 0

    filled = qca.to_raw_matrix(no_final, book, method='manual', fill=0)
    assert int(filled.loc['c1', 'x']) == 0
    assert filled.attrs['filled'] == 1
    with pytest.raises(ValueError, match='越界'):
        qca.to_raw_matrix(no_final, book, method='manual', fill=9)


def _three_method_long(book):
    manual, texts = _filled_manual(book, with_final=True)
    lex = qca.lexicon_code(texts, book)['long']
    calls = {'n': 0}

    def backend(messages, **kwargs):
        calls['n'] += 1
        body = messages[-1]['content'].split('【文本】\n')[-1]
        if '各部门独立' in body:
            items = [('x', 1, [body]), ('z', 0, []), ('n', 0, []), ('y', 1, [body])]
        else:
            items = [('x', 2, [body]), ('z', 1, [body]), ('n', 2, [body]), ('y', 2, [body])]
        # 让 c1 的 z 多轮摇摆，并给 c2 的 y 编造证据
        out = []
        for vid, val, ev in items:
            raw = val
            use_ev = ev
            if vid == 'z' and '各部门独立' not in body:
                raw = 1 if calls['n'] % 2 else 0
                use_ev = ev if raw > 0 else []
            if vid == 'y' and '各部门独立' in body:
                use_ev = ['原文没有这句']
            out.append({'var_id': vid, 'raw_value': raw, 'evidence': use_ev, 'confidence': 0.8})
        return {'items': out}

    llm = qca.llm_code(texts, book, backend, runs=2)['long']
    return pd.concat([manual, lex, llm], ignore_index=True)


def test_coding_review_reports_alpha_compare_stability_and_queue():
    book = _book()
    long = _three_method_long(book)
    rev = qca.coding_review(long, book)
    assert set(rev['alpha']['var_id']) == {'x', 'z', 'n', 'y'}
    assert rev['alpha'].query("var_id == 'x'")['alpha'].iloc[0] < 1.0
    assert rev['alpha'].query("var_id == 'n'")['alpha'].iloc[0] == pytest.approx(1.0)
    assert rev['alpha'].query("var_id == 'z'")['alpha'].iloc[0] == pytest.approx(1.0)
    assert len(rev['compare']) == 8
    assert set(rev['compare']['machine']) == {'lexicon', 'llm'}
    assert len(rev['confusion']) > 0
    assert rev['stability']['n_tested'] == 8
    assert rev['stability']['n_unstable'] >= 1
    reasons = '；'.join(rev['review']['reasons'].tolist())
    assert '人工编码不一致' in reasons
    assert 'LLM多轮不一致' in reasons
    assert 'LLM证据未校验' in reasons
    assert '人工与词典不一致' in reasons
    assert set(rev['review']['priority']) <= {'high', 'medium'}
    assert len(rev['coverage']) == 12

    only_lex = qca.coding_review(long[long['method'] == 'lexicon'], book)
    assert only_lex['alpha'].empty
    assert any('没有可用的参照编码' in s for s in only_lex['notes'])


def test_extra_validation_edges():
    book = _book()
    with pytest.raises(TypeError, match='单个字符串'):
        qca.lexicon_code('一段文本', book)
    with pytest.raises(ValueError, match='整数序列'):
        qca.lexicon_code({'a': '文本'}, book, cutpoints={'x': (1.5, 2)})
    with pytest.raises(ValueError, match='confidence'):
        qca.make_coding_long([{'case_id': 'a', 'var_id': 'x', 'method': 'manual',
                               'raw_value': 1, 'confidence': '高'}], book)
    blank_conf = qca.make_coding_long([{'case_id': 'a', 'var_id': 'x', 'method': 'manual',
                                        'raw_value': 1, 'confidence': '  '}], book)
    assert pd.isna(blank_conf.loc[0, 'confidence'])
    with pytest.raises(TypeError, match='单个字符串'):
        qca.manual_sheet(book, 'c1')
    assert len(qca.manual_sheet(book, ['c1'], coders='h1')) == 4

    items = [{'var_id': 'z', 'raw_value': 0, 'evidence': ['原文否定句'], 'confidence': 0.8}]
    res = qca.validate_coding_items(items, book, strict=False)
    assert 'z' in res['clean']
    assert res['invalid'] == []
    with pytest.raises(ValueError, match='runs'):
        qca.llm_code({'a': '文本'}, book, lambda messages: '', runs=1.5)
    with pytest.raises(ValueError, match='max_chars'):
        qca.llm_code({'a': '文本'}, book, lambda messages: '', max_chars=0)
    with pytest.raises(ValueError, match='coder'):
        qca.llm_code({'a': '文本'}, book, lambda messages: '', coder=' ')
    with pytest.raises(ValueError, match='case_id'):
        qca.llm_code({'': '文本'}, book, lambda messages: '')

    calls = {'n': 0}

    def plain_backend(messages):
        calls['n'] += 1
        return {'items': [{'var_id': v, 'raw_value': 0, 'evidence': []}
                          for v in book['var_id']]}

    out = qca.llm_code({'a': '文本'}, book, plain_backend)
    assert calls['n'] == 1
    assert len(out['long']) == 4

    with pytest.raises(ValueError, match='machines'):
        qca.coding_review(out['long'], book, machines=('model',))
    with pytest.raises(ValueError, match='llm_min_share'):
        qca.coding_review(out['long'], book, llm_min_share=1.5)

    raw_bad = pd.DataFrame({'x': [2], 'z': [1], 'n': [0], 'y': [1]})
    raw_bad.loc[0, 'x'] = 3
    with pytest.raises(ValueError, match='越界'):
        qca.calibrate_coded(raw_bad, book)
    raw_bad.loc[0, 'x'] = 1.5
    with pytest.raises(ValueError, match='整数'):
        qca.calibrate_coded(raw_bad, book)


def test_calibrate_coded_and_avoid_half():
    book = _book()
    long, _ = _filled_manual(book, with_final=True)
    raw = qca.to_raw_matrix(long, book, method='manual')
    cal = qca.calibrate_coded(raw, book)
    assert cal.loc['c1', 'x'] == pytest.approx(1.0)
    assert cal.loc['c2', 'x'] == pytest.approx(0.5)
    assert cal.loc['c1', 'z'] == pytest.approx(1.0)
    assert cal.loc['c2', 'z'] == pytest.approx(0.0)
    cal_low = qca.calibrate_coded(raw, book, avoid_half='lower')
    cal_up = qca.calibrate_coded(raw, book, avoid_half='upper')
    assert cal_low.loc['c2', 'x'] == pytest.approx(0.499)
    assert cal_up.loc['c2', 'x'] == pytest.approx(0.501)
    assert cal_low.loc['c1', 'x'] == pytest.approx(1.0)
    assert qca.calibrate(pd.Series([0.0, 1.0, 2.0]), anchors=(0, 1, 2)).iloc[1] == pytest.approx(0.5)
    with pytest.raises(ValueError, match='0.5'):
        qca.calibrate(pd.Series([0.0, 1.0]), anchors=(0, 1, 2), avoid_half=0.5)

    frame = pd.DataFrame({'a': [0.0, 1.0, 2.0]})
    out = qca.calibrate_frame(frame, anchors={'a': (0, 1, 2)}, avoid_half='lower')
    assert out.loc[1, 'a'] == pytest.approx(0.499)
    assert out.attrs['avoid_half'] == pytest.approx(0.499)

    no_anchor = qca.codebook({
        'c': {'role': 'condition', 'kind': 'binary', 'definition': '条件'},
        'y': {'role': 'outcome', 'kind': 'binary', 'definition': '结果'},
    })
    with pytest.raises(ValueError, match='锚点'):
        qca.calibrate_coded(pd.DataFrame({'c': [0, 1], 'y': [0, 1]}), no_anchor)
    with pytest.raises(ValueError, match='缺变量列'):
        qca.calibrate_coded(raw[['x']], book)

    raw_missing = raw.copy()
    raw_missing.loc['c2', 'x'] = pd.NA
    cal_missing = qca.calibrate_coded(raw_missing, book)
    assert pd.isna(cal_missing.loc['c2', 'x'])
    assert cal_missing.attrs['missing'] == 1
