# -*- coding: utf-8 -*-
"""construct 包的映射、聚合与诊断测试。"""

import numpy as np
import pandas as pd
import pytest

from pylda import construct


LEX = {
    '水果': ['苹果', '香蕉', '橙子'],
    '蔬菜': ['白菜', '萝卜'],
    '饮品': ['咖啡', '茶'],
}

TOPICS = [
    [('苹果', 0.5), ('香蕉', 0.4), ('无关', 0.1)],
    [('白菜', 0.6), ('萝卜', 0.3), ('无关', 0.1)],
    [('咖啡', 0.7), ('茶', 0.2), ('无关', 0.1)],
    [('无关甲', 0.5), ('无关乙', 0.5)],
]


def test_seed_mapping_assigns_by_mass():
    out = construct.seed_mapping(TOPICS, LEX, min_share=0.3)
    table = out['table'].set_index('topic')
    assert table.loc[0, 'dim'] == '水果'
    assert table.loc[1, 'dim'] == '蔬菜'
    assert table.loc[2, 'dim'] == '饮品'
    assert table.loc[3, 'dim'] == '未归类'
    assert table.loc[0, 'share'] == pytest.approx(0.9)


def test_seed_mapping_matrix_shape_and_rows():
    out = construct.seed_mapping(TOPICS, LEX, min_share=0.3)
    m = out['matrix']
    assert m.shape == (4, 3)
    assert m[3].sum() == 0.0
    assert m[0].sum() == 1.0


def test_seed_mapping_soft_matrix_uses_shares():
    out = construct.seed_mapping(TOPICS, LEX, min_share=0.3, soft=True)
    m = out['matrix']
    assert m[0, 0] == pytest.approx(0.9)
    assert m[1, 1] == pytest.approx(0.9)


def test_label_topics_falls_back_to_terms():
    names = construct.label_topics(TOPICS, LEX, topn=5)
    assert names.loc[0] == '水果'
    assert names.loc[3] == '无关甲·无关乙'


def test_merge_topics_sums_probabilities():
    merged = construct.merge_topics(TOPICS, {'水果拼盘': [0, 1]})
    terms = dict(merged[0]['terms'])
    assert terms['苹果'] == pytest.approx(0.5 / 2.0)
    assert terms['白菜'] == pytest.approx(0.6 / 2.0)
    assert sum(terms.values()) == pytest.approx(1.0)


def test_dim_scores_matches_matrix_product():
    theta = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    matrix = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    out = construct.dim_scores(theta, matrix, dims=['a', 'b'])
    assert out.to_numpy().tolist() == [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]
    assert list(out.columns) == ['a', 'b']


def test_dim_scores_normalize_rows():
    theta = np.array([[0.6, 0.4]])
    matrix = np.array([[1.0], [1.0]])
    out = construct.dim_scores(theta, matrix, dims=['a'], normalize=True)
    assert out.iloc[0, 0] == pytest.approx(1.0)


def test_dim_scores_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        construct.dim_scores(np.zeros((2, 3)), np.zeros((2, 2)))


def test_case_scores_two_scopes():
    dp = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    keys = np.array(['甲', '甲', '乙'])
    valid = np.array([True, True, False])
    out = construct.case_scores(dp, keys, valid=valid, scope='both', dims=['x', 'y'])
    assert out.loc['甲', 'x_mean_full'] == pytest.approx(1.0)
    assert out.loc['甲', 'n_full'] == 2
    assert pd.isna(out.loc['乙', 'n_valid'])
    assert out.loc['甲', 'x_share_full'] == pytest.approx(1.0)


def test_case_scores_mean_share_cov():
    dp = np.array([[0.8, 0.2], [0.4, 0.6], [0.2, 0.8]])
    keys = np.array(['a', 'a', 'a'])
    out = construct.case_scores(dp, keys, scope='full', threshold=0.5, dims=['x', 'y'])
    assert out.loc['a', 'x_mean'] == pytest.approx((0.8 + 0.4 + 0.2) / 3)
    assert out.loc['a', 'x_share'] == pytest.approx((0.8 + 0.4 + 0.2) / 3)
    assert out.loc['a', 'x_cov'] == pytest.approx(1.0 / 3.0)


def test_coverage_threshold():
    dp = np.array([[0.9, 0.1], [0.2, 0.8]])
    keys = np.array(['a', 'a'])
    cov = construct.coverage(dp, keys, threshold=0.5, dims=['x', 'y'])
    assert cov.loc['a', 'x'] == pytest.approx(0.5)
    assert cov.loc['a', 'y'] == pytest.approx(0.5)


def test_mapping_quality_flags_gaps():
    out = construct.seed_mapping(TOPICS, LEX, min_share=0.3)
    quality = construct.mapping_quality(out['table'], TOPICS, LEX, out['matrix'],
                                        min_share=0.3, margin_floor=0.05)
    assert 3 in quality['unassigned']
    assert quality['row_sum_ok'] is True
    assert quality['assigned_rate'] == pytest.approx(0.75)
    assert isinstance(quality['notes'], list)
