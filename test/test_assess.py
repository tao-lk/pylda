# -*- coding: utf-8 -*-
"""assess 包的公式与接口测试。"""

import numpy as np
import pandas as pd
import pytest

from pylda import assess


def _toy():
    theta = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
    labels = np.array([1, -1, 1, 1])
    return theta, labels


def test_rf_table_formulas():
    theta, labels = _toy()
    table = assess.rf_table(theta, labels, topic_names=['a', 'b'], eps=0.0)
    row0 = table.iloc[0]
    row1 = table.iloc[1]
    assert row0['n'] == 2 and row0['pos'] == 2 and row0['neg'] == 0
    assert row0['R'] == 0.0
    assert row0['P'] == 0.0
    assert row0['F'] == pytest.approx(0.5)
    assert row1['R'] == pytest.approx(1.0)
    assert row1['P'] == pytest.approx(0.5)


def test_rf_table_min_docs_flag():
    theta, labels = _toy()
    table = assess.rf_table(theta, labels, min_docs=3)
    assert table['include'].tolist() == [False, False]


def test_weighted_score_minmax_and_rank():
    theta, labels = _toy()
    rf = assess.rf_table(theta, labels, eps=0.0)
    with pytest.warns(RuntimeWarning):
        scored = assess.weighted_score(rf, weights=(0.5, 0.3, 0.2))
    by_name = scored.set_index('name')
    assert by_name.loc['T1', 'score'] == pytest.approx(0.9)
    assert by_name.loc['T0', 'score'] == pytest.approx(0.1)
    assert by_name.loc['T1', 'rank'] == 1


def test_weighted_score_validates_weights():
    theta, labels = _toy()
    rf = assess.rf_table(theta, labels)
    with pytest.raises(ValueError):
        assess.weighted_score(rf, weights=(0.5, 0.5, 0.5))
    with pytest.raises(ValueError):
        assess.weighted_score(rf, weights=(0.2, 0.3, 0.5))


def test_weight_perturb_shape_and_ranges():
    rng = np.random.default_rng(5)
    theta = rng.dirichlet(np.ones(5), size=80)
    labels = np.where(rng.random(80) > 0.35, 1, -1)
    rf = assess.rf_table(theta, labels, topic_names=list('abcde'))
    out = assess.weight_perturb(rf, n=9, topk=2)
    assert len(out['spearman']) >= 1
    assert out['spearman'].between(-1, 1).all()
    assert out['topk_freq'].between(0, 1).all()
    assert set(out['ranks'].index) == set('abcde')


def test_classify_three_levels():
    score = pd.Series([1, 2, 3, 4, 5], index=list('abcde'))
    labels = assess.classify(score, q=(0.8, 0.2))
    assert labels.loc['e'] == '高优先级'
    assert labels.loc['a'] == '优势维持'
    assert labels.loc['c'] == '观察'


def test_quadrant_assigns_four_cells():
    table = assess.quadrant([1, 1, 0, 0], [1, 0, 1, 0], labels=list('abcd'),
                            split=(0.5, 0.5))
    got = dict(zip(table['label'], table['quadrant']))
    assert got['a'] == '继续保持'
    assert got['b'] == '急需改进'
    assert got['d'] == '低优先'
    assert got['c'] == '过度供给'


def test_polarity_from_score_band():
    out = assess.polarity_from_score([0.1, 0.45, 0.55, 0.9], neutral_band=0.06)
    assert out.tolist() == [-1, 0, 0, 1]
    assert assess.polarity_from_score([0.1, 0.5, 0.9]).tolist() == [-1, 1, 1]


def test_sentiment_cross_soft_matches_hard_total():
    theta, labels = _toy()
    hard = assess.sentiment_cross(theta, labels)
    soft = assess.sentiment_cross(theta, labels, weight='soft')
    assert hard['n'].sum() == pytest.approx(soft['n'].sum())


def test_k_scan_runs_on_tiny_corpus():
    from pylda import corpora

    texts = [['a', 'b', 'c'], ['b', 'c', 'd'], ['a', 'd'], ['c', 'd', 'e'],
             ['a', 'b', 'e'], ['b', 'd', 'e']]
    dct = corpora.Dictionary(texts)
    corpus = [dct.doc2bow(t) for t in texts]
    table = assess.k_scan(corpus, dct, ks=(2, 3), passes=3, coherence='u_mass')
    assert len(table) == 2
    assert (table['perplexity'] > 0).all()
    assert table['coherence'].notna().all()
