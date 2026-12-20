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


def test_perplexity_converts_log_bound():
    import math
    import pylda

    class _Dummy:
        def __init__(self, bound):
            self.bound = bound
            self.calls = []

        def log_perplexity(self, corpus, total_docs=None):
            self.calls.append((corpus, total_docs))
            return self.bound

    corpus = [[(0, 1.0)]]
    bound = -7.123456789
    model = _Dummy(bound)
    got = assess.perplexity(model, corpus)
    assert isinstance(got, float)
    assert got == pytest.approx(math.exp(-bound), rel=1e-15)
    assert model.calls == [(corpus, None)]
    assert pylda.perplexity is assess.perplexity

    model = _Dummy(bound)
    assess.perplexity(model, corpus, total_docs=100)
    assert model.calls == [(corpus, 100)]

    assert math.isinf(assess.perplexity(_Dummy(float('-inf')), corpus))
    assert assess.perplexity(_Dummy(float('inf')), corpus) == 0.0
    assert math.isnan(assess.perplexity(_Dummy(float('nan')), corpus))
    assert math.isinf(assess.perplexity(_Dummy(-1000.0), corpus))


def test_predictive_perplexity_matches_manual_formula():
    import math
    import pylda

    class _Model:
        def get_topics(self):
            return np.array([[0.8, 0.2], [0.1, 0.9]])

        def get_document_topics(self, bow, minimum_probability=0.0):
            return [(0, 0.25), (1, 0.75)]

    corpus = [[(0, 3), (1, 1)]]
    p0 = 0.25 * 0.8 + 0.75 * 0.1
    p1 = 0.25 * 0.2 + 0.75 * 0.9
    expected = math.exp(-(3 * math.log(p0) + math.log(p1)) / 4.0)
    assert assess.predictive_perplexity(_Model(), corpus) == pytest.approx(expected)
    assert pylda.predictive_perplexity is assess.predictive_perplexity
    with pytest.raises(ValueError):
        assess.predictive_perplexity(_Model(), [[]])


class _PredictiveModel:
    def __init__(self, beta, gamma=None):
        self.beta = np.asarray(beta, dtype=float)
        self.gamma = None if gamma is None else np.asarray(gamma, dtype=float)
        self.calls = []

    def get_topics(self):
        return self.beta

    def inference(self, docs):
        self.calls.append([list(doc) for doc in docs])
        if self.gamma is not None:
            return self.gamma.copy(), None
        return np.ones((len(docs), self.beta.shape[0]), dtype=float), None


def test_predictive_perplexity_formula_and_aggregation():
    import math

    model = _PredictiveModel([[0.9, 0.1], [0.2, 0.8]], gamma=[[1.0, 3.0]])
    corpus = [
        [(0, 2.0), (1, 1.0), (0, 0.5)],
        [],
        [(0, 0.0)],
    ]
    got = assess.predictive_perplexity(model, corpus, batch_size=1)
    p0 = 0.25 * 0.9 + 0.75 * 0.2
    p1 = 0.25 * 0.1 + 0.75 * 0.8
    expected = math.exp(-(2.5 * math.log(p0) + 1.0 * math.log(p1)) / 3.5)
    assert isinstance(got, float)
    assert got == pytest.approx(expected, rel=1e-14)
    assert model.calls == [[[(0, 2.5), (1, 1.0)]]]


def test_predictive_perplexity_fallback_and_generator():
    import math

    class _TopicsOnly:
        def __init__(self):
            self.seen = []

        def get_topics(self):
            return np.array([[0.8, 0.1, 0.1],
                             [0.1, 0.8, 0.1],
                             [0.1, 0.1, 0.8]])

        def get_document_topics(self, doc, minimum_probability=None):
            self.seen.append(minimum_probability)
            return [(1, 0.6), (2, 0.4)]

    model = _TopicsOnly()
    corpus = (doc for doc in [[(0, 1.0), (1, 1.0)]])
    got = assess.predictive_perplexity(model, corpus)
    p0 = 0.6 * 0.1 + 0.4 * 0.1
    p1 = 0.6 * 0.8 + 0.4 * 0.1
    expected = math.exp(-(math.log(p0) + math.log(p1)) / 2.0)
    assert got == pytest.approx(expected, rel=1e-14)
    assert model.seen == [0.0]


def test_predictive_perplexity_beta_normalization_and_zero_mass():
    model = _PredictiveModel([[2.0, 0.0], [0.0, 2.0]], gamma=[[1.0, 1.0]])
    assert assess.predictive_perplexity(model, [[(1, 1.0)]]) == pytest.approx(2.0)

    model_inf = _PredictiveModel([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                                 gamma=[[1.0, 1.0]])
    assert np.isinf(assess.predictive_perplexity(model_inf, [[(2, 1.0)]]))

    model_one = _PredictiveModel([[0.5, 0.5]], gamma=[[3.0]])
    assert assess.predictive_perplexity(model_one, [[(0, 1.0), (1, 1.0)]]) == pytest.approx(2.0)


def test_predictive_perplexity_rejects_bad_inputs():
    model = _PredictiveModel([[0.5, 0.5], [0.5, 0.5]], gamma=[[1.0, 1.0]])
    with pytest.raises(ValueError):
        assess.predictive_perplexity(model, [])
    with pytest.raises(ValueError):
        assess.predictive_perplexity(model, [[], [(0, 0.0)]])
    with pytest.raises(ValueError):
        assess.predictive_perplexity(model, [[(2, 1.0)]])
    with pytest.raises(ValueError):
        assess.predictive_perplexity(model, [[(-1, 1.0)]])
    with pytest.raises(TypeError):
        assess.predictive_perplexity(model, [[(0.5, 1.0)]])
    with pytest.raises(TypeError):
        assess.predictive_perplexity(model, [[(True, 1.0)]])
    with pytest.raises(ValueError):
        assess.predictive_perplexity(model, [[(0, -1.0)]])
    with pytest.raises(ValueError):
        assess.predictive_perplexity(model, [[(0, np.nan)]])
    with pytest.raises(ValueError):
        assess.predictive_perplexity(model, [[(0, 1.0)]], batch_size=0)
    with pytest.raises(ValueError):
        assess.predictive_perplexity(model, [[(0, 1.0)]], batch_size=1.5)

    bad_betas = [
        [0.5, 0.5],
        [],
        [[np.nan, 1.0]],
        [[-0.1, 1.1]],
        [[0.0, 0.0]],
    ]
    for beta in bad_betas:
        with pytest.raises(ValueError):
            assess.predictive_perplexity(_PredictiveModel(beta), [[(0, 1.0)]])

    class _NoTopics:
        pass

    with pytest.raises(TypeError):
        assess.predictive_perplexity(_NoTopics(), [[(0, 1.0)]])

    bad_gammas = [
        [[1.0]],
        [[-1.0, 2.0]],
        [[0.0, 0.0]],
        [[np.inf, 1.0]],
    ]
    for gamma in bad_gammas:
        with pytest.raises(ValueError):
            assess.predictive_perplexity(_PredictiveModel([[0.5, 0.5], [0.5, 0.5]], gamma=gamma),
                                         [[(0, 1.0)]])


def test_predictive_perplexity_preserves_random_state():
    class _RngModel:
        def __init__(self):
            self.random_state = np.random.RandomState(7)
            self.beta = np.array([[0.8, 0.2], [0.3, 0.7]])

        def get_topics(self):
            return self.beta

        def inference(self, docs):
            return self.random_state.gamma(2.0, 1.0, (len(docs), 2)), None

    model = _RngModel()
    corpus = [[(0, 2.0), (1, 1.0)], [(1, 3.0)]]
    before = model.random_state.get_state()
    first = assess.predictive_perplexity(model, corpus)
    after_first = model.random_state.get_state()
    second = assess.predictive_perplexity(model, corpus)
    after_second = model.random_state.get_state()
    assert first == second
    for state in (after_first, after_second):
        assert state[0] == before[0]
        assert np.array_equal(state[1], before[1])
        assert state[2:] == before[2:]


def test_predictive_perplexity_lda_model_integration():
    from pylda import corpora, models

    texts = [
        ['a', 'b', 'c'], ['b', 'c', 'd'], ['a', 'd'], ['c', 'd', 'e'],
        ['a', 'b', 'e'], ['b', 'd', 'e'], ['a', 'c'], ['b', 'e'],
        ['a', 'c', 'd'], ['b', 'c', 'e'],
    ]
    dct = corpora.Dictionary(texts)
    corpus = [dct.doc2bow(text) for text in texts]
    model = models.LdaModel(corpus=corpus[:8], id2word=dct, num_topics=2,
                            passes=2, iterations=20, random_state=42,
                            minimum_probability=0.0)
    before = model.random_state.get_state()
    ppl = assess.predictive_perplexity(model, corpus[8:])
    after = model.random_state.get_state()
    assert np.isfinite(ppl) and ppl > 1.0
    assert np.array_equal(before[1], after[1])
    assert ppl == assess.predictive_perplexity(model, corpus[8:])


def test_k_scan_uses_holdout_predictive_perplexity(monkeypatch):
    from pylda import models
    import pylda.assess._kscan as ks

    seen = {'train_ids': [], 'n_topics': []}

    class _Model:
        def __init__(self, corpus=None, id2word=None, num_topics=0, **kwargs):
            seen['train_ids'].append(sorted(w for doc in corpus for w, _ in doc))
            seen['n_topics'].append(num_topics)
            self.k = num_topics

        def get_topics(self):
            return np.full((self.k, 5), 0.2)

        def get_document_topics(self, bow, minimum_probability=0.0):
            return [(t, 1.0 / self.k) for t in range(self.k)]

    monkeypatch.setattr(models, 'LdaModel', _Model)
    monkeypatch.setattr(models, 'CoherenceModel', lambda *a, **k: type(
        'C', (), {'get_coherence': lambda self: 0.5})())

    docs = [[(i, 1.0)] for i in range(5)]
    perm = np.random.RandomState(42).permutation(5)
    test_idx = sorted(int(i) for i in perm[:2])
    train_idx = sorted(int(i) for i in perm[2:])
    table = ks.k_scan(docs, object(), ks=(2, 3), passes=1, coherence='u_mass',
                      holdout_ratio=0.4, random_state=42)
    # 两格都只用训练集的 3 篇文档，保留集 2 篇不参与训练
    assert seen['train_ids'] == [train_idx, train_idx]
    assert set(test_idx).isdisjoint(train_idx)
    # 每个主题词概率 0.2，任何 θ 下预测概率都是 0.2，困惑度应为 5
    assert table['perplexity'].tolist() == pytest.approx([5.0, 5.0])
    assert table.attrs['perplexity_metric'] == 'predictive'
    assert table.attrs['holdout_ratio'] == pytest.approx(0.4)
    assert table.attrs['n_train'] == 3 and table.attrs['n_test'] == 2


def test_k_scan_validates_holdout_and_texts():
    from pylda import corpora

    texts = [['a', 'b'], ['b', 'c'], ['a', 'c']]
    dct = corpora.Dictionary(texts)
    corpus = [dct.doc2bow(t) for t in texts]
    with pytest.raises(ValueError):
        assess.k_scan(corpus, dct, ks=(2,), holdout_ratio=1.0)
    with pytest.raises(ValueError):
        assess.k_scan(corpus[:1], dct, ks=(2,))
    with pytest.raises(ValueError):
        assess.k_scan(corpus, dct, texts=texts[:2], ks=(2,), passes=1)


def test_k_scan_runs_on_tiny_corpus():
    from pylda import corpora

    texts = [['a', 'b', 'c'], ['b', 'c', 'd'], ['a', 'd'], ['c', 'd', 'e'],
             ['a', 'b', 'e'], ['b', 'd', 'e']]
    dct = corpora.Dictionary(texts)
    corpus = [dct.doc2bow(t) for t in texts]
    table = assess.k_scan(corpus, dct, texts=texts, ks=(2, 3), passes=3,
                          coherence='u_mass')
    assert len(table) == 2
    assert (table['perplexity'] > 0).all()
    assert table['coherence'].notna().all()
    assert table.attrs['n_train'] == 5 and table.attrs['n_test'] == 1


def test_polarization_bounds():
    assert assess.polarization([1, 1, 1]) == pytest.approx(0.0)
    assert assess.polarization([1, -1, 0]) == pytest.approx(1.0)
    # 三类体系下正负各半，分母按三类算
    assert assess.polarization([1, -1, 1, -1]) == pytest.approx(0.6309, abs=1e-3)
    assert assess.polarization([1, 1, -1]) == pytest.approx(0.5794, abs=1e-3)
    # 显式声明二类体系时，正负各半到 1
    assert assess.polarization([1, -1, 1, -1], neutral=None) == pytest.approx(1.0)
    assert assess.polarization([1, 1, -1], neutral=None) == pytest.approx(0.918, abs=1e-3)


def test_sentiment_profile_columns_and_net():
    theta = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    labels = np.array([1, 1, -1, -1])
    prof = assess.sentiment_profile(theta, labels, topic_names=['a', 'b'],
                                    scores=np.array([0.9, 0.8, 0.2, 0.1]))
    row = prof.set_index('name')
    assert row.loc['a', 'net'] == pytest.approx(1.0)
    assert row.loc['b', 'net'] == pytest.approx(-1.0)
    assert row.loc['a', 'mean_score'] == pytest.approx(0.85)
    assert row.loc['a', 'enough']


def test_sentiment_profile_soft_polar_is_nan():
    theta = np.array([[0.6, 0.4], [0.3, 0.7]])
    prof = assess.sentiment_profile(theta, np.array([1, -1]), topic_names=['a', 'b'],
                                    weight='soft')
    assert prof['polar'].isna().all()


def test_sentiment_test_detects_dependence():
    prof = pd.DataFrame({
        'pos': [40, 5], 'neu': [0, 0], 'neg': [5, 40],
    })
    out = assess.sentiment_test(prof)
    assert out['p'] < 1e-6
    assert out['cramers_v'] > 0.7


def test_sentiment_test_independence_is_large_p():
    prof = pd.DataFrame({
        'pos': [20, 20], 'neu': [0, 0], 'neg': [20, 20],
    })
    out = assess.sentiment_test(prof)
    assert out['p'] == pytest.approx(1.0)
    assert out['cramers_v'] == pytest.approx(0.0)


def test_sentiment_trend_numeric_and_datetime():
    theta = np.array([[1.0, 0.0]] * 4 + [[0.0, 1.0]] * 4)
    labels = np.array([1, 1, -1, -1, 1, -1, -1, -1])
    num = assess.sentiment_trend(theta, labels, np.arange(8) + 1,
                                 topic_names=['a', 'b'], bins=2)
    assert num.attrs['periods'] == ['P1', 'P2']
    assert set(num['period']) == {'P1', 'P2'}

    times = pd.date_range('2024-01-01', periods=8, freq='MS')
    dt = assess.sentiment_trend(theta, labels, times, topic_names=['a', 'b'], freq='Q')
    periods = sorted(dt['period'].unique())
    assert len(dt) == 2 * len(periods)
    assert all(p.startswith('2024Q') for p in periods)


def test_sentiment_plots_smoke():
    import matplotlib
    matplotlib.use('Agg')

    theta = np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    labels = np.array([1, 1, -1, -1])
    scores = np.array([0.9, 0.85, 0.15, 0.2])
    prof = assess.sentiment_profile(theta, labels, topic_names=['a', 'b'], scores=scores)

    axes = assess.plot_sentiment_cloud([['干净', '安静'], ['吵', '脏'], ['好'], ['差']],
                                       labels, neutral=0, max_words=10)
    assert len(axes) == 2

    ax = assess.plot_sentiment_hist(scores, fit='beta')
    assert ax._pylda_fit['fit'] == 'beta'

    grid = assess.plot_topic_pie(prof)
    assert grid.shape[0] >= 1

    fig, (ax_bar, ax_heat) = assess.plot_sentiment_diff(prof)
    assert fig is not None

    trend = assess.sentiment_trend(theta, labels, np.arange(4), topic_names=['a', 'b'], bins=2)
    ax2 = assess.plot_sentiment_trend(trend, rolling=2)
    assert ax2 is not None

    ax3 = assess.plot_polarization(prof)
    assert ax3 is not None


def _rf_sample(seed=3, k=6, n=240):
    rng = np.random.default_rng(seed)
    theta = rng.dirichlet(np.array([1.0, 3.0, 0.6, 2.0, 0.4, 1.2][:k]), size=n)
    labels = np.where(rng.random(n) > 0.45, 1, -1)
    return assess.rf_table(theta, labels, topic_names=list('ABCDEF')[:k])


def test_fit_sentiment_dist_picks_beta():
    rng = np.random.default_rng(0)
    s = rng.beta(2.0, 5.0, size=400)
    table = assess.fit_sentiment_dist(s)
    assert list(table.columns) == ['dist', 'k', 'loglik', 'aic', 'bic', 'ks', 'p', 'params']
    assert table['aic'].is_monotonic_increasing
    # 数据来自 beta，但有限样本下韦布尔这类右偏族的 AIC 可能更低，所以
    # 断言的是 beta 在表内且与最优相差无几，而不是它必然拿第一
    assert 'beta' in set(table['dist'])
    best = float(table.loc[0, 'aic'])
    beta_aic = float(table.loc[table['dist'] == 'beta', 'aic'].iloc[0])
    assert beta_aic - best < 5.0
    # beta 的定义域固定在 0 到 1，参数里后两项应是 loc 与 scale
    params = table.loc[table['dist'] == 'beta', 'params'].iloc[0]
    assert params[-2:] == (0.0, 1.0)


def test_fit_sentiment_dist_pool_sizes():
    rng = np.random.default_rng(5)
    s = np.clip(rng.normal(0.4, 0.12, size=200), 0.01, 0.99)
    assert len(assess.fit_sentiment_dist(s, pool='core')) == 5
    assert len(assess.fit_sentiment_dist(s, pool='bounded')) >= 6
    assert len(assess.fit_sentiment_dist(s, pool='default')) >= 10
    assert len(assess.fit_sentiment_dist(s, pool='extended')) > \
        len(assess.fit_sentiment_dist(s, pool='default'))
    with pytest.raises(ValueError):
        assess.fit_sentiment_dist(s, pool='nope')
    # 离散分布不能拟合连续情感分，报错要说明原因而不是静默跳过
    with pytest.raises(ValueError, match='离散'):
        assess.fit_sentiment_dist(s, candidates=['poisson'])


def test_fit_sentiment_dist_manual_and_ks_criterion():
    rng = np.random.default_rng(1)
    s = np.clip(rng.normal(0.5, 0.1, size=300), 0.0, 1.0)
    only = assess.fit_sentiment_dist(s, candidates=['norm'])
    assert len(only) == 1 and only.loc[0, 'dist'] == 'norm'
    by_ks = assess.fit_sentiment_dist(s, criterion='ks')
    assert by_ks['p'].is_monotonic_decreasing
    assert by_ks.attrs['criterion'] == 'ks'


def test_fit_sentiment_dist_rejects_out_of_range():
    with pytest.raises(ValueError):
        assess.fit_sentiment_dist(np.array([-0.1, 0.5, 0.9]))
    with pytest.raises(ValueError):
        assess.fit_sentiment_dist(np.array([0.1, 0.5, 1.4]))


def test_plot_hist_auto_selects():
    import matplotlib
    matplotlib.use('Agg')

    rng = np.random.default_rng(2)
    s = rng.beta(3.0, 2.0, size=500)
    ax = assess.plot_sentiment_hist(s)
    info = ax._pylda_fit
    assert info['auto'] is True
    assert info['chosen'] in set(info['table']['dist'])
    assert 'table' in info and len(info['table']) >= 10


def test_indicator_diagnostics_flags_redundancy():
    rf = _rf_sample()
    diag = assess.indicator_diagnostics(rf, weights=(0.5, 0.3, 0.2))
    assert set(diag['vif'].index) == {'R', 'P', 'F'}
    assert diag['corr_pearson'].loc['R', 'R'] == pytest.approx(1.0)
    # R 与 P 在二分类下近乎共线，必须被挑出来，而不是当作两项独立证据
    assert diag['corr_pearson'].loc['R', 'P'] > 0.9
    assert any('VIF' in note or '相关' in note for note in diag['notes'])
    assert diag['score_dispersion']['std'] > 0


def test_normalization_sensitivity_affine_invariance():
    rf = _rf_sample()
    ns = assess.normalization_sensitivity(rf)
    # 同一仿射归一用于全部指标时排序必然不变，这是数学结论
    assert ns['kendall'].loc['minmax', 'zscore'] == pytest.approx(1.0)
    assert ns['max_shift']['zscore'] == 0
    # 非线性缩放会改变指标间距，允许出现位移
    assert ns['max_shift']['vector'] >= 0


def test_fusion_baseline_columns_and_symmetry():
    rf = _rf_sample()
    out = assess.fusion_baseline(rf)
    cols = list(out['ranks'].columns)
    for name in ('weighted', 'equal', 'topsis', 'geomean', 'entropy', 'critic',
                 'single_R', 'single_P', 'single_F'):
        assert name in cols
    tau = out['kendall']
    assert np.allclose(np.diag(tau.to_numpy()), 1.0)
    assert tau.loc['weighted', 'topsis'] == pytest.approx(tau.loc['topsis', 'weighted'])
    assert tau.to_numpy().min() >= -1.0 - 1e-9


def test_entropy_and_critic_weights():
    rng = np.random.default_rng(4)
    mat = rng.random((30, 3))
    we = assess.entropy_weights(mat)
    wc = assess.critic_weights(mat)
    assert we.sum() == pytest.approx(1.0) and (we >= 0).all()
    assert wc.sum() == pytest.approx(1.0) and (wc >= 0).all()
    with pytest.raises(ValueError):
        assess.entropy_weights(-np.ones((5, 2)))


def test_weight_perturb_schemes_and_report():
    rf = _rf_sample()
    for scheme in ('grid', 'dirichlet', 'interval', 'loo'):
        out = assess.weight_perturb(rf, n=12, topk=2, scheme=scheme, seed=5)
        assert out['kendall'].between(-1, 1).all()
        assert out['reversal'].between(0, 1).all()
        assert out['report']['scheme'] == scheme
        assert out['report']['n_samples'] >= 1
        assert list(out['score_band'].columns) == ['min', 'p5', 'mean', 'p95', 'max', 'base', 'shift']
        assert (out['score_band']['min'] <= out['score_band']['max'] + 1e-12).all()
    all_out = assess.weight_perturb(rf, n=12, topk=2, scheme='all', seed=5)
    assert all_out['report']['n_samples'] >= 6
    assert all_out['dispersion']['std_ratio'].notna().all()


def test_detect_sentiment_scale_five_ranges():
    assert assess.detect_sentiment_scale([-0.8, 0.0, 0.9]) == 'neg11'
    assert assess.detect_sentiment_scale([0.0, 0.5, 1.0]) == '01'
    assert assess.detect_sentiment_scale([1.0, 3.0, 5.0]) == '1_5'
    assert assess.detect_sentiment_scale([0.0, 6.0, 10.0]) == '0_10'
    assert assess.detect_sentiment_scale([0.0, 60.0, 100.0]) == '0_100'
    # 同时有负值与大于 1 的值不属于任何已知区间，不能猜
    with pytest.raises(ValueError):
        assess.detect_sentiment_scale([-2.0, 0.5])


def test_normalize_sentiment_maps_between_scales():
    out = assess.normalize_sentiment([-1.0, 0.0, 1.0], source='neg11')
    assert np.allclose(out, [0.0, 0.5, 1.0])
    out = assess.normalize_sentiment([1.0, 3.0, 5.0], source='1_5')
    assert np.allclose(out, [0.0, 0.5, 1.0])
    # auto 能认出零对称的数据，不必手写 source
    out = assess.normalize_sentiment(np.array([-0.5, 0.5]), source='auto')
    assert np.allclose(out, [0.25, 0.75])
    back = assess.normalize_sentiment([0.0, 0.5, 1.0], source='01',
                                      target='neg11')
    assert np.allclose(back, [-1.0, 0.0, 1.0])
    # 声明的区间与实际取值不符时点名报错，不静默截断
    with pytest.raises(ValueError):
        assess.normalize_sentiment([0.2, 0.4], source='1_5')
    with pytest.raises(ValueError):
        assess.normalize_sentiment([0.2, 0.4], target='0_1')


def test_fit_sentiment_dist_supports_zero_symmetric_bounds():
    rng = np.random.default_rng(7)
    s = np.clip(rng.normal(0.0, 0.4, size=200), -0.99, 0.99)
    table = assess.fit_sentiment_dist(s, candidates=['beta'], bounds=(-1.0, 1.0))
    # 定义域交给 bounds，beta 的 loc 与 scale 应被钉到 -1 与 2
    assert table.loc[0, 'params'][-2:] == (-1.0, 2.0)


def test_quadrant_labels_sit_on_their_own_side():
    import matplotlib

    matplotlib.use('Agg')

    # 左右各两点，同侧两点的纵坐标贴近，用来验交错
    table = assess.ipa([0.1, 0.12, 0.3, 0.32], [0.4, 0.41, 0.6, 0.61],
                       labels=['左一', '左二', '右一', '右二'], split=(0.2, 0.5))
    ax = assess.plot_quadrant(table)

    anns = {a.get_text(): a for a in ax.texts if a.get_text() in set(table['label'])}
    assert len(anns) == 4

    for _, row in table.iterrows():
        ann = anns[row['label']]
        dx, _ = ann.xyann
        ha = ann.get_ha()
        # 字的方向与偏移同向：左对齐配正偏移，右对齐配负偏移，
        # 居中兜底不带横向偏移，不允许反过来摆
        if ha == 'left':
            assert dx > 0
        elif ha == 'right':
            assert dx < 0
        else:
            assert ha == 'center' and dx == 0

    # 同侧上下相差不到 6% 纵向跨度时上下错开，不叠在同一高度
    assert anns['左一'].xyann[1] != anns['左二'].xyann[1]
    assert anns['右一'].xyann[1] != anns['右二'].xyann[1]

    # 落位之后按像素复核：字不压任何点，字之间不叠，也不伸出轴框
    fig = ax.figure
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    pts = ax.transData.transform(table[['x', 'y']].to_numpy(dtype=float))
    axb = ax.get_window_extent(renderer=r)
    boxes = []
    for name, ann in anns.items():
        bb = ann.get_window_extent(renderer=r)
        boxes.append((name, bb))
        assert axb.x0 - 1 <= bb.x0 and bb.x1 <= axb.x1 + 1
        assert axb.y0 - 1 <= bb.y0 and bb.y1 <= axb.y1 + 1
        for px, py in pts:
            assert not (bb.x0 <= px <= bb.x1 and bb.y0 <= py <= bb.y1), name + ' 压住了点'
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            assert not boxes[i][1].overlaps(boxes[j][1]), boxes[i][0] + ' 与 ' + boxes[j][0] + ' 叠在一起'


def _scan_table(ks, perplexity, coherence):
    return pd.DataFrame({'K': list(ks), 'perplexity': list(perplexity),
                         'coherence': list(coherence)})


def test_pick_k_elbow_does_not_jump_to_the_worst_model():
    """困惑度回升时，拐点不能选中那一格。

    这张表取自真实扫描：K 取 5 时困惑度反弹到全网格最高，K 取 7 时一致性
    最高。旧实现量到弦的垂直距离，反弹点偏最大，拐点规则因此选中 K 取 5，
    等于系统性地跳过一致性峰值去挑一个更差的模型。
    """
    table = _scan_table([4, 5, 6, 7, 8],
                        [138.704267, 142.587632, 125.855688, 130.422180, 124.962229],
                        [0.342471, 0.341771, 0.349459, 0.417334, 0.324967])
    with pytest.warns(RuntimeWarning, match='回升'):
        elbow = assess.pick_k(table, 'elbow')
    assert elbow != 5
    assert table.set_index('K').loc[elbow, 'perplexity'] <= 138.704267
    assert assess.pick_k(table, 'coherence') == 7


def test_pick_k_elbow_on_monotone_curve_hits_the_bend():
    """单调凸降的曲线上，拐点落在掉幅收窄的地方。

    困惑度按 1000 除以 K 下降，前三步降幅远大于后几步，拐点在 K 取 6 附近。
    """
    ks = [3, 4, 5, 6, 7, 8, 9, 10]
    table = _scan_table(ks, [1000.0 / k for k in ks],
                        [0.30, 0.33, 0.35, 0.36, 0.36, 0.355, 0.35, 0.34])
    assert assess.pick_k(table, 'elbow') == 6


def test_pick_k_ignores_row_order():
    """表按一致性排过序也不影响结论，内部先按 K 排。"""
    table = _scan_table([4, 5, 6, 7, 8],
                        [138.704267, 142.587632, 125.855688, 130.422180, 124.962229],
                        [0.342471, 0.341771, 0.349459, 0.417334, 0.324967])
    shuffled = table.sort_values('coherence').reset_index(drop=True)
    with pytest.warns(RuntimeWarning):
        assert assess.pick_k(shuffled, 'elbow') == assess.pick_k(table, 'elbow')


def test_pick_k_falls_back_when_no_elbow_exists():
    """困惑度全程不降说明收益已用尽，拐点不可辨认，退回一致性峰值并告警。"""
    table = _scan_table([3, 4, 5, 6], [120.0, 120.0, 120.0, 120.0],
                        [0.30, 0.40, 0.35, 0.32])
    with pytest.warns(RuntimeWarning, match='没有可辨认的内部拐点'):
        assert assess.pick_k(table, 'elbow') == 4


def test_pick_k_elbow_falls_back_on_overall_rising_curve():
    """困惑度随 K 整体上升时收益递减假设不成立，直接退回一致性峰值。"""
    table = _scan_table([3, 4, 5, 6], [200.0, 230.0, 260.0, 300.0],
                        [0.30, 0.40, 0.35, 0.32])
    with pytest.warns(RuntimeWarning, match='整体上升'):
        assert assess.pick_k(table, 'elbow') == 4


def test_pick_k_tradeoff_prefers_big_perplexity_gain_for_small_coherence_loss():
    """次优K一致性低百分之一而困惑度低百分之二十时应选次优。"""
    table = _scan_table([3, 5], [120.0, 96.0], [0.400, 0.396])
    assert assess.pick_k(table) == 5
    assert assess.pick_k(table, 'tradeoff') == 5
    assert assess.pick_k(table, 'coherence') == 3


def test_pick_k_tradeoff_keeps_coherence_primary_when_gain_is_small():
    """困惑度只低百分之一时，抵不过百分之一的一致性损失。"""
    table = _scan_table([3, 5], [100.0, 99.0], [0.400, 0.396])
    assert assess.pick_k(table, 'tradeoff') == 3


def test_pick_k_tradeoff_weight_controls_exchange_rate():
    table = _scan_table([3, 5], [120.0, 96.0], [0.400, 0.396])
    assert assess.pick_k(table, 'tradeoff', perplexity_weight=0.0) == 3
    assert assess.pick_k(table, 'tradeoff', perplexity_weight=10.0) == 5


def test_pick_k_tradeoff_handles_negative_coherence():
    """u_mass为负值时按相对最优值计算损失，不取对数也不截断。"""
    table = _scan_table([2, 4], [200.0, 150.0], [-1.20, -1.24])
    assert assess.pick_k(table, 'tradeoff') == 4


def test_pick_k_tradeoff_filters_invalid_rows_and_ties_to_smaller_k():
    table = _scan_table([2, 3, 4, 5], [np.inf, 100.0, np.nan, 80.0],
                        [0.50, 0.40, 0.45, 0.30])
    assert assess.pick_k(table, 'tradeoff') == 3
    tied = _scan_table([5, 3], [100.0, 100.0], [0.40, 0.40])
    assert assess.pick_k(tied, 'tradeoff') == 3


def test_pick_k_tradeoff_validates_weight_and_valid_rows():
    table = _scan_table([3, 4], [100.0, 90.0], [0.4, 0.35])
    with pytest.raises(ValueError):
        assess.pick_k(table, 'tradeoff', perplexity_weight=-0.1)
    with pytest.raises(ValueError):
        assess.pick_k(table, 'tradeoff', perplexity_weight=np.nan)
    bad = _scan_table([3, 4], [np.inf, -1.0], [np.nan, 0.4])
    with pytest.raises(ValueError, match='共同有效取值'):
        assess.pick_k(bad, 'tradeoff')
    with pytest.raises(ValueError):
        assess.pick_k(table, 'unknown')
