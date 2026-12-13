# -*- coding: utf-8 -*-
"""qca 包的公式与行为测试。

断言都对着手算结果写，不拿实现自己的输出当标准。
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from pylda import qca


def _crisp(values, threshold=0.5):
    return qca.calibrate(values, anchors=threshold, method='crisp')


def test_calibrate_hits_three_anchors():
    x = np.array([0.05, 0.30, 0.50, 0.75, 0.95])
    out = qca.calibrate(x, anchors=(0.05, 0.50, 0.95))
    assert out.iloc[0] == pytest.approx(0.0, abs=1e-6)
    assert out.iloc[2] == pytest.approx(0.5, abs=1e-6)
    assert out.iloc[4] == pytest.approx(1.0, abs=1e-6)
    assert (np.diff(out.to_numpy()) > 0).all()


def test_calibrate_is_monotone_and_bounded():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, 200)
    out = qca.calibrate(x).to_numpy()
    assert out.min() >= 0.0 and out.max() <= 1.0
    order = np.argsort(x)
    assert (np.diff(out[order]) >= -1e-12).all()


def test_calibrate_rejects_bad_anchors():
    with pytest.raises(ValueError):
        qca.calibrate(np.linspace(0, 1, 10), anchors=(0.5, 0.3, 0.9))


def test_calibrate_frame_records_anchors():
    frame = pd.DataFrame({'a': np.linspace(0, 1, 20), 'b': np.linspace(1, 2, 20)})
    out = qca.calibrate_frame(frame)
    assert set(out.attrs['calibration']) == {'a', 'b'}
    assert out['b'].min() >= 0.0 and out['b'].max() <= 1.0


def test_necessity_matches_hand_calculation():
    x = np.array([1.0, 1.0, 0.0, 0.0])
    y = np.array([1.0, 0.0, 1.0, 0.0])
    table = qca.necessity(x, y, labels=['C'], include_negation=False)
    row = table.iloc[0]
    assert row['consistency'] == pytest.approx(0.5)
    assert row['coverage'] == pytest.approx(0.5)
    assert row['ron'] == pytest.approx(2.0 / 3.0)


def test_truthtable_counts_and_flags():
    cond = pd.DataFrame({'A': [1, 1, 0, 0], 'B': [1, 0, 1, 0]})
    y = np.array([1.0, 0.0, 0.0, 0.0])
    table = qca.truthtable(cond, y, freq=1, incl=0.9)
    assert len(table) == 4
    assert table.attrs['positive'] == 1
    pos = table[table['outcome'] == 1]
    assert pos.iloc[0]['pattern'] == '11'


def test_minimize_and_solution():
    cond = pd.DataFrame({'A': [1, 1, 0, 0], 'B': [1, 0, 1, 0]})
    y = np.array([1.0, 0.0, 0.0, 0.0])
    result = qca.minimize(cond, y, solution='complex')
    assert result['actual_solution'] == 'complex'
    assert result['stats']['n_terms'] == 1
    term = result['terms'][0]
    assert term['expression'] == 'A * B'
    assert term['incl'] == pytest.approx(1.0)


def test_qmc_cover_for_or_function():
    from pylda.qca._minimize import _minimum_cover, _prime_implicants

    primes = _prime_implicants(['11', '10', '01'])
    selected = _minimum_cover(primes, {1, 2, 3}, 2)
    assert len(selected) == 2
    assert set(selected) == {'1-', '-1'}


def test_intermediate_without_directional_falls_back_like_r():
    cond = pd.DataFrame({'A': [1, 1, 0, 0], 'B': [1, 0, 1, 0]})
    y = np.array([1.0, 0.0, 0.0, 0.0])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = qca.minimize(cond, y, solution='intermediate')
    assert result['actual_solution'] == 'complex'
    assert result['diagnostics']['directional_given'] is False
    assert result['diagnostics']['remainders_used'] == 0
    assert any('方向性期望' in str(w.message) for w in caught)


def test_parsimonious_is_not_longer_than_complex():
    rng = np.random.default_rng(11)
    n = 40
    cond = pd.DataFrame(rng.uniform(0, 1, (n, 5)), columns=list('ABCDE'))
    y = pd.Series(cond.mean(axis=1).to_numpy())
    y = qca.calibrate(y).to_numpy()
    comp = qca.minimize(cond, y, freq=1, incl=0.85, solution='complex')
    pars = qca.minimize(cond, y, freq=1, incl=0.85, solution='parsimonious')
    assert pars['stats']['n_terms'] <= comp['stats']['n_terms']


def test_core_conditions_marks_shared_terms():
    pars = {'terms': [{'conditions': [('A', 1), ('B', 0)]}]}
    inter = {'terms': [{'conditions': [('A', 1), ('B', 0), ('C', 1)]}]}
    table = qca.core_conditions(pars, inter)
    roles = dict(zip(zip(table['condition'], table['polarity']), table['role']))
    assert roles[('A', 1)] == 'core'
    assert roles[('B', 0)] == 'core'
    assert roles[('C', 1)] == 'peripheral'


def test_minimize_rejects_too_many_conditions():
    cond = pd.DataFrame(np.zeros((4, 11)), columns=['C%d' % i for i in range(11)])
    with pytest.raises(ValueError):
        qca.minimize(cond, np.zeros(4), max_conditions=10)


def test_calibrate_scales_anchors_with_out_of_range_values():
    # 1 到 7 的量表配同尺度锚点，锚点必须跟着 min-max 一起缩，
    # 否则 logit 截断到同一点，上下两段的分母同时为零
    x = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        out = qca.calibrate(x, anchors=(1.5, 4.0, 6.5))
    assert out.attrs['scaled'] is True
    assert out.attrs['anchors_original'] == (1.5, 4.0, 6.5)
    values = out.to_numpy()
    assert np.isfinite(values).all()
    assert values.min() < 0.1 and values.max() > 0.9
    assert np.all(np.diff(values) > 0)


def test_truthtable_membership_respects_literal_direction():
    # 组态 01 的隶属度是 min(1 减 A, B)。若直接拿原值取最小，分母会落到 0，
    # 一致性被压成 0，正例会全判成负例
    cond = pd.DataFrame({'A': [0.0], 'B': [1.0]})
    y = np.array([1.0])
    table = qca.truthtable(cond, y, freq=1, incl=0.9)
    row = table[table['pattern'] == '01'].iloc[0]
    assert row['incl'] == pytest.approx(1.0)
    assert row['outcome'] == 1


def test_minimum_cover_keeps_one_of_equal_primes():
    # 两个素蕴含项对正目标的覆盖集完全相同，支配消解只能留一个。
    # 按子集互判会把两者同时删除，cover 变空后取最大覆盖目标即崩
    from pylda.qca._minimize import _minimum_cover

    selected = _minimum_cover(['0-0', '00-'], {0}, 3)
    assert selected == ['0-0']


def test_equivalent_primes_reach_minimize():
    # 正组态只有 000，001 与 010 作为兼容余项进入中间解。这条路能从
    # 公开接口走到等价素蕴含项，不是内部函数才有的边界
    cond = pd.DataFrame({'C1': [0.0, 0.0], 'C2': [0.0, 1.0], 'C3': [0.0, 1.0]})
    y = np.array([1.0, 0.0])
    result = qca.minimize(cond, y, freq=1, incl=0.5, solution='intermediate',
                          directional={'C1': 0})
    assert result['diagnostics']['remainders_used'] == 2
    assert len(result['terms']) == 1
    assert result['terms'][0]['pattern'] == '0-0'
    assert result['stats']['incl'] == pytest.approx(1.0)
