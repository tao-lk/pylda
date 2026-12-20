# -*- coding: utf-8 -*-
"""geo 子包的接口与数值性质测试。

只覆盖新增模块：不触碰 models 与 vis 的既有断言。数值断言取
可解析的守恒式与符号关系，避免把具体实现细节写死成回归基线。
"""

import json
import os
import tempfile
import unittest

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import pylda.geo as geo


def _grid_points(nx=4, ny=4):
    xs, ys = np.meshgrid(np.arange(nx), np.arange(ny))
    return np.column_stack([xs.ravel(), ys.ravel()]).astype('float64')


class TestUnits(unittest.TestCase):

    def test_grid_and_assign(self):
        units = geo.grid_units((0.0, 0.0, 1.0, 1.0), 0.5, prefix='t')
        self.assertEqual(len(units), 4)
        self.assertIn('unit_id', units.columns)

        coords = np.array([[0.1, 0.1], [0.6, 0.6], [0.9, 0.9]])
        out = geo.assign_units(coords, units)
        self.assertEqual(len(out), 3)
        self.assertTrue(out['matched'].all())
        self.assertEqual(out['unit_id'].nunique(), 2)

    def test_assign_keeps_unit_ids_from_frame(self):
        units = geo.grid_units((0.0, 0.0, 1.0, 1.0), 0.5, prefix='k')
        coords = np.array([[0.1, 0.1]])
        out = geo.assign_units(coords, units)
        self.assertIn(out['unit_id'].iloc[0], set(units['unit_id']))

    def test_centroids_align_with_units(self):
        units = geo.grid_units((0.0, 0.0, 1.0, 1.0), 0.5)
        cen = geo.unit_centroids(units)
        self.assertEqual(len(cen), len(units))
        self.assertEqual(set(cen['unit_id']), set(units['unit_id']))
        self.assertEqual(set(np.round(cen['x'].unique(), 6)), {0.25, 0.75})

    def test_buffer_units(self):
        coords = np.array([[105.0, 30.0], [105.1, 30.1]])
        buf = geo.buffer_units(coords, 500.0)
        self.assertEqual(len(buf), 2)
        self.assertIn('geometry', buf.columns)
        # 半径按米给，纬度方向跨度应约为 2 * 500 米换算成度，
        # 直接拿弧度当度会让缓冲面小五十多倍
        minx, miny, maxx, maxy = buf.loc[0, 'geometry'].bounds
        self.assertAlmostEqual(maxy - miny, 2 * 500.0 / 111320.0, places=3)


class TestAggregate(unittest.TestCase):

    def setUp(self):
        self.topic = np.array([[0.7, 0.3], [0.2, 0.8], [0.5, 0.5], [0.9, 0.1]])
        self.unit = np.array(['a', 'a', 'b', None], dtype=object)
        self.senti = np.array([0.5, -0.2, 0.1, 0.9])

    def test_unit_table_columns_and_counts(self):
        table = geo.unit_table(self.topic, self.unit, sentiment=self.senti)
        self.assertEqual(table['n'].sum(), 3)
        self.assertEqual(table.attrs['dropped'], 1)
        for col in ('topic_0', 'topic_1', 'sentiment_mean',
                    'sentiment_pos_share', 'sentiment_neg_share'):
            self.assertIn(col, table.columns)

    def test_zero_sample_units_stay_empty(self):
        table = geo.unit_table(self.topic, self.unit, sentiment=self.senti,
                               all_units=['a', 'b', 'c'])
        self.assertEqual(len(table), 3)
        self.assertTrue(np.isnan(table.loc['c', 'n']))
        self.assertTrue(np.isnan(table.loc['c', 'topic_0']))

    def test_time_grouping(self):
        time = np.array(['T1', 'T2', 'T1', 'T1'])
        table = geo.unit_table(self.topic, self.unit, time=time)
        self.assertEqual(len(table), 3)
        self.assertIn('time', table.index.names)

    def test_sentiment_threshold_follows_scale(self):
        # 全非负的分数按 0 到 1 处理，中性在 0.5，不能沿用对零对称的 0
        senti01 = np.array([0.2, 0.8, 0.4, 0.9])
        table = geo.unit_table(self.topic, self.unit, sentiment=senti01)
        self.assertAlmostEqual(table.attrs['sentiment_threshold'], 0.5)
        self.assertAlmostEqual(table.loc['a', 'sentiment_pos_share'], 0.5)
        self.assertAlmostEqual(table.loc['a', 'sentiment_neg_share'], 0.5)
        # 有负值时回到对零对称的口径
        table2 = geo.unit_table(self.topic, self.unit, sentiment=self.senti)
        self.assertAlmostEqual(table2.attrs['sentiment_threshold'], 0.0)
        # 显式给的分界优先，正负两侧都按它判
        table3 = geo.unit_table(self.topic, self.unit, sentiment=senti01,
                                sentiment_threshold=0.3)
        self.assertAlmostEqual(table3.loc['a', 'sentiment_neg_share'], 0.5)


class TestStats(unittest.TestCase):

    def test_weights_knn_shape(self):
        coords = _grid_points()
        w = geo.weights_knn(coords, k=3, metric='euclidean')
        self.assertEqual(w.shape, (16, 16))
        self.assertTrue((np.asarray(w.sum(axis=1)).ravel() == 3).all())
        self.assertTrue((w.diagonal() == 0).all())

    def test_row_standardize(self):
        coords = _grid_points()
        w = geo.row_standardize(geo.weights_knn(coords, k=3, metric='euclidean'))
        sums = np.asarray(w.sum(axis=1)).ravel()
        self.assertTrue(np.allclose(sums, 1.0))

    def test_morans_expected_value(self):
        coords = _grid_points()
        w = geo.weights_knn(coords, k=4, metric='euclidean')
        values = coords[:, 0]
        out = geo.morans_i(values, w)
        self.assertAlmostEqual(out['EI'], -1.0 / 15.0, places=10)
        self.assertGreater(out['I'], 0.3)
        self.assertEqual(out['n'], 16)

    def test_morans_permutation_p(self):
        coords = _grid_points()
        w = geo.weights_knn(coords, k=4, metric='euclidean')
        out = geo.morans_i(coords[:, 0], w, permutations=99)
        self.assertIn('p_sim', out)
        self.assertGreaterEqual(out['p_sim'], 0.0)
        self.assertLessEqual(out['p_sim'], 1.0)

    def test_getis_flags_center(self):
        coords = _grid_points(5, 5)
        w = geo.weights_knn(coords, k=4, metric='euclidean')
        values = np.ones(25, dtype='float64')
        values[12] = 100.0
        out = geo.getis_ord_gi(values, w)
        # 高值点自身计入 Gi*，其局部统计量应取到全场最大值，
        # 紧邻它的几个点共享同一批邻居，会并列，不要求唯一
        self.assertTrue(np.isclose(out['gi'].max(), out['gi'][12]))
        self.assertGreater(out['z'][12], out['z'][0])
        self.assertEqual(out['gi'].shape, (25,))
        # 解析方差为负时整列 z 会被截成零，热点图全变不显著
        self.assertGreater(float(np.abs(out['z']).max()), 0.0)

    def test_kde_peak_near_point(self):
        coords = np.array([[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
        grid = geo.kde_grid(coords, cell_size=100.0, bandwidth_m=300.0)
        peak = np.unravel_index(np.argmax(grid['density']), grid['density'].shape)
        self.assertLess(abs(grid['x'][peak[0]]), 250.0)
        self.assertLess(abs(grid['y'][peak[1]]), 250.0)
        self.assertGreater(grid['density'].max(), 0.0)

    def test_getis_variance_matches_ord_getis(self):
        # 四单元环形邻接，手算 Ord 与 Getis 1995 的解析方差
        # 第一因子是 W_i(n - W_i) / (n^2 (n - 1))，分母写成 (n-1)(n-2)
        # 会把 z 压低三倍以上，热点全部落进不显著
        from scipy import sparse

        w = sparse.csr_matrix(np.array([
            [1.0, 1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0, 0.0],
            [0.0, 1.0, 1.0, 1.0],
            [1.0, 0.0, 1.0, 1.0],
        ]))
        x = np.array([1.0, 2.0, 4.0, 8.0])
        out = geo.getis_ord_gi(x, w)
        # n=4, wi=3, wi2=3, xsum=15, xsq=85
        # base = 4*85/225 - 1, var = 3/(16*3) * base, sd = 0.17873
        sd = np.sqrt((4 * 3 - 9) / (16 * 3) * (4 * 85 / 225.0 - 1))
        expected = (np.array([11.0, 7.0, 14.0, 13.0]) / 15 - 0.75) / sd
        self.assertTrue(np.allclose(out['z'], expected, atol=1e-6))


class TestCluster(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(3)
        block = np.eye(3)
        self.topic = np.vstack([
            block[i] + rng.normal(0, 0.05, (20, 3)) for i in range(3)
        ])
        self.topic = np.clip(self.topic, 0, None)
        self.topic = self.topic / self.topic.sum(axis=1, keepdims=True)
        self.coords = np.vstack([
            np.column_stack([np.full(20, 0.01 * i), np.zeros(20)]) for i in range(3)
        ])

    def test_cluster_topics(self):
        out = geo.cluster_topics(self.topic, k=3)
        self.assertEqual(len(out['labels']), 60)
        self.assertEqual(out['centers'].shape, (3, 3))
        self.assertEqual(len(set(out['labels'])), 3)

    def test_cluster_topics_hierarchical(self):
        out = geo.cluster_topics(self.topic, k=3, method='hierarchical')
        self.assertEqual(len(out['labels']), 60)
        self.assertEqual(max(set(out['labels'])), 2)

    def test_cluster_spatiotemporal(self):
        out = geo.cluster_spatiotemporal(self.coords, self.topic, eps=20000.0,
                                         min_samples=3)
        self.assertEqual(out['labels'].shape, (60,))
        self.assertGreaterEqual(out['n_clusters'], 1)
        self.assertGreaterEqual(out['noise_ratio'], 0.0)


class TestTrend(unittest.TestCase):

    def test_mann_kendall_increasing(self):
        out = geo.mann_kendall([1.0, 1.2, 1.5, 1.9, 2.2, 2.6])
        self.assertEqual(out['trend'], 'increasing')
        self.assertLess(out['p'], 0.05)
        self.assertGreater(out['tau'], 0.9)

    def test_mann_kendall_no_trend(self):
        out = geo.mann_kendall([1.0, 1.1, 0.9, 1.05, 0.95, 1.0])
        self.assertEqual(out['trend'], 'no trend')

    def test_emerging_hotspot_labels(self):
        z = np.array([
            [3.0, 2.6, -2.8, 0.2],
            [3.2, 0.1, -0.2, 0.3],
        ])
        out = geo.emerging_hotspot(z)
        self.assertEqual(out['labels'].tolist(),
                         ['持续热点', '衰减热点', '衰减冷点', '不显著'])

    def test_emerging_hotspot_all_mode(self):
        z = np.array([
            [3.0, 3.0],
            [3.0, 0.0],
            [3.0, 3.0],
        ])
        out = geo.emerging_hotspot(z, mode='all')
        self.assertEqual(out['labels'].tolist(), ['持续热点', '不显著'])


class TestViz(unittest.TestCase):

    def setUp(self):
        self.units = geo.grid_units((0.0, 0.0, 1.0, 1.0), 0.5, prefix='v')
        self.topic = np.array([[0.7, 0.3], [0.2, 0.8], [0.5, 0.5], [0.9, 0.1]])
        self.unit_ids = np.array(['v0_0', 'v0_1', 'v1_0', 'v1_1'], dtype=object)
        self.table = geo.unit_table(self.topic, self.unit_ids,
                                    sentiment=np.array([0.5, -0.2, 0.1, 0.6]))

    def tearDown(self):
        plt.close('all')

    def test_choropleth(self):
        fig, ax = geo.plot_choropleth(self.table, self.units, 'topic_0')
        self.assertGreater(len(ax.patches), 0)
        self.assertEqual(fig, ax.figure)

    def test_choropleth_rejects_multiple_periods(self):
        time = np.array(['T1', 'T1', 'T2', 'T2'])
        table = geo.unit_table(self.topic, self.unit_ids, time=time)
        with self.assertRaises(ValueError):
            geo.plot_choropleth(table, self.units, 'topic_0')
        fig, ax = geo.plot_choropleth(table, self.units, 'topic_0', time='T1')
        self.assertGreater(len(ax.patches), 0)

    def test_kde_plot(self):
        coords = np.array([[0.2, 0.2], [0.2, 0.2], [0.8, 0.8]])
        grid = geo.kde_grid(coords, cell_size=0.02, bandwidth_m=3000.0)
        fig, ax = geo.plot_kde(grid)
        self.assertEqual(fig, ax.figure)
        # 零密度区不参与分级，否则整幅底色被涂成最低一级
        fig2, ax2 = geo.plot_kde(grid, mask_ratio=0.2)
        self.assertEqual(fig2, ax2.figure)

    def test_kde_plot_uses_degrees_by_default(self):
        # 默认走经纬度网格，否则与行政区底图差三个数量级，底图会被压成一点
        coords = np.array([[104.05, 30.65], [104.06, 30.66], [104.10, 30.70]])
        grid = geo.kde_grid(coords, cell_size=0.01, bandwidth_m=2000.0)
        fig, ax = geo.plot_kde(grid)
        x0, x1 = ax.get_xlim()
        self.assertGreater(x0, 100.0)
        self.assertLess(x1, 110.0)
        with self.assertRaises(ValueError):
            geo.plot_kde(grid, coords='latlon')

    def test_hotspot_plot(self):
        table = self.table.copy()
        table['z'] = [3.0, -2.5, 0.5, 1.8]
        fig, ax = geo.plot_hotspot(table, self.units, z_col='z')
        self.assertGreater(len(ax.patches), 0)

    def test_panels(self):
        fig, axes = geo.plot_panels({'A': self.table, 'B': self.table},
                                    self.units, 'topic_0')
        self.assertEqual(len(axes), 2)
        self.assertIsNotNone(fig)

    def test_series(self):
        fig, ax = geo.plot_series({'a': [1, 2, 3], 'b': [3, 2, 1]})
        self.assertEqual(len(ax.lines), 2)

    def test_sankey_shapes(self):
        flows = [('a', 'x', 3.0), ('a', 'y', 1.0), ('b', 'y', 2.0)]
        fig, ax = geo.plot_sankey(flows)
        self.assertGreaterEqual(len(ax.patches), 4)

    def test_sankey_order_pins_both_columns(self):
        # 同一批主题比较首末份额时，两列顺序必须一致，否则连线交叉
        flows = [('a', 'a', 0.4), ('b', 'b', 0.3), ('b', 'b2', 0.2),
                 ('a2', 'a', 0.1)]
        fig, ax = geo.plot_sankey(flows, order=['a', 'b'])
        labels = [t.get_text() for t in ax.texts]
        self.assertEqual(labels[0], 'a')
        self.assertEqual(labels[1], 'b')

    def test_classify_hotspot(self):
        labels, crit = geo.classify_hotspot(np.array([3.2, 2.2, 1.7, 0.0, -3.2]))
        self.assertEqual(labels[0], '极显著热点')
        self.assertEqual(labels[2], '边缘热点')
        self.assertEqual(labels[3], '不显著')
        self.assertEqual(labels[4], '极显著冷点')
        self.assertGreater(crit['crit'], 0)

    def test_plot_outline(self):
        fig, ax = geo.plot_outline(self.units)
        self.assertGreater(len(ax.patches), 0)
        self.assertEqual(fig, ax.figure)

    def test_annotate_min_area_skips_small_cells(self):
        # 每格面积 0.25，门槛抬到 0.3 时不该落任何数字
        fig, ax = geo.plot_choropleth(self.table, self.units, 'topic_0',
                                      annotate=True, annotate_min_area=0.3)
        self.assertEqual(len([t for t in ax.texts if '%' not in t.get_text()
                              and t.get_text()]), 0)

    def test_panels_share_view_limits(self):
        # 一个面板缺单元时视野仍要与其他面板一致，否则缩放差会被读成格局变化
        partial = self.table.iloc[:2].copy()
        fig, axes = geo.plot_panels({'A': self.table, 'B': partial},
                                    self.units, 'topic_0')
        self.assertAlmostEqual(axes[0].get_xlim()[0], axes[1].get_xlim()[0], places=6)
        self.assertAlmostEqual(axes[0].get_ylim()[1], axes[1].get_ylim()[1], places=6)


class TestIO(unittest.TestCase):

    def test_roundtrip_keeps_properties(self):
        units = geo.grid_units((0.0, 0.0, 1.0, 1.0), 0.5, prefix='r')
        topic = np.array([[0.7, 0.3], [0.2, 0.8], [0.5, 0.5], [0.9, 0.1]])
        table = geo.unit_table(topic, np.array(['r0_0', 'r0_1', 'r1_0', 'r1_1'],
                                               dtype=object))
        payload = geo.to_geojson(table, units, value_cols=['topic_0', 'n'])

        path = os.path.join(tempfile.mkdtemp(prefix='geo_io_'), 'units.geojson')
        with open(path, 'w', encoding='utf-8') as fh:
            json.dump(payload, fh, ensure_ascii=False)

        back = geo.read_units(path, as_frame=True)
        self.assertIn('topic_0', back.columns)
        self.assertIn('geometry', back.columns)
        self.assertEqual(len(back), 4)
        self.assertTrue(np.allclose(np.sort(back['topic_0'].values),
                                    np.sort(table['topic_0'].values)))


class TestPackageSurface(unittest.TestCase):

    def test_all_exports_resolve(self):
        for name in geo.__all__:
            self.assertTrue(callable(getattr(geo, name)), name)

    def test_geo_not_imported_by_package(self):
        import pylda
        self.assertTrue(hasattr(pylda, '__version__'))
        self.assertNotIn('pylda.geo', pylda.__dict__)

    def test_missing_dependency_names_the_extra(self):
        from pylda.geo import _deps

        with self.assertRaises(ImportError) as ctx:
            _deps.require('definitely_absent_module_xyz', extra='geo3d')
        self.assertIn('pylda-topic[geo3d]', str(ctx.exception))


class TestTopicHelpers(unittest.TestCase):

    def _model(self):
        class _M(object):
            num_topics = 3

            def show_topic(self, t, topn=10):
                words = [['污水', '空气', '河道'], ['拥堵', '地铁', '班次'],
                         ['公积金', '电梯', '房价']][t]
                return [(w, 1.0 / (i + 1)) for i, w in enumerate(words[:topn])]
        return _M()

    def test_topic_vectors_shape(self):
        vecs = geo.topic_vectors(self._model(), topn=2)
        self.assertEqual(len(vecs), 3)
        self.assertEqual(len(vecs[0]), 2)
        self.assertAlmostEqual(sum(vecs[1].values()), 1.0 + 0.5, places=6)

    def test_align_topics_recovers_permutation(self):
        base = geo.topic_vectors(self._model())
        moved = [base[2], base[0], base[1]]
        mapping = geo.align_topics(moved, base)
        self.assertEqual(mapping, [2, 0, 1])

    def test_match_topics_is_one_to_one(self):
        words = geo.topic_vectors(self._model(), topn=10)
        words = [[w for w in v] for v in words]
        pick = geo.match_topics(words, {'环境': ['污水', '空气'], '交通': ['拥堵', '地铁'],
                                        '住房': ['公积金', '电梯']})
        self.assertEqual(len(set(pick.values())), 3)

    def test_topic_shares_rows_sum_to_one(self):
        doc_topic = np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3],
                              [0.1, 0.1, 0.8], [0.3, 0.3, 0.4]])
        keys = np.array(['a', 'a', 'b', 'b'])
        frame = geo.topic_shares(doc_topic, keys=keys)
        self.assertTrue(np.allclose(frame.sum(axis=1).values, 1.0))

    def test_topic_shares_mapping_moves_columns(self):
        doc_topic = np.array([[0.7, 0.2, 0.1], [0.6, 0.3, 0.1]])
        plain = geo.topic_shares(doc_topic)
        moved = geo.topic_shares(doc_topic, mapping=[2, 0, 1])
        # 位置 2 应该装着原来的第 0 列
        self.assertAlmostEqual(moved.iloc[0, 2], plain.iloc[0, 0], places=6)


class TestPlotHelpers(unittest.TestCase):

    def tearDown(self):
        plt.close('all')

    def test_plot_matrix_draws_all_cells(self):
        vals = np.array([[0.1, 0.9], [0.5, 0.3]])
        fig, ax = geo.plot_matrix(vals, row_labels=['甲', '乙'],
                                  col_labels=['x', 'y'], cbar_label='占比')
        self.assertEqual(len(ax.texts), 4)
        self.assertEqual(ax.get_title(), '')
        plt.close(fig)

    def test_plot_stack_normalises_and_annotates(self):
        shares = np.array([[0.6, 0.4], [0.2, 0.8]])
        fig, ax = geo.plot_stack(shares, xticklabels=['t1', 't2'])
        texts = [t.get_text() for t in ax.texts]
        self.assertIn('60%', texts)
        self.assertIn('80%', texts)
        plt.close(fig)

    def test_plot_labels_places_one_text_per_unit(self):
        units = geo.grid_units((0.0, 0.0, 1.0, 1.0), 0.5, prefix='t')
        fig, ax = plt.subplots()
        vals = dict((u, 0.25) for u in units['unit_id'])
        geo.plot_labels(units, ax=ax, fmt='{:.2f}', values=vals)
        texts = [t.get_text() for t in ax.texts]
        self.assertEqual(len(texts), len(units))
        # 两行文本，第一行是数值，第二行是单元名
        self.assertTrue(all(t.startswith('0.25') for t in texts))
        plt.close(fig)

    def test_annotate_mode_accepts_bools(self):
        from pylda.geo.viz import _annotate_mode
        self.assertEqual(_annotate_mode(True), 'value')
        self.assertEqual(_annotate_mode(False), 'none')
        self.assertEqual(_annotate_mode('both'), 'both')
        with self.assertRaises(ValueError):
            _annotate_mode('wherever')


class TestPlotLayout(unittest.TestCase):

    def setUp(self):
        self.units = geo.grid_units((0.0, 0.0, 4.0, 3.0), 1.0, prefix='ly')
        ids = np.array(list(self.units['unit_id']), dtype=object)
        vals = np.linspace(0.08, 0.92, len(ids))
        self.table = geo.unit_table(np.column_stack([vals, 1 - vals]), ids)
        self.table['topic_0'] = vals
        self.table['z'] = np.array([3.1, 2.7, 2.2, 1.8, 1.0, 0.0, -0.5, -1.5,
                                    -2.2, -2.7, -3.1, 0.4])

    def tearDown(self):
        plt.close('all')

    def test_map_title_keeps_top_margin(self):
        fig, ax = geo.plot_choropleth(
            self.table, self.units, 'topic_0', title='区域分布对比', dpi=100)
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        title = ax.title.get_window_extent(r)
        fig_h = fig.get_figheight() * 100.0
        self.assertGreaterEqual(fig_h - title.y1, 18.0)

    def test_small_figsize_still_reserves_title_margin(self):
        fig, ax = geo.plot_outline(
            self.units, title='第一行标题\n第二行标题',
            figsize=(3.0, 1.0), dpi=100)
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        title = ax.title.get_window_extent(r)
        fig_h = fig.get_figheight() * 100.0
        self.assertGreaterEqual(fig_h - title.y1, 18.0)

    def test_hotspot_legend_inside_canvas(self):
        fig, ax = geo.plot_hotspot(
            self.table, self.units, z_col='z', annotate=True,
            title='冷热点', dpi=100)
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        legend = ax.get_legend()
        self.assertIsNotNone(legend)
        lb = legend.get_window_extent(r)
        self.assertGreaterEqual(lb.x0, 0.0)
        self.assertLessEqual(lb.x1, fig.get_figwidth() * 100.0 + 1.0)

    def test_annotation_stays_in_axes_and_clear_of_colorbar(self):
        fig, ax = geo.plot_choropleth(
            self.table, self.units, 'topic_0', annotate=True,
            title='带标注', dpi=100)
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        ab = ax.get_window_extent(r)
        self.assertGreaterEqual(len(fig.axes), 2)
        cax = fig.axes[1].get_window_extent(r)
        for t in ax.texts:
            if not t.get_text():
                continue
            b = t.get_window_extent(r)
            self.assertGreaterEqual(b.x0, ab.x0 - 1.0)
            self.assertLessEqual(b.x1, ab.x1 + 1.0)
            self.assertLess(b.x1, cax.x0)

    def test_panels_suptitle_and_panel_titles_separated(self):
        fig, axes = geo.plot_panels(
            {'A': self.table, 'B': self.table}, self.units, 'topic_0',
            ncols=2, suptitle='多期区域对比', titles=['第一期', '第二期'],
            dpi=100)
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        sup = fig.texts[0].get_window_extent(r)
        pt = axes[0].title.get_window_extent(r)
        fig_h = fig.get_figheight() * 100.0
        self.assertGreaterEqual(fig_h - sup.y1, 18.0)
        self.assertGreater(sup.y0, pt.y1 + 2.0)

    def test_matrix_shrinks_and_rotates_crowded_labels(self):
        rng = np.random.RandomState(3)
        fig_small, ax_small = geo.plot_matrix(
            rng.rand(2, 3), row_labels=['甲', '乙'],
            col_labels=['列0', '列1', '列2'], annotate=True, title='矩阵')
        small_font = ax_small.texts[0].get_fontproperties().get_size_in_points()
        fig_big, ax_big = geo.plot_matrix(
            rng.rand(2, 20), row_labels=['甲', '乙'],
            col_labels=['列%d' % i for i in range(20)],
            annotate=True, title='矩阵')
        big_font = ax_big.texts[0].get_fontproperties().get_size_in_points()
        self.assertLess(big_font, small_font)
        rotations = [lab.get_rotation() for lab in ax_big.get_xticklabels()]
        self.assertTrue(any(abs(v) > 5 for v in rotations))
        plt.close(fig_small)
        plt.close(fig_big)

    def test_stack_text_contrast_adapts_to_band(self):
        import pandas as pd
        frame = pd.DataFrame([[5.0, 3.0], [4.0, 2.0]], columns=['蓝带', '橙带'])
        fig, ax = geo.plot_stack(frame, title='堆叠')
        cols = [t.get_color() for t in ax.texts[:4]]
        self.assertEqual(cols[0], '#ffffff')
        self.assertEqual(cols[2], '#1a1a1a')
        self.assertNotEqual(cols[0], cols[2])

    def test_sankey_long_labels_stay_inside_axes(self):
        flows = [('非常长的来源名称一', '非常长的去向名称甲', 3.0),
                 ('b', 'y', 2.0), ('c', '非常长的去向名称乙', 1.0)]
        fig, ax = geo.plot_sankey(flows, title='产业流向', dpi=100)
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        ab = ax.get_window_extent(r)
        for t in ax.texts:
            b = t.get_window_extent(r)
            self.assertGreaterEqual(b.x0, ab.x0 - 1.0)
            self.assertLessEqual(b.x1, ab.x1 + 1.0)

    def test_series_many_names_use_bottom_legend_inside_canvas(self):
        data = dict(('行业类别名称%d' % i, [i + 1, i + 2, i + 3])
                    for i in range(10))
        fig, ax = geo.plot_series(data, title='多序列趋势', dpi=100)
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        legend = ax.get_legend()
        self.assertIsNotNone(legend)
        lb = legend.get_window_extent(r)
        self.assertGreaterEqual(lb.y0, 0.0)
        self.assertLessEqual(lb.x1, fig.get_figwidth() * 100.0 + 1.0)
        self.assertLessEqual(lb.y0, ax.get_window_extent(r).y0)


if __name__ == '__main__':
    unittest.main()
