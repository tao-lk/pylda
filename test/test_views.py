#!/usr/bin/env python
# -*- coding: utf-8 -*-
#
# Licensed under the GNU LGPL v2.1 - https://www.gnu.org/licenses/old-licenses/lgpl-2.1.en.html
# Modified by the pylda project, 2026-12: package renamed from gensim to pylda.

"""补充视图的 payload 与导出用的字段。

导出的七张表都在浏览器里生成，Python 这侧能验的是它们取数的那几份结构：
聚类合并表能否重建整棵树、抽样文档的主题矩阵形状对不对、一致性分数有没有写进去。
"""

import unittest

import numpy as np

from pylda.models import LdaModel, CoherenceModel
from pylda.test.utils import common_corpus, common_dictionary, common_texts
from pylda.vis import (prepare, prepare_views, topic_coherence_scores,
                       model_matrices, prepare_model, render_model)
from pylda.vis.gensim_models import _extract_data

try:
    import pylda.umap  # noqa: F401
    UMAP_OK = True
except Exception:
    UMAP_OK = False


class TestViewsPayload(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = LdaModel(common_corpus, num_topics=3, id2word=common_dictionary,
                             passes=2, random_state=42)
        cls.raw = _extract_data(cls.model, common_corpus, common_dictionary)

    def _views(self, **kwargs):
        raw = self.raw
        return prepare_views(raw['topic_term_dists'], raw['doc_topic_dists'],
                             raw['vocab'], raw['term_frequency'],
                             corpus=common_texts, **kwargs)

    def test_cluster_merges_rebuild_tree(self):
        """合并表要能自下而上还原全部叶子，且步数正好是主题数减一。"""
        k = self.model.num_topics
        views = self._views()
        merges = views['cluster']['merges']
        self.assertEqual(len(merges), k - 1)
        for step, item in enumerate(merges):
            self.assertEqual(item['step'], step)
            self.assertEqual(item['size'], len(item['members']))
            self.assertEqual(item['members'], sorted(item['members']))
        self.assertEqual(merges[-1]['members'], list(range(k)))
        # 左子右子沿用 scipy 编号，内部节点从主题数起编，最后一步必是两个内部或叶子簇
        for item in merges:
            self.assertGreaterEqual(item['left'], 0)
            self.assertLess(item['left'], k + len(merges))
            self.assertLess(item['right'], k + len(merges))
        # 原始距离单调不减是平均连接的一个特性，拿来交叉验证没被归一化顶掉
        dists = [item['distance'] for item in merges]
        self.assertEqual(dists, sorted(dists))

    def test_docmap_theta_shape(self):
        if not UMAP_OK:
            self.skipTest("numba 或 umap 不可用")
        views = self._views(max_docs=8)
        dm = views['docmap']
        self.assertTrue(dm['theta'])
        theta = np.asarray(dm['theta'], dtype='float64')
        self.assertEqual(theta.shape, (len(dm['index']), self.model.num_topics))
        # 每行是一个主题分布，和应落回 1
        np.testing.assert_allclose(theta.sum(axis=1), 1.0, atol=2e-3)

    def test_docmap_theta_can_be_dropped(self):
        views = self._views(max_docs=8, docmap_theta=False)
        self.assertNotIn('theta', views['docmap'])

    def test_docmap_keeps_every_document_by_default(self):
        """文档分布默认不抽样，图上点数就是语料篇数。

        旧版默认截到 4000 篇，少了的那部分只写进图注；读者看到的是抽样分布，
        却容易当成全量。要抽样必须显式给 max_docs，图注才写明抽了多少。
        """
        if not UMAP_OK:
            self.skipTest("numba 或 umap 不可用")
        dm = self._views()['docmap']
        self.assertEqual(dm['total'], len(common_corpus))
        self.assertEqual(len(dm['index']), len(common_corpus))
        self.assertEqual(len(dm['x']), len(common_corpus))

    def test_flow_is_off_by_default(self):
        """演变图默认不算：没给模式、分阶段模型或切片时，flow 是空骨架。

        语料没有时序信息时按等分切片画出来的河道读不出真实迁移，多一个空页签
        反而误导；要它就显式开口。骨架保留全部字段但列表为空，旧代码里
        views['flow']['slices'] 这类直接取下标的写法照样能跑。
        """
        views = self._views()
        fl = views['flow']
        self.assertEqual(fl['slices'], [])
        self.assertEqual(fl['nodes'], [])
        self.assertEqual(fl['links'], [])
        self.assertIsNone(fl['mode'])
        self.assertIsNone(views['meta']['flowMode'])
        self.assertFalse(views['meta']['flowAligned'])

    def test_flow_still_built_when_asked(self):
        """旧写法照旧生效：给 flow_mode、n_slices 或 with_flow=True 仍然算单模型演变。"""
        for kwargs in ({'flow_mode': 'single'}, {'n_slices': 3}, {'with_flow': True}):
            views = self._views(**kwargs)
            self.assertIn('flow', views)
            self.assertEqual(views['flow']['mode'], 'single')
            self.assertTrue(views['flow']['nodes'])
            self.assertEqual(views['meta']['flowMode'], 'single')

    def test_flow_derived_from_stage_models(self):
        """给分阶段模型就按对齐口径算，无需再写 flow_mode。"""
        views = self._views(stage_models=[self.model])
        self.assertEqual(views['flow']['mode'], 'aligned')
        self.assertTrue(views['meta']['flowAligned'])

    def test_flow_auto_slice_flag_marks_generated_labels(self):
        """自动生成的占位段名要打标记，前端才能按界面语言重写而不动用户标签。"""
        single = self._views(flow_mode='single', n_slices=3)['flow']
        self.assertTrue(single['autoSlices'])
        n = len(common_texts)
        explicit = self._views(flow_mode='single',
                               time_slices=['早'] * (n // 2) + ['晚'] * (n - n // 2))['flow']
        self.assertFalse(explicit['autoSlices'])
        self.assertEqual(explicit['slices'], ['早', '晚'])
        aligned = self._views(stage_models=[self.model])['flow']
        self.assertTrue(aligned['autoSlices'])
        named = self._views(stage_models=[self.model], stage_labels=['阶段甲'])['flow']
        self.assertFalse(named['autoSlices'])
        self.assertEqual(named['slices'], ['阶段甲'])

    def test_coherence_written_into_payload(self):
        scores = topic_coherence_scores(model=self.model, corpus=common_corpus,
                                        texts=common_texts,
                                        dictionary=common_dictionary,
                                        coherence='u_mass')
        self.assertEqual(len(scores['perTopic']), self.model.num_topics)
        views = self._views(coherence=scores)
        self.assertEqual(views['coherence']['measure'], 'u_mass')
        self.assertEqual(views['coherence']['perTopic'], scores['perTopic'])

    def test_global_terms_controls_network_size(self):
        """全局共现网节点数可由 global_terms 指定，旧参数 top_terms 仍兼容。"""
        v, k = 90, 3
        vocab = ['w%03d' % i for i in range(v)]
        tt = np.zeros((k, v), dtype='float64')
        for t in range(k):
            tt[t, t * 30:(t + 1) * 30] = 1.0 / 30.0
        corpus = [[vocab[(d % k) * 30 + j] for j in range(30)]
                  for d in range(30)]
        dt = np.zeros((30, k), dtype='float64')
        for d in range(30):
            dt[d, d % k] = 1.0
        tf = np.full(v, 10.0)
        small = prepare_views(tt, dt, vocab, tf, corpus=corpus,
                              topic_terms=5, global_terms=12)
        big = prepare_views(tt, dt, vocab, tf, corpus=corpus,
                            topic_terms=5, global_terms=30)
        legacy = prepare_views(tt, dt, vocab, tf, corpus=corpus,
                               topic_terms=5, top_terms=18)
        self.assertEqual(len(small['network']['global']['nodes']), 12)
        self.assertEqual(len(big['network']['global']['nodes']), 30)
        self.assertEqual(len(legacy['network']['global']['nodes']), 18)

    def test_c_w2v_is_gone(self):
        """c_w2v 依赖本包没有的 Word2Vec，入口处就该报不支持，而不是深层 import 崩。"""
        with self.assertRaises(ValueError):
            CoherenceModel(model=self.model, texts=common_texts, coherence='c_w2v')

    def test_topic_info_logprob_is_log_probability(self):
        """logprob 要存概率的对数，λ 加权才能与 loglift 同处对数空间。

        存成概率本身时 λ=1 的排序不变，但 λ=0.5 的加权会被量级更大的
        提升度项吞掉。这里用两条能区分两种存法的断言交叉验证。
        """
        raw = self.raw
        data = prepare(raw['topic_term_dists'], raw['doc_topic_dists'],
                       raw['doc_lengths'], raw['vocab'], raw['term_frequency'], R=10)
        st = data.sorted_terms(topic=1, _lambda=0.5)
        # 概率取对数后不会为正，存概率本身则会
        self.assertTrue((st['logprob'] <= 0).all())
        # relevance 就是两项按 λ 加权，实现改成别的量这里立刻对不上
        rel = 0.5 * st['logprob'] + 0.5 * st['loglift']
        np.testing.assert_allclose(st['relevance'].to_numpy(), rel.to_numpy(), atol=1e-9)
        top = data.sorted_terms(topic=1, _lambda=1.0)
        self.assertEqual(list(top['logprob']), sorted(top['logprob'], reverse=True))


    def test_similarity_lower_bound_at_ln2(self):
        """jensenshannon 返回的是距离，取补的下界由 ln2 决定。

        两个完全不重叠的分布距离是 sqrt(ln2)，平方后才是散度 ln2，
        所以相似度最低只到 1 减 ln2 约 0.307，图上不会出现 0。
        """
        from pylda.vis._views import _topic_distance
        P = np.array([[1.0, 0.0], [0.0, 1.0]])
        d = _topic_distance(P)
        self.assertAlmostEqual(float(d[0, 1]), float(np.sqrt(np.log(2))), places=8)
        self.assertAlmostEqual(float(d[1, 0]), float(np.sqrt(np.log(2))), places=8)
        sim = 1.0 - float(d[0, 1]) ** 2
        self.assertAlmostEqual(sim, 1.0 - float(np.log(2)), places=8)
        self.assertGreaterEqual(sim, 0.3069 - 1e-4)


class TestQuickInterface(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.model = LdaModel(common_corpus, num_topics=3,
                             id2word=common_dictionary, passes=2,
                             random_state=42)

    def test_model_matrices_shapes_and_rows(self):
        ttd, dtd, lengths, vocab, tf = model_matrices(self.model, common_corpus)
        self.assertEqual(ttd.shape, (3, len(common_dictionary)))
        self.assertEqual(dtd.shape, (len(common_corpus), 3))
        np.testing.assert_allclose(dtd.sum(axis=1), 1.0, atol=1e-8)
        self.assertEqual(len(vocab), len(common_dictionary))
        # 两处都只统计落在词表内的词，总量应一致
        self.assertAlmostEqual(float(lengths.sum()), float(tf.sum()))

    def test_prepare_model_matches_manual_matrices(self):
        ttd, dtd, lengths, vocab, tf = model_matrices(self.model, common_corpus)
        a = prepare_model(self.model, common_corpus, R=8)
        b = prepare(ttd, dtd, lengths, vocab, tf, R=8)
        # 主题表与主题序由输入矩阵决定，投影坐标依赖 MDS 初始化，不参与比较；
        # 文档主题来自两次独立推断，loglift 允许末位浮点差
        da, db = a.to_dict(), b.to_dict()
        self.assertEqual(da['tinfo']['Term'], db['tinfo']['Term'])
        self.assertEqual(da['tinfo']['Category'], db['tinfo']['Category'])
        np.testing.assert_allclose(np.asarray(da['tinfo']['loglift'], dtype=float),
                                   np.asarray(db['tinfo']['loglift'], dtype=float),
                                   rtol=1e-3)
        self.assertEqual(list(da['topic.order']), list(db['topic.order']))

    def test_render_model_returns_standalone_html(self):
        html = render_model(self.model, common_corpus, R=8, title='标题测试')
        self.assertIn('<!DOCTYPE html>', html)
        self.assertIn('<canvas', html)
        self.assertIn('标题测试', html)
        self.assertGreater(len(html), 20000)

    def test_export_canvas_is_fixed(self):
        """导出尺寸不能跟着浏览器容器走。

        屏幕画布按窗口伸缩，照抄容器尺寸时窄窗口会导出竖长条；词云在横画布里
        套正方形方格，左右各空四成。这两处尺寸是导出链路的对外承诺，
        改了必须同步改断言、README 与 skill。
        """
        import io
        import os
        js = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          '..', 'vis', 'js')
        with io.open(os.path.join(js, 'ldavis.plus.js'), encoding='utf-8') as f:
            plus = f.read()
        self.assertIn('EXPORT_MAP_W = 1200', plus)
        self.assertIn('EXPORT_MAP_H = 800', plus)
        # 导出结束必须按父容器还原，否则页面留着放大后的位图
        self.assertIn('this.resize();', plus)

        with io.open(os.path.join(js, 'ldavis.views.js'), encoding='utf-8') as f:
            views = f.read()
        self.assertIn('var W = 1000, H = 1000', views)
        self.assertNotIn('var W = 1400, H = 980', views)

    def test_view_rules_in_js(self):
        """两处画法约束写在视图脚本里，改口径必须同步这里。

        相似度矩阵的格值随格子边长自适应，不再以 46 像素为门限整块留白；
        演变图在线按导出图区的 3:2 出图，导出路径不再二次改尺寸；
        各补充视图的初始上边界贴近画布上沿，演变图的横轴刻度过导出沿用在线步长。
        """
        import io
        import os
        js = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          '..', 'vis', 'js')
        with io.open(os.path.join(js, 'ldavis.views.js'), encoding='utf-8') as f:
            views = f.read()
        self.assertNotIn('cw >= 46', views)
        self.assertIn("ctx.font = v.fntPx('500', fsV);", views)
        self.assertIn('var FLOW_ASPECT = 1.5;', views)
        # 卡片矮到装不下段名与图例时退回整张画布，不再硬套 3:2
        self.assertIn('var FLOW_CARD_MIN_H = 340;', views)
        self.assertIn('var VIEW_TOP = 16;', views)
        self.assertIn('var FLOW_CARD_TOP = 10;', views)
        # 导出沿用在线算出的横轴标签步长，避免按更宽的导出图区退回成全部刻度
        self.assertIn('v.flowTickStep = every;', views)
        self.assertIn('if (v.flowTickStep) { every = v.flowTickStep; }', views)
        # 页签按数据出，没算演变就不出演变页签
        self.assertIn('V.pickKinds = function (views) {', views)
        with io.open(os.path.join(js, 'ldavis.plus.js'), encoding='utf-8') as f:
            plus = f.read()
        self.assertIn('V.pickKinds(this.views)', plus)
        # 导出已是 3:2，卡片只在线生效
        self.assertIn('if (v.exportMode) { return null; }', views)
        self.assertIn('V.flowInner = function (v) {', views)
        # 补充视图的悬停与选中：命中表由视图脚本登记，主查看器只做坐标反变换与状态切换
        self.assertIn('V.hitAt = function (v, x, y) {', views)
        self.assertIn('v.simHit = null; v.clHit = null; v.dmHit = null; v.fsHit = null;', views)
        # 图例统一按实际字宽居中排布，各图复用同一块底板与文字绘制
        self.assertIn('function legendBand(v, items, x0, x1, opts) {', views)
        self.assertIn('function drawLegendPanel(v, band, x, y, w, h) {', views)
        self.assertIn('function drawLegendBand(v, band, yTop, opts) {', views)
        # 共现主题子网的悬停按当前选中主题写，词的最强主题只在不同时另列一行
        self.assertIn('globalView: sel === \'g\', topic: tint', views)
        self.assertIn("L(v, '当前主题', 'Current topic ')", views)
        self.assertIn("L(v, '全模型最强主题', 'Strongest topic overall ')", views)
        self.assertIn('viewHitAt = function (sx, sy) {', plus)
        self.assertIn("self.cv.style.cursor = self.boxMode ? 'crosshair' : (vh ? 'pointer' : 'move');", plus)
        # 中英切换覆盖到页面上容易漏掉的动态文案与工具属性
        self.assertIn("L(v, cnt + ' 篇', cnt + ' docs')", views)
        self.assertIn("L(v, '第 ' + (i + 1) + ' 段', 'Stage ' + (i + 1))", views)
        self.assertIn('fontBtn.title = t.font;', plus)
        self.assertIn('Viewer.prototype.flowSliceLabel = function (fl, t) {', plus)


if __name__ == '__main__':
    unittest.main()
