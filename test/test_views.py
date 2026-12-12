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
from pylda.vis import prepare, prepare_views, topic_coherence_scores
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

    def test_coherence_written_into_payload(self):
        scores = topic_coherence_scores(model=self.model, corpus=common_corpus,
                                        texts=common_texts,
                                        dictionary=common_dictionary,
                                        coherence='u_mass')
        self.assertEqual(len(scores['perTopic']), self.model.num_topics)
        views = self._views(coherence=scores)
        self.assertEqual(views['coherence']['measure'], 'u_mass')
        self.assertEqual(views['coherence']['perTopic'], scores['perTopic'])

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


if __name__ == '__main__':
    unittest.main()
