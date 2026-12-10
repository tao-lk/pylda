#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""从gensim源码重新生成pylda包。

只做一件事：把文件里的gensim标识符替换成pylda。替换按词边界进行，
因此generate_gensim_representation这类名字里含gensim的标识符不会被改动。
上游仓库链接与text_analysis的延迟导入是两处例外，单独处理。

用法::

    python extract_pylda.py

需要和gensim源码在同一目录下运行，默认读取./gensim，写入./pylda。
"""

import os
import re
import shutil

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "gensim")
DST = os.path.join(ROOT, "pylda")

# 只在gensim是独立标识符时替换，前后不能紧邻字母数字下划线
PATTERN = re.compile(rb'(?<![A-Za-z0-9_])gensim(?![A-Za-z0-9_])')

# 上游仓库链接保持原样，替换后会变成不存在的地址
PROTECT = [
    b"https://github.com/RaRe-Technologies/gensim",
    b"https://radimrehurek.com/gensim",
]

MODULES = [
    "interfaces.py",
    "matutils.py",
    "utils.py",
    "_matutils.pyx",
    "corpora/indexedcorpus.py",
    "corpora/dictionary.py",
    "corpora/mmcorpus.py",
    "corpora/_mmreader.pyx",
    "models/basemodel.py",
    "models/callbacks.py",
    "models/coherencemodel.py",
    "models/ldamodel.py",
    "models/ldamulticore.py",
    "models/ldaseqmodel.py",
    "models/ensemblelda.py",
    "models/lda_worker.py",
    "models/lda_dispatcher.py",
    "topic_coherence/__init__.py",
    "topic_coherence/aggregation.py",
    "topic_coherence/direct_confirmation_measure.py",
    "topic_coherence/indirect_confirmation_measure.py",
    "topic_coherence/probability_estimation.py",
    "topic_coherence/segmentation.py",
    "topic_coherence/text_analysis.py",
]

TESTS = [
    "test/__init__.py",
    "test/utils.py",
    "test/basetmtests.py",
    "test/test_ldamodel.py",
    "test/test_lda_callback.py",
    "test/test_ldaseqmodel.py",
    "test/test_ensemblelda.py",
]

DATA = [
    "lee_background.cor",
    "testcorpus.mm",
    "testcorpus.mm.index",
    "lda_3_0_1_model",
    "lda_3_0_1_model.expElogbeta.npy",
    "lda_3_0_1_model.id2word",
    "lda_3_0_1_model.state",
    "ldamodel_python_2_7",
    "ldamodel_python_2_7.expElogbeta.npy",
    "ldamodel_python_2_7.id2word",
    "ldamodel_python_2_7.state",
    "ldamodel_python_3_5",
    "ldamodel_python_3_5.expElogbeta.npy",
    "ldamodel_python_3_5.id2word",
    "ldamodel_python_3_5.state",
    "pre_0_13_2_model",
    "pre_0_13_2_model.state",
    "DTM/ldaseq_3_0_1_model",
    "DTM/sstats_test.txt",
    "ensemblelda",
]

# text_analysis把Word2Vec挪进accumulate，这样pylda不必携带word2vec
TEXT_ANALYSIS_OLD = b"""from pylda import utils
from pylda.models.word2vec import Word2Vec
"""
TEXT_ANALYSIS_NEW = b"""from pylda import utils
"""

ACCUMULATE_OLD = b"""    def accumulate(self, texts, window_size):
        if self.model is not None:
"""
ACCUMULATE_NEW = b"""    def accumulate(self, texts, window_size):
        # pylda carries no Word2Vec, so the import stays here and only fires for this accumulator
        from pylda.models.word2vec import Word2Vec

        if self.model is not None:
"""


def rewrite(data):
    placeholders = []
    for i, token in enumerate(PROTECT):
        marker = ("\x00URL%d\x00" % i).encode()
        data = data.replace(token, marker)
        placeholders.append((marker, token))
    data = PATTERN.sub(b"pylda", data)
    for marker, token in placeholders:
        data = data.replace(marker, token)
    return data


def patch_text_analysis(data):
    if TEXT_ANALYSIS_OLD not in data:
        raise RuntimeError("text_analysis顶部导入与预期不符，上游可能改过这个文件")
    data = data.replace(TEXT_ANALYSIS_OLD, TEXT_ANALYSIS_NEW)
    if ACCUMULATE_OLD not in data:
        raise RuntimeError("accumulate定义与预期不符，上游可能改过这个文件")
    return data.replace(ACCUMULATE_OLD, ACCUMULATE_NEW)


def extract(rel_src, rel_dst, patch=None):
    with open(os.path.join(SRC, rel_src), "rb") as f:
        data = rewrite(f.read())
    if patch is not None:
        data = patch(data)
    out = os.path.join(DST, rel_dst)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "wb") as f:
        f.write(data)


def main():
    for rel in MODULES:
        patch = patch_text_analysis if rel.endswith("text_analysis.py") else None
        extract(rel, rel, patch)
    for rel in TESTS:
        extract(rel, rel)

    # 测试数据缺失时才复制，避免覆盖本地改动
    data_dir = os.path.join(DST, "test", "test_data")
    os.makedirs(data_dir, exist_ok=True)
    for name in DATA:
        src = os.path.join(SRC, "test", "test_data", name)
        dst = os.path.join(data_dir, name)
        if os.path.exists(dst):
            continue
        if os.path.isdir(src):
            shutil.copytree(src, dst)
        else:
            shutil.copyfile(src, dst)

    # 接口比对测试是pylda独有的，不在生成范围内
    print("已生成 %d 个模块与 %d 个测试文件" % (len(MODULES), len(TESTS)))


if __name__ == "__main__":
    main()
