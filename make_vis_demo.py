# -*- coding: utf-8 -*-
"""生成可视化示例页面，用于验收新版 viewer。

产出两个文件到 out_vis：
  主题气泡图_真实模型.html   模板项目的真实 LDA 模型，K=3
  主题气泡图_K20.html        合成分布，K=20、词表 20000，用来压测气泡数量

两个页面都带补充视图页签：相似度、聚类、文档分布、演变、共现。
真实模型那一份接入了分词语料，所以共现网络有数据；合成数据没有语料，只出前四个页签。

用法：
    set PYTHONPATH=F:\gensim-develop
    D:\Python38\python.exe make_vis_demo.py
"""
import json
import time
from pathlib import Path

from bench_vis_prepare import real_inputs, synth_inputs

import pylda.vis

BASE = Path(__file__).resolve().parent
OUT = BASE / "out_vis"
CORPUS = BASE / "LDA主题建模标准模板" / "output_pylda" / "corpus_tokens.json"


def real_corpus():
    """模板项目的分词结果，按文档顺序的列表，用于共现统计。"""
    path = CORPUS
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        return [raw[k] for k in sorted(raw, key=lambda x: int(x))]
    return raw


def main():
    OUT.mkdir(exist_ok=True)

    real_args = real_inputs()
    cases = [
        ("主题气泡图_真实模型.html", real_args, dict(time_slices=None),
         dict(title="文旅事件主题图谱", subtitle="语料 5942 篇，K=3，圆面积表示主题占比",
              caption="数据来源：LDA主题建模标准模板 output_pylda/lda_model，由 pylda.vis 生成")),
        ("主题气泡图_K20.html", synth_inputs(20, 20000, 3000), dict(corpus=None),
         dict(title="K=20 压测", subtitle="合成分布，词表 20000，用于检验气泡数量与缩放性能",
              caption="合成数据，仅用于性能与交互验收")),
    ]

    for name, args, vkw, opts in cases:
        t0 = time.perf_counter()
        data = pylda.vis.prepare(*args, R=30, lambda_step=0.01)
        t1 = time.perf_counter()
        if name.startswith("主题气泡图_真实模型"):
            corpus = real_corpus()
            views = pylda.vis.prepare_views(args[0], args[1], args[3], args[4],
                                            corpus=corpus, **(vkw or {}))
        else:
            views = pylda.vis.prepare_views(args[0], args[1], args[3], args[4], corpus=None)
        t2 = time.perf_counter()
        html = pylda.vis.prepared_data_to_html(data, lang="zh", views=views, **opts)
        path = OUT / name
        path.write_text(html, encoding="utf-8")
        print("%s  prepare %.2fs  视图 %.2fs  出图 %.2fs  体积 %.0fKB"
              % (name, t1 - t0, t2 - t1, time.perf_counter() - t2,
                 len(html.encode("utf-8")) / 1024))


if __name__ == "__main__":
    main()
