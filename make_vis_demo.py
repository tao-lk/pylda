# -*- coding: utf-8 -*-
"""生成可视化示例页面，用于验收新版 viewer。

产出两个文件到 out_vis：
  主题气泡图_真实模型.html   模板项目的真实 LDA 模型，K=3
  主题气泡图_K20.html        合成分布，K=20、词表 20000，用来压测气泡数量

用法：
    set PYTHONPATH=F:\gensim-develop
    D:\Python38\python.exe make_vis_demo.py
"""
import time
from pathlib import Path

from bench_vis_prepare import real_inputs, synth_inputs

import pylda.vis

BASE = Path(__file__).resolve().parent
OUT = BASE / "out_vis"


def main():
    OUT.mkdir(exist_ok=True)

    cases = [
        ("主题气泡图_真实模型.html", real_inputs(),
         dict(title="文旅事件主题图谱", subtitle="语料 5942 篇，K=3，圆面积表示主题占比",
              caption="数据来源：LDA主题建模标准模板 output_pylda/lda_model，由 pylda.vis 生成")),
        ("主题气泡图_K20.html", synth_inputs(20, 20000, 3000),
         dict(title="K=20 压测", subtitle="合成分布，词表 20000，用于检验气泡数量与缩放性能",
              caption="合成数据，仅用于性能与交互验收")),
    ]

    for name, args, opts in cases:
        t0 = time.perf_counter()
        data = pylda.vis.prepare(*args, R=30, lambda_step=0.01)
        t1 = time.perf_counter()
        html = pylda.vis.prepared_data_to_html(data, lang="zh", **opts)
        path = OUT / name
        path.write_text(html, encoding="utf-8")
        print("%s  prepare %.2fs  出图 %.2fs  体积 %.0fKB"
              % (name, t1 - t0, time.perf_counter() - t1, len(html.encode("utf-8")) / 1024))


if __name__ == "__main__":
    main()
