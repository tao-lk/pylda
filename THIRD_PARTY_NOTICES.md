# 第三方组件与许可声明

pylda 不是从零实现的库，主体代码来自下列开源项目，按各自许可证再分发。本文件汇总来源、许可证与改动范围，各源文件头部保留原始版权声明，两者合起来构成本包的许可信息。

## gensim

- 版本：4.4.0
- 来源：https://github.com/piskvorky/gensim
- 许可证：GNU Lesser General Public License v2.1 only，全文见 `COPYING`
- 版权：Copyright (C) 2009-now Radim Rehurek
- 范围：`pylda/` 下除 `vis/`、`umap/` 之外的全部模块，含 `models`、`corpora`、`topic_coherence`、`matutils`、`utils`、`interfaces`、`test`，以及两个 Cython 扩展 `_matutils.pyx`、`corpora/_mmreader.pyx`
- 改动：
  - 包名由 `gensim` 改为 `pylda`，全部导入路径与分布式对象前缀随之调整
  - `topic_coherence/text_analysis.py`：`Word2Vec` 由模块顶层导入改为累加器内的延迟导入
  - `topic_coherence/probability_estimation.py`：新增按语料规模下调进程数的内部函数
  - `models/ldamulticore.py`：worker 进程池跨模型复用，新增模块级开关 `_MSTEP_CHUNKS`、`_MSTEP_SYNC`
  - `utils.py`：版本别名 `gensim_version` 保留原名，取值改为本包版本

按 LGPL-2.1 第 5 条，上述被修改的文件头部均带有修改声明与改动摘要。

## pyLDAvis

- 版本：3.4.1
- 来源：https://github.com/bmabey/pyLDAvis
- 许可证：BSD 3-Clause
- 版权：Copyright (c) 2014, Ben Mabey
- 范围：`pylda/vis/` 下的 `_prepare.py`、`_display.py`、`_server.py`、`utils.py`、`urls.py`、`gensim_models.py`、`lda_model.py`、`graphlab.py`，以及 `pylda/vis/js/` 中除自写查看器以外的前端文件
- 改动：
  - 导入由绝对路径改为相对导入，去掉对 pyLDAvis 顶层包的依赖
  - `_prepare.py` 的候选词筛选改为纯 numpy 实现，去掉 joblib 进程池
  - 新增不依赖 d3 的 canvas 查看器 `ldavis.plus.js` 与六张补充视图的绘制代码

`_display.py` 与 `_server.py` 的部分实现源自 mpld3：

- 来源：https://github.com/mpld3/mpld3
- 许可证：BSD 3-Clause
- 版权：Copyright (c) 2013, Jake Vanderplas

## umap-learn

- 版本：0.5.7
- 来源：https://github.com/lmcinnes/umap
- 许可证：BSD 3-Clause
- 版权：Copyright (c) 2017, Leland McInnes
- 范围：`pylda/umap/`，为服务文档分布图的精简移植
- 改动：相对导入改写，`_compat.py` 增加 scikit-learn 参数名适配，删去与本包无关的模块

## d3

- 版本：5.16.0
- 来源：https://d3js.org
- 许可证：BSD 3-Clause
- 版权：Copyright 2020 Mike Bostock
- 范围：`pylda/vis/js/d3.v5.min.js`，仅在 `viewer="classic"` 时引用

## LDAvis 前端

`pylda/vis/js/` 下的 `ldavis.js`、`ldavis.v1.0.0.js`、`ldavis.v3.0.0.js`、`ldavis.css`、`ldavis.v1.0.0.css` 随 pyLDAvis 分发，原始版权与许可证声明保留在文件内。`ldavis.plus.js`、`ldavis.views.js`、`ldavis.styles.js`、`ldavis.plus.css` 为本包自写，版权归本包贡献者，随本包以 LGPL-2.1-only 发布。

## 许可证兼容性说明

BSD 3-Clause 允许被并入采用其他许可证的作品，条件是保留版权声明、许可条款与免责声明，且不得用原作者名义为本包背书。这三项在 `COPYING`、本文件与各文件头中均已满足。

本包整体以 LGPL-2.1-only 分发。使用者若修改并再分发本包，需按 LGPL-2.1 第 5 条在修改过的文件中标注改动，并保证接收方能够获得对应源码；以动态链接方式使用本包的程序不受此约束。
