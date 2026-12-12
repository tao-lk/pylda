# 方法依据文献

这一目录放 `assess`、`construct`、`qca` 三个包的公式出处，供审稿与复核时逐条对照。文献不参与运行，也不随 wheel 分发，`MANIFEST.in` 未收录本目录。

## 已收录

| 文件 | 文献 | 对应代码 | 许可状态 | 入库 |
|---|---|---|---|---|
| `pdf/Blei2003_LDA.pdf` | Blei D M, Ng A Y, Jordan M I. Latent Dirichlet Allocation. Journal of Machine Learning Research, 2003, 3: 993-1022 | `models/ldamodel.py`、`assess/_kscan.py` | JMLR 开放获取，版权归作者 | 是 |
| `pdf/Roder2015_TopicCoherence.pdf` | Röder M, Both A, Hinneburg A. Exploring the Space of Topic Coherence Measures. WSDM 2015: 399-408. DOI 10.1145/2684822.2685324 | `assess/_kscan.py` 的 c_v、c_uci、c_npmi、u_mass | ACM 版权，页面声明允许个人与课堂复制，不得再分发 | 否，本地保留 |
| `pdf/Baumeister2001_NegativityBias.pdf` | Baumeister R F, Bratslavsky E, Finkenauer C, Vohs K D. Bad Is Stronger Than Good. Review of General Psychology, 2001, 5(4): 323-370. DOI 10.1037/1089-2680.5.4.323 | `assess/_priority.py` 中 R 指标的理论依据 | VU 机构库，允许下载一份用于私人学习与研究，不得再分发 | 否，本地保留 |
| `pdf/R_QCA_package_manual.pdf` | Dusa A. Package QCA, Version 3.26. CRAN, 2026 | `qca/_minimize.py` 的三种解与缺省行为 | GPL 3 及以上 | 是 |

两份标为不入库的文献已在 `.gitignore` 中排除，本地副本只用于对照。公开仓库的读者按 DOI 自行获取。若仓库转为私有且仅内部使用，可以把这两行从 `.gitignore` 删除后入库。

## 未收录

以下文献是公式与口径的直接来源，但出版社版本需要订阅，未随仓库分发，按 DOI 或书名获取。

| 文献 | 用于 |
|---|---|
| Martilla J A, James J C. Importance-Performance Analysis. Journal of Marketing, 1977, 41(1): 77-79. DOI 10.1177/002224297704100112 | `assess/_grid.py` 的四象限分割与象限语义 |
| Sweeney J C, Soutar G N. Consumer Perceived Value: The Development of a Multiple Item Scale. Journal of Retailing, 2001, 77(2): 203-220. DOI 10.1016/S0022-4359(01)00042-9 | `construct/_mapping.py` 的 PERVAL 六维构念来源 |
| Ragin C C. Set Relations in Social Research: Evaluating Their Consistency and Coverage. Political Analysis, 2006, 14(3): 291-310. DOI 10.1093/pan/mpj019 | `qca/_necessity.py` 与 `qca/_minimize.py` 的一致性、覆盖度公式 |
| Ragin C C. Redesigning Social Inquiry: Fuzzy Sets and Beyond. University of Chicago Press, 2008 | `qca/_calibrate.py` 的三锚点直接校准 |
| Schneider C Q, Wagemann C. Set-Theoretic Methods for the Social Sciences: A Guide to Qualitative Comparative Analysis. Cambridge University Press, 2012 | `qca/_necessity.py` 的 RoN，`qca/_minimize.py` 的解类型划分 |
| Quine W V. The Problem of Simplifying Truth Functions. American Mathematical Monthly, 1952, 59(8): 521-531. DOI 10.2307/2308219 | `qca/_minimize.py` 的素蕴含项枚举 |
| McCluskey E J. Minimization of Boolean Functions. Bell System Technical Journal, 1956, 35(6): 1417-1444. DOI 10.1002/j.1538-7305.1956.tb03835.x | `qca/_minimize.py` 的最小覆盖 |
| Dusa A. QCA with R: A Comprehensive Resource. Springer, 2019. DOI 10.1007/978-3-319-75668-4 | `qca/_minimize.py` 与 R 包行为对齐的参考实现 |
| Berger C, Blauth R, Boger D, et al. Kano's Methods for Understanding Customer-defined Quality. Center for Quality Management Journal, 1993, 2(4): 3-36 | 仅用于说明为何不实现 KANO，见 `assess` 包文档 |

## 口径对应

`assess` 的 R 指标是本库组合出来的，不是量表。它的依据是负面偏差与服务失败研究，属于理论主张，不是公认标准。`weight_perturb` 只检验排序对权重的敏感性，不构成指标效度证据。

`construct` 的映射是内容效度的操作化。PERVAL 提供的是构念清单，不是映射算法。任何映射结果都需要人工判读，`mapping_quality` 的输出应随论文附录一起提交。

`qca` 的公式与 R 包 QCA 3.26 逐项对齐。中间解在 `directional` 缺省时不报错，输出内容等同复杂解，这与 R 包一致，本实现额外给出 `RuntimeWarning` 与 `diagnostics.note`，避免静默误用。

## 再分发提醒

`Roder2015_TopicCoherence.pdf` 与 `Baumeister2001_NegativityBias.pdf` 的页面声明都限制再分发。若本仓库转为公开，建议把这两份从版本控制中移除，只保留上表的引用信息与 DOI。`Blei2003_LDA.pdf` 与 `R_QCA_package_manual.pdf` 的许可允许随仓库分发。
