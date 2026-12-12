# 方法依据文献

这一目录放 `assess`、`construct`、`qca` 三个包的公式出处，供审稿与复核时逐条对照。文献不参与运行，也不随 wheel 分发，`MANIFEST.in` 未收录本目录。

全部题录在 2026-12-13 经 Crossref、Unpaywall、OpenAlex、Semantic Scholar 四源逐条核验。核验中发现三处旧记录有误，已在下方更正，旧编号不再使用。

## 已入库

| 文件 | 文献 | 对应代码 | 许可 |
|---|---|---|---|
| `pdf/Blei2003_LDA.pdf` | Blei D M, Ng A Y, Jordan M I. Latent Dirichlet Allocation. Journal of Machine Learning Research, 2003, 3: 993-1022 | `models/ldamodel.py`、`assess/_kscan.py` | JMLR 开放获取，版权归作者 |
| `pdf/R_QCA_package_manual.pdf` | Dusa A. Package QCA, Version 3.26. CRAN, 2026 | `qca/_minimize.py` 的三种解与缺省行为 | GPL 3 及以上 |

## 本地保留，不入库

三份的页面或机构库条款都允许个人研读，限制再分发，已在 `.gitignore` 中排除。公开仓库的读者按 DOI 自行获取。仓库若转为私有且仅内部使用，可把这三行从 `.gitignore` 删除后入库。

| 文件 | 文献 | 限制来源 |
|---|---|---|
| `pdf/Roder2015_TopicCoherence.pdf` | Röder M, Both A, Hinneburg A. Exploring the Space of Topic Coherence Measures. WSDM 2015: 399-408. DOI 10.1145/2684822.2685324 | ACM 版权，页面声明允许个人与课堂复制，不得再分发 |
| `pdf/Baumeister2001_NegativityBias.pdf` | Baumeister R F, Bratslavsky E, Finkenauer C, Vohs K D. Bad Is Stronger Than Good. Review of General Psychology, 2001, 5(4): 323-370. DOI 10.1037/1089-2680.5.4.323 | VU 机构库，允许下载一份用于私人学习与研究，不得再分发 |
| `pdf/Ragin2006_SetRelations.pdf` | Ragin C C. Set Relations in Social Research: Evaluating Their Consistency and Coverage. Political Analysis, 2006, 14(3): 291-310. DOI 10.1093/pan/mpj019 | 作者自存版，页脚版权归 Oxford University Press，保留全部权利 |

Ragin 2006 的原作者主页链接已失效，2026-12-13 取 Internet Archive 2020-08-13 的快照，逐页核对标题、作者、DOI 与正文，确认是同一篇文章的录用稿。

## 未获取

以下七篇在四个来源里都没有合法开放版本，Unpaywall 与 OpenAlex 均返回 `closed`，出版社版本需要订阅。表中列出开放状态与获取途径，按 DOI 或书名自行取得。

| 文献 | 开放状态 | 获取途径 | 用于 |
|---|---|---|---|
| Martilla J A, James J C. Importance-Performance Analysis. Journal of Marketing, 1977, 41(1): 77-79. DOI 10.1177/002224297704100112 | closed | SAGE 订阅，或图书馆文献传递 | `assess/_grid.py` 的四象限分割与象限语义 |
| Sweeney J C, Soutar G N. Consumer Perceived Value: The Development of a Multiple Item Scale. Journal of Retailing, 2001, 77(2): 203-220. DOI 10.1016/S0022-4359(01)00041-0 | closed | Elsevier 订阅 | `construct/_mapping.py` 的 PERVAL 六维构念来源 |
| Ragin C C. Redesigning Social Inquiry: Fuzzy Sets and Beyond. University of Chicago Press, 2008. DOI 10.7208/chicago/9780226702797.001.0001 | closed | 出版社电子书，或图书馆 | `qca/_calibrate.py` 的三锚点直接校准 |
| Schneider C Q, Wagemann C. Set-Theoretic Methods for the Social Sciences: A Guide to Qualitative Comparative Analysis. Cambridge University Press, 2012. DOI 10.1017/CBO9781139004244 | closed | Cambridge Core 电子书 | `qca/_necessity.py` 的 RoN，`qca/_minimize.py` 的解类型划分 |
| Quine W V. The Problem of Simplifying Truth Functions. American Mathematical Monthly, 1952, 59(8): 521-531. DOI 10.2307/2308219 | closed | Taylor & Francis 订阅，JSTOR | `qca/_minimize.py` 的素蕴含项枚举 |
| McCluskey E J. Minimization of Boolean Functions. Bell System Technical Journal, 1956, 35(6): 1417-1444. DOI 10.1002/j.1538-7305.1956.tb03835.x | closed | Wiley 订阅 | `qca/_minimize.py` 的最小覆盖 |
| Dusa A. QCA with R: A Comprehensive Resource. Springer, 2019. DOI 10.1007/978-3-319-75668-4 | closed | SpringerLink 电子书 | `qca/_minimize.py` 与 R 包行为对齐的参考实现 |

另有一份内部报告不进入 DOI 体系，未做开放状态核验，仅用于说明为何不实现 KANO：Berger C, Blauth R, Boger D, et al. Kano's Methods for Understanding Customer-defined Quality. Center for Quality Management Journal, 1993, 2(4): 3-36。

## 核验记录

三处更正：

- Sweeney 与 Soutar 2001 的原编号 `10.1016/S0022-4359(01)00042-9` 在 Crossref 与 doi.org 都返回 404。按题名检索定位到同卷同页的 `10.1016/S0022-4359(01)00041-0`，题名、作者、卷期、页码完全一致。
- Schneider 与 Wagemann 2012 的原编号 `10.1017/CBO9780511781244` 返回 404。检索定位到 `10.1017/CBO9781139004244`，类型为 monograph，含各章独立 DOI。
- Ragin 2008 原记录写「无 DOI」。实际有专著 DOI `10.7208/chicago/9780226702797.001.0001`，由芝加哥大学出版社平台注册。

其余五条 DOI 首次核验即通过，题名、作者、刊名、卷期、页码与 Crossref 记录逐项一致。

## 口径对应

`assess` 的 R 指标是本库组合出来的，不是量表。它的依据是负面偏差与服务失败研究，属于理论主张，不是公认标准。`weight_perturb` 只检验排序对权重的敏感性，不构成指标效度证据。

`construct` 的映射是内容效度的操作化。PERVAL 提供的是构念清单，不是映射算法。任何映射结果都需要人工判读，`mapping_quality` 的输出应随论文附录一起提交。

`qca` 的公式与 R 包 QCA 3.26 逐项对齐。中间解在 `directional` 缺省时不报错，输出内容等同复杂解，这与 R 包一致，本实现额外给出 `RuntimeWarning` 与 `diagnostics.note`，避免静默误用。

## 再分发提醒

Röder 2015、Baumeister 2001、Ragin 2006 三份的页面条款都限制再分发。若本仓库转为公开，建议把这三份从版本控制中移除，只保留上表的引用信息与 DOI。Blei 2003 与 R 包手册的许可允许随仓库分发。
