# 方法依据文献

这一目录放 `assess`、`construct`、`qca`、`geo`、`pmc` 五个包的公式出处，供审稿与复核时逐条对照。文献不参与运行，也不随 wheel 分发，`MANIFEST.in` 未收录本目录。`PCM` 子目录另收 PMC 指数模型的七篇应用文献，见文末分节。

全部题录在 2026-12-13 经 Crossref、Unpaywall、OpenAlex、Semantic Scholar 四源逐条核验。核验中发现三处旧记录有误，已在下方更正，旧编号不再使用。PCM 七篇在 2026-12-14 按各篇首页版权页重新核验，核验结果与 `PCM/00_文献说明与变量体系.md` 的开放获取表述有出入，以文末分表为准。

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

## PCM 指数模型

`PCM` 目录收七篇，2026-12-14 按各篇首页版权页逐条核验。核验结果分三类：五篇为 CC BY 4.0，可入库；两篇不得再分发，已在 `.gitignore` 排除；另有一篇待补。

### 可入库

| 文件 | 文献 | 拟对应代码 | 许可 |
|---|---|---|---|
| `PCM/02_Qu_Zhao_2026_PLOSOne_AI数字文化产业.pdf` | Qu C, Zhao X. Policy Modeling Consistency index-based study on policy synergy for sustainable artificial intelligence in China's digital cultural industries. PLOS One, 2026, 21(3): e0345004. DOI 10.1371/journal.pone.0345004 | `pmc/_schema.py` 的十维重设与分级改写先例 | CC BY 4.0 |
| `PCM/03_Energies_2025_智慧能源政策.pdf` | Cai R, Zhang T, Wang X, Zhao S, Yang H, Geng Q. China's Smart Energy Policy Evaluation Based on Policy Modelling Consistency Index. Energies, 2025, 18(20): 5339. DOI 10.3390/en18205339 | `pmc/_lexicon.py` 的词表与主题聚类结合 | CC BY 4.0 |
| `PCM/04_Education_2024_澳门教育政策.pdf` | Cai R, Wang X, Zhang T. Quantitative Evaluation of Macao's Education Policy: A PMC Index Modeling Approach Incorporating Text Mining. Education Sciences, 2024, 14(12): 1306. DOI 10.3390/educsci14121306 | `pmc/_lexicon.py` 的文本挖掘前置 | CC BY 4.0 |
| `PCM/05_IJERPH_2022_碳达峰碳中和政策.pdf` | Lu C, Wang B, Chen T, Yang J. A Document Analysis of Peak Carbon Emissions and Carbon Neutrality Policies Based on a PMC Index Model in China. IJERPH, 2022, 19(15): 9312. DOI 10.3390/ijerph19159312 | `pmc/_schema.py` 的中文政策维度重建 | CC BY 4.0 |
| `PCM/06_IJERPH_2022_生态保护补偿政策_10维44二级.pdf` | Dai S, Zhang W, Lan L. Quantitative Evaluation of China's Ecological Protection Compensation Policy Based on PMC Index Model. IJERPH, 2022, 19(16): 10227. DOI 10.3390/ijerph191610227 | `pmc/_index.py` 的十维44二级、`pmc/_surface.py` 的凹度指数 | CC BY 4.0 |

五篇合计约 13.6 MB。仓库体积吃紧时至少保留 02 与 06：前者给出十维重设与分级改写的直接依据，后者给出十维44二级的颗粒度与凹度指数。

### 本地保留，不入库

| 文件 | 文献 | 限制来源 |
|---|---|---|
| `PCM/01_Estrada_2011_原模型_Policy_Modeling_JPM.pdf` | Ruiz Estrada M A. Policy modeling: Definition, classification and evaluation. Journal of Policy Modeling, 2011, 33(4): 523-536. DOI 10.1016/j.jpolmod.2011.02.003 | Elsevier，首页页脚为 All rights reserved，只允许个人研读 |
| `PCM/07_BMC_2025_人口健康政策.pdf` | Cai 等. BMC Public Health, 2025, 25: 4302. DOI 10.1186/s12889-025-25566-z | CC BY-NC-ND 4.0，允许非商业原样分享，禁止改编，与公开仓库的再利用场景不兼容 |

`PCM/00_文献说明与变量体系.md` 称七篇全部开放获取，与 01 的版权页不符。01 的框架部分仍可引用，但 PDF 不能入库；引用时按 DOI 指向出版社版本，不附本地副本。

### 待补

Krippendorff K. Computing Krippendorff's Alpha-Reliability. Departmental Papers (ASC) 43, University of Pennsylvania, 2011 在作者主页开放，是 `pmc/_reliability.py` 的 α 公式出处。当前未入库，建议下载后以 `PCM/08_Krippendorff_2011_Alpha.pdf` 补入。

LLM 编码不是公式，不占公式表。方法依据两条外部文献，供审稿回应「为什么允许机器编码」与「为什么必须人工抽检」：Gilardi F, Alizadeh M, Kubli M. ChatGPT outperforms crowd workers for text-annotation tasks. PNAS, 2023, 120(30): e2305016120；反证见 Kristensen-McLachlan R D, Canavan M, Kardos M, Jacobsen M, Aarøe L. Are chatbots reliable text annotators? Sometimes. PNAS Nexus, 2025, 4(4): pgaf069。两条都不入库。

### 三法分工

| 方法 | 知识来源 | 能测的口径 | 主要误差 | 流程位置 |
|---|---|---|---|---|
| 词典法 | codebook 的典型表述固化成词表 | 字面提及 | 同义与隐含漏检，否定、引用、背景段误命中 | 全量初筛、覆盖率扫描、词表迭代 |
| 人工编码 | 编码者对 codebook 的理解与领域知识 | 语义提及与立场 | 注意力衰减、口径漂移、不可逐位复现 | gold set、分歧仲裁、最终签字 |
| LLM 编码 | 预训练分布知识加 prompt 内的 codebook | 语义提及较稳，立场较弱 | 提示敏感、过度推断、版本漂移、证据编造 | 语义预编码、第二意见、抽样校准 |

互补发生在操作层，不在构念层。三条要点：

- 三者共用一份 codebook，一致率高只说明 codebook 可操作化，不说明十个维度选对。构念层效度靠样本覆盖率、专家评审与外部指标，加编码者解决不了。
- 误差方向决定用途。跨政策比较总分要跨文档一致的召回率，词表固定的词典法更稳；单篇诊断与曲面看短板，最怕漏检，人工与证据校验后的 LLM 更合适。两种方法各跑一遍，差异当敏感性分析。
- 人工预算按单元格分配，不按文档分配。词典与 LLM 不一致、LLM 多次采样不一致、LLM 证据句回原文找不到，这三类单元格才需要人读原文，其余由机器定案并留痕。

信度与效度必须分开报。人工对人工用 Krippendorff α，名义尺度，0.8以上可用，0.667至0.8只作探索。机器对人工用逐变量精确率、召回率、F1 与 κ，同报正类基率，避免基率极低时「准确率很高、召回为零」。α 不作跨方法效度证据：它把系统性偏差折成一个标量，而「词典法系统性漏掉隐含表述」正是要报告的结构；机器与人工共用 codebook，也不满足独立编码者假设。

一致不等于正确。三者同时出错的区域只剩共同偏差：codebook 含糊、文本抽取缺段、变量定义重叠。这部分只能靠手册修订与专家评审，不能靠增加编码者。

## 口径对应

`assess` 的 R 指标是本库组合出来的，不是量表。它的依据是负面偏差与服务失败研究，属于理论主张，不是公认标准。`weight_perturb` 只检验排序对权重的敏感性，不构成指标效度证据。

`construct` 的映射是内容效度的操作化。PERVAL 提供的是构念清单，不是映射算法。任何映射结果都需要人工判读，`mapping_quality` 的输出应随论文附录一起提交。

`qca` 的公式与 R 包 QCA 3.26 逐项对齐。中间解在 `directional` 缺省时不报错，输出内容等同复杂解，这与 R 包一致，本实现额外给出 `RuntimeWarning` 与 `diagnostics.note`，避免静默误用。

`pmc` 的可引用部分只有框架层，见 01 第 4.1 节：K 个一级变量、二级变量取 0 或 1、一级得分为二级变量算术平均、PMC 指数为一级得分之和、九个一级变量按列填入 3×3 方阵。维度层按 02 与 06 重建，不得表述为沿用原模型变量。分级阈值有两版：01 为 10至9完美、8.99至7良好、6.99至5可接受、4.99至0低度；国内通行的 8、6、4 为放宽后的改写。标准分等于指数除以 K 再乘 10，属国内通行改造，01 未给出。01 的 X10 没有二级变量，得分退化为二值，属特例；每维不少于 3个二级变量的规则只针对重建后的维度。零方差维度剔除后 K 变小，阈值、曲面槽位与分母必须同步调整，02 有先例。06 的凹度指数可量化曲面凹陷，`pmc.concavity` 按八邻域均值减中心实现，正为塌陷、负为凸起，采用时须同时引其算法。

`pmc` 的三张表是二值编码的生产工具，不是效度证明。词典法、人工编码与 LLM 编码共用同一份 codebook，三者一致只说明手册可操作化，不说明维度选对。α 只用于人工内部，机器与人工之间用逐变量精确率、召回率与 F1，理由与阈值见上文三法分工一节。
