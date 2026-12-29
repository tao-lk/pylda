<h1 align="center">pylda</h1>

<p align="center">自gensim 4.4.0原样提取的隐含狄利克雷分配实现，附一套不依赖pyLDAvis与d3的主题可视化组件。</p>

<p align="center">
  <a href="https://github.com/tao-lk/pylda"><img src="https://img.shields.io/badge/python-3.8%20%7C%203.9%20%7C%203.10%20%7C%203.11%20%7C%203.12-3776ab" alt="Python"></a>
  <a href="https://github.com/tao-lk/pylda/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-LGPL--2.1--only-4c1" alt="License"></a>
  <a href="https://pypi.org/project/pylda-topic/"><img src="https://img.shields.io/pypi/v/pylda-topic?label=pypi&amp;color=0073b7&amp;cacheSeconds=600" alt="PyPI"></a>
</p>

除包名外，模块路径、类名、方法签名、参数默认值、属性与数值行为均与gensim一致，既有代码仅需将`gensim`替换为`pylda`，其余部分无需改动。可视化独立为`pylda.vis`，`import pylda.vis`不再加载pyLDAvis。

包版本由`pylda.__version__`给出，与上游4.4.0解耦，按本包节奏递增，当前为0.2.40。`utils.gensim_version`为同值别名，名称沿用上游，不作改动。

![主题气泡图](https://raw.githubusercontent.com/tao-lk/pylda/main/images/bubble.png)

图1　5942篇文旅语料训练所得K=20主题气泡图。圆面积编码主题占比，右侧按词频排列全部主题的高频词，底部图例给出主题号与占比，λ滑杆控制词的两端偏好。

## 目录

- [功能范围](#功能范围)
- [包结构](#包结构)
- [安装](#安装)
- [快速开始](#快速开始)
- [端到端示例](#端到端示例)
- [可视化](#可视化)
- [静态图主题层](#静态图主题层)
- [地理分析](#地理分析)
- [评价与排序](#评价与排序)
- [构念映射](#构念映射)
- [模糊集比较](#模糊集比较)
- [政策文本指数](#政策文本指数)
- [绘图通用约定](#绘图通用约定)
- [模块覆盖范围](#模块覆盖范围)
- [与上游实现的差异](#与上游实现的差异)
- [性能优化与实测](#性能优化与实测)
- [测试与实验验证](#测试与实验验证)
- [版本兼容性](#版本兼容性)
- [典型失效模式](#典型失效模式)
- [已知限制](#已知限制)
- [许可](#许可)

## 功能范围

**建模**

- 训练、推断、增量更新与多进程训练，接口与gensim一致；`LdaModel`、`LdaMulticore`、`LdaSeqModel`、`EnsembleLda`、`CoherenceModel`齐全
- 提供c_v、u_mass、c_uci、c_npmi四项一致性指标，小语料不再承担并行启动开销
- 连续扫描K值时worker进程池跨模型复用，19个模型的合计耗时由133秒降至27.8秒

**可视化**

- 一份语料出六张图：气泡图、主题相似度、层次聚类、文档分布、关键词共现、主题词云；有分片或分阶段模型时再加主题演变
- 图与页签都按数据出：没算演变就没有演变页签，没给语料就不出共现网络
- 单文件HTML，脚本与样式全部内联，离线可开，不依赖npm与网络
- 2倍像素PNG导出、按主题批量导出词云、七张图各自导出数据CSV
- 四套视觉风格、五套配色、中英双语、三档字号
- 中文建模配英文界面、英文建模配中文界面均可，建模语言与界面语言互不约束
- 静态图共用一层主题设置：四套配色方案、中英双语、字号整体缩放、网格与底色开关、画布尺寸与分辨率，可全局设定也可逐图覆盖

**分析**

- `geo`把文档级主题分布落到空间单元，做Moran、Gi\*、核密度、时空聚类与静态、交互、三维三类出图
- `assess`把主题分布与情感标签交叉成R、P、F三项指标，做加权排序、权重扰动、融合前提诊断、重要性绩效象限与K值扫描；情感层另有主题构成、卡方差异、极化度、时间演化与六张配套图，连续情感分的区间统一与分布拟合也在这里
- `construct`用种子词典把主题映射到理论构念，输出文档级与案例级得分、覆盖率与映射质量诊断
- `qca`提供fsQCA内容分析编码层与模糊集组态分析：变量体系校验、词典法、人工编码、大模型编码三法同表，证据回原文校验、多轮稳定率、人工信度与机器对照复核队列，再进入三锚点校准、必要性检验、真值表与复杂解、中间解、简约解三种布尔最小化，行为与R语言QCA包对齐
- `pmc`做政策文本的PMC指数模型：变量表校验、词典法、人工表、LLM编码三法同表，一级得分、指数、分级、3×3方阵与曲面、信度与复核队列；三种编码法可单用也可合并，出图七张

## 包结构

仓库根目录即包目录，`package_dir`将`pylda`映射至根，安装后`import pylda`命中的是根下的`__init__.py`。

```text
├── __init__.py              包入口，__version__，主题层四个函数转出
├── models/                  LdaModel、LdaMulticore、LdaSeqModel、EnsembleLda、CoherenceModel
├── corpora/                 Dictionary、MmCorpus、IndexedCorpus，及_mmreader扩展源码
├── topic_coherence/         c_v、u_mass、c_uci、c_npmi的管道
├── matutils.py / utils.py / interfaces.py   稀疏矩阵、语料判定、转换基类
├── _matutils.pyx + _matutils_np1.c          扩展源码与numpy 1.x的预生成C
├── _style.py                静态图主题层：配色方案、中英文案表、字号、分辨率
├── vis/                     七页签查看器，前端源码在vis/js
├── geo/ assess/ construct/ qca/ pmc/        五个分析包，全部延迟导入
├── _draw.py                 共用绘图工具，按底色取墨色、逐格标数
├── umap/                    精简移植的umap-learn
├── skills/pylda/            随包分发的agent skill，references/下四份细则
├── test/                    移植自gensim的测试与本包新增测试
├── examples/                十八份notebook与配图
├── images/ paper/           README效果图与方法依据文献
└── setup.py / pyproject.toml     构建与pytest配置
```

## 安装

支持Python3.8至3.12，`python_requires`声明为`>=3.8`，classifiers按小版本逐个标注。装完可用`python -c "import pylda; print(pylda.__version__)"`确认版本。

PyPI上的项目名为`pylda-topic`，导入名仍为`pylda`。`pylda`一名在PyPI被判与已有项目过于相似而无法注册，包内代码与`import`语句不受影响。

### 按档安装

裸装只含LDA本体与两个Cython扩展，五个分析包按需加载重依赖，缺包时在调用处给出带extras名的提示。

```bash
pip install pylda-topic
pip install "pylda-topic[vis]"        # 可视化补充视图，加pandas、scikit-learn、jinja2、numba等
pip install "pylda-topic[geo]"        # 地理静态图，加pandas、scikit-learn、shapely、matplotlib
pip install "pylda-topic[geo3d]"      # 只补plotly，三维立方体用，须与geo同装
pip install "pylda-topic[geoall]"     # geo与geo3d合并，一次装全
pip install "pylda-topic[analysis]"   # 评价、构念映射与模糊集，加pandas、matplotlib
pip install "pylda-topic[sentiment]"  # 情感词云，analysis再加wordcloud
pip install "pylda-topic[distributed]" # Pyro4，分布式训练用
```

| 档 | 装入内容 | 覆盖的模块 |
| --- | --- | --- |
| `vis` | pandas、scikit-learn、jinja2、numba、pynndescent、funcy、tqdm、threadpoolctl | `vis`补充视图与UMAP布局 |
| `geo` | pandas、scikit-learn、shapely、matplotlib | `geo`全部静态图与空间统计 |
| `geo3d` | plotly | 只补`plot_cube`与交互填色 |
| `geoall` | `geo`加`geo3d` | 地理分析全量 |
| `analysis` | pandas、scipy、matplotlib | `assess`、`construct`、`qca`、`pmc`的值计算与静态图 |
| `sentiment` | `analysis`加wordcloud | 情感词云一张图 |
| `distributed` | Pyro4 | `LdaWorker`与`Dispatcher` |

几点口径：

- `geo3d`只补plotly，单独安装不含geo那四项，要三维立方体请装`geoall`，或写`"pylda-topic[geo,geo3d]"`
- scipy在`install_requires`里，不属于任何extras。`assess`的秩相关检验、情感卡方与分布拟合，`geo`的Moran与Mann-Kendall都依赖它
- `analysis`四个包顶层只依赖pandas，matplotlib仅在出图时导入
- 国内网络可换索引，腾讯云实测最快，阿里云备用：

```bash
pip install "pylda-topic[vis]" -i https://mirrors.cloud.tencent.com/pypi/simple
pip install "pylda-topic[vis]" -i https://mirrors.aliyun.com/pypi/simple
pip config set global.index-url https://mirrors.cloud.tencent.com/pypi/simple
```

### 源码安装

两个Cython扩展须先编译，否则`matutils`在导入阶段按上游逻辑抛出`NO_CYTHON`。

```bash
pip install --no-build-isolation .
```

Windows上需MSVC Build Tools，并先将`cl.exe`所在环境注入当前进程：调用`vcvarsall.bat x64`，把`set`的输出逐行写回环境变量，再把`VCToolsInstallDir\bin\Hostx64\x64`置于PATH最前，并设置`DISTUTILS_USE_SDK=1`与`MSSdk=1`。

### 两代numpy的wheel分工

扩展与numpy的ABI为单向硬绑定：numpy 1.x编译的扩展在numpy 2.x下导入即报`numpy.core.multiarray failed to import`，反向亦然。单个wheel只能服务一代numpy，因此按解释器分派：

| Python | 预编译wheel使用 | 运行期要求 | 依据 |
| --- | --- | --- | --- |
| 3.8 | numpy 1.24 | numpy 1.x | numpy 2不支持3.8，实际只有1.x可用 |
| 3.9至3.12 | numpy 2.x | numpy 2.x | numpy 2编译的扩展仅能在2.x上运行 |

`install_requires`按解释器写环境标记，3.8为`numpy>=1.18.5,<2`，3.9以上为`numpy>=2.0`。须保留numpy 1.x的环境应绕开依赖解析，由源码直接编译：

```bash
pip install pylda-topic --no-deps --no-build-isolation
```

`--no-deps`会连同scipy与smart_open的检查一并跳过，装前自行确认这两项已就位。源码树本身兼容两代：

| 本机numpy | 编译源 | 是否需要Cython |
| --- | --- | --- |
| 2.x | `_matutils.pyx`、`corpora/_mmreader.pyx` | 需要，构建时现场生成C |
| 1.x | `_matutils_np1.c`、`corpora/_mmreader_np1.c` | 不需要，随包分支直接编译 |

原因是Cython在numpy 2下生成的C会调用`PyDataType_ELSIZE`等仅numpy 2提供的接口，numpy 1.x头文件里没有。包内另备一份按1.x生成的C，该分支不需要Cython，文件头限定`Python 3.8+`。

核心依赖为`numpy`、`scipy>=1.7.0`、`smart_open>=1.8.1`，分布式另需`Pyro4`。`smart_open`是硬依赖，`pylda/utils.py`在模块顶层执行`from smart_open import open`，缺失时`import pylda`即失败。

### 自带的agent skill

`skills/pylda/SKILL.md`随wheel分发，`references/`下四份细则一并打入：`pmc.md`、`plots.md`、`errors.md`、`pitfalls.md`。`import pylda`时按`__version__`同步到`~/.agents/skills/pylda`，已存在同版本时不覆盖。改了skill未升版本，需手动`pylda._skill_install.install(pylda.__version__, force=True)`重写。

## 快速开始

训练与一致性计算，写法与gensim一致：

```python
from pylda.corpora import Dictionary
from pylda.models import LdaModel, CoherenceModel

texts = [['human', 'interface', 'computer'], ['survey', 'user', 'computer', 'system']]
dictionary = Dictionary(texts)
corpus = [dictionary.doc2bow(text) for text in texts]

model = LdaModel(corpus, num_topics=2, id2word=dictionary, passes=10, random_state=42)
print(model.print_topics(num_topics=2, num_words=5))
print(model[corpus[0]])
print(CoherenceModel(model=model, texts=texts, dictionary=dictionary,
                     coherence='c_v').get_coherence())
```

### 一行出图

`render_model`从模型与语料直接抽样、算矩阵、出单文件页面，不必自己拼五份分布：

```python
import pylda

html = pylda.vis.render_model(model, corpus, R=30, lang="zh",
                              title="文旅事件主题图谱",
                              subtitle="语料 5942 篇，K=3")
open("主题气泡图.html", "w", encoding="utf-8").write(html)
```

| 函数 | 返回 | 用途 |
| --- | --- | --- |
| `model_matrices(model, corpus, id2word=None)` | `(ttd, dtd, lengths, vocab, tf)` | 只要数据，后续自己交给`prepare`或`prepare_views` |
| `prepare_model(model, corpus, id2word=None, R=30)` | `PreparedData` | 一步到`prepare`，其余参数透传 |
| `render_model(model, corpus, id2word=None, R=30, viewer="plus", lang="zh", title=None, subtitle=None)` | HTML字符串 | 一步出页面，其余参数透传给`prepared_data_to_html` |
| `save_html(data, fileobj, **kwargs)` | 路径或文件对象 | 把`PreparedData`写成自包含页面，其余参数透传 |
| `save_json(data, fileobj)` | 路径或文件对象 | 落一份可复用的中间产物 |

`corpus`接受词袋列表或稀疏矩阵行，`id2word`缺省取`model.id2word`。手工拼矩阵时最容易错的是文档主题分布：`get_document_topics`在截断小概率时返回项不满主题数，按顺序取概率会把列错位；上面三个函数按主题编号回填，缺项补零，空文档整行零，不会因除零产生NaN。

### 手工入口

`prepare`与pyLDAvis同名同义，接收五份分布，签名未改。已有矩阵就直接传，手头只有模型时用`model_matrices`取：

```python
ttd, dtd, lengths, vocab, tf = pylda.vis.model_matrices(model, corpus)
data = pylda.vis.prepare(ttd, dtd, lengths, vocab, tf, R=30)

views = pylda.vis.prepare_views(ttd, dtd, vocab, tf, corpus=texts)
html = pylda.vis.prepared_data_to_html(data, lang="zh", views=views,
                                       title="文旅事件主题图谱", caption="语料与模型口径写在页脚")
```

`pylda.vis.gensim_models.prepare(model, corpus, dictionary)`为等价的薄封装，语料转CSC由包内`pylda.matutils`完成。`corpus`可以是分词词列表或BoW，后者须同时给`id2word`；不传`views`时页面不出现页签栏。

## 端到端示例

`examples/`下十八份notebook各自自带合成语料，按顺序执行即可复现全部结论与配图，图写在`examples/figs/`。

| 主题 | 文件 | 用到的模块 |
|---|---|---|
| 从切词到主题图谱 | `quickstart.ipynb` | `corpora`、`models`、`vis` |
| 城市功能区识别 | `01_城市功能区识别.ipynb` | `geo`聚类与格网填色 |
| 公众议题地域差异 | `02_公众议题地域差异.ipynb` | `geo`区县聚合与层次聚类 |
| 公众议题时空演化 | `03_公众议题时空演化.ipynb` | 分片重训、`geo`堆叠带与趋势检验 |
| 学术主题空间分布 | `04_学术主题空间分布.ipynb` | 分区建模、主题对齐、矩阵与气泡图 |
| 游客感知意象 | `05_游客感知意象.ipynb` | `geo`缓冲区、核密度与情感聚合 |
| 政策文本地理响应 | `06_政策文本地理响应.ipynb` | `geo`Moran与Gi\*、多期面板 |
| 主题评价与改进优先级 | `07_主题评价与优先级.ipynb` | `assess`K扫描、R/P/F排序、象限 |
| 评论构念映射与案例画像 | `08_构念映射与案例画像.ipynb` | `construct`种子映射、案例聚合、雷达图 |
| 景区高绩效的组态路径 | `09_模糊集组态分析.ipynb` | `qca`校准、必要性、三种解 |
| 情感结构与主题演化 | `10_情感结构与演化.ipynb` | `assess`情感结构、卡方、演化与六图 |
| 指标融合稳健性 | `11_指标融合稳健性.ipynb` | `assess`归一化敏感性、融合基线、权重扰动、分布自动拟合 |
| BERTopic结果接入 | `12_BERTopic结果接入.ipynb` | BERTopic产物接`assess`、`qca`、`geo`四条链路 |
| 政策文本指数 | `13_政策文本指数.ipynb` | `pmc`变量表、词典法、指数、分级、二维曲面 |
| 重要性表现分析 | `14_重要性表现分析.ipynb` | `assess`重要性绩效、象限、优先级 |
| PMC人工编码 | `15_PMC人工编码.ipynb` | `pmc`编码表、双人信度、三法合并 |
| PMC大模型编码 | `16_PMC大模型编码.ipynb` | `pmc`LLM编码、证据回原文校验、多轮稳定性 |
| 主题模型接PMC | `17_主题模型接PMC.ipynb` | 主题分布接`pmc`，二维曲面、三维曲面与雷达 |

## 可视化

### 入口函数

`prepare`的参数：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `topic_term_dists` | 必填 | 主题 × 词的概率矩阵，取自`model.get_topics()` |
| `doc_topic_dists` | 必填 | 文档 × 主题的概率矩阵 |
| `doc_lengths` | 必填 | 每篇文档的词数 |
| `vocab` | 必填 | 词表，顺序与矩阵列对齐 |
| `term_frequency` | 必填 | 每个词在语料中的总频次 |
| `R` | 30 | 每个主题保留的候选词数 |
| `lambda_step` | 0.01 | λ的离散步长，决定预计算的分片数 |
| `mds` | `js_PCoA` | 降维函数，可替换为任意接收距离矩阵的函数 |
| `sort_topics` | True | 按主题占比重排，主题号自`start_index`起 |
| `n_jobs` | 1 | 保留，不再生效 |

`prepare_views`接收同一批分布，语料仅用于共现网络：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `topic_term_dists`、`doc_topic_dists` | 必填 | 与`prepare`同一份 |
| `vocab`、`term_frequency` | 必填、None | 词表与词频，词频缺省时不画共现网络 |
| `corpus`、`id2word` | None | 分词词列表或BoW，后者必须给`id2word` |
| `flow_mode` | None | 不给时自动判：有`stage_models`走`aligned`，否则`single`；但需先开口，见下一行 |
| `with_flow` | None | 演变图默认不算，给`flow_mode`、`stage_models`、`time_slices`或`n_slices`任一项即开口，也可直接`with_flow=True` |
| `stage_models`、`stage_corpora`、`stage_shares` | None | 分段模型、对应语料、或直接给占比 |
| `stage_labels` | None | 各段名称，默认`第 1 段` |
| `match_threshold` | 0.30 | 余弦低于此值不连边，记为消亡或新生；同时要求不低于两侧最佳匹配的三成 |
| `time_slices`、`n_slices` | None、None | `single`模式的分段依据：逐篇标签长度须等于文档数，段序按标签首次出现；不给标签时按`n_slices`切等篇数的块，开演变时缺省4段 |
| `max_docs` | None | 文档分布绘制的篇数上限，缺省不设限，语料有几千篇时图上的点数就是全量；显式给数才按种子抽样 |
| `top_terms`、`global_terms` | 40、None | 全局共现网节点上限；新代码用`global_terms`，旧参数`top_terms`继续接受并在`global_terms`缺省时生效，默认仍是40 |
| `min_cooccur` | 6 | 边的最小文档共现次数 |
| `cloud_terms` | 60 | 每个主题的词云候选词数 |
| `docmap_theta` | True | 是否把文档主题矩阵写进页面，导出「文档×主题」表要用 |
| `coherence` | None | 接`topic_coherence_scores`的返回值，气泡图CSV多一列 |
| `random_state` | 42 | 抽样与布局种子 |

`prepared_data_to_html`的参数：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `viewer` | `"plus"` | `plus`自包含单文件；`classic`沿用原d3页面 |
| `title`、`subtitle`、`caption` | None | `title`只作浏览器标签标题；`subtitle`与`caption`是图上副标题与页脚图注，页面上仍可改 |
| `lang` | `"zh"` | 初始语言，`zh`或`en` |
| `style` | None | `bubble`、`report`、`academic`、`dark` |
| `theme` | None | `vivid`、`muted`、`okabe`、`cool`、`warm` |
| `views` | None | `prepare_views`的产物，提供后才出现页签 |
| `template_type` | `"general"` | 仅在`viewer="classic"`时生效 |
| `visid` | 随机 | 容器id，不可含空格 |

### 建模语言与界面语言

两者互不约束，`lang`只决定页面固定文案、页签名与图例文字。

| 组合 | 结果 |
| --- | --- |
| 中文建模，中文界面 | 默认 |
| 中文建模，英文界面 | `lang="en"`，词和主题名保持原样，界面文案译成英文 |
| 英文建模，中文界面 | `lang="zh"`，同理 |
| 英文建模，英文界面 | `lang="en"` |

分词、停用词与词形归并全部由调用方完成，本包不做语言检测，也不内置中文词典。改过标题、副标题或页脚后再切语言，用户输入不被覆盖。静态图的中文由主题层逐文本挂字体，见[静态图主题层](#静态图主题层)。

### 页面结构

页面自上而下为标题区、工具栏、页签栏、主区与页脚。标题、副标题、页脚三处设置`contenteditable`。主区左侧为画布，右侧为词表；选中主题时词表切换为该主题高频词，未选中时为跨主题的λ相关度排序。词云页签额外显示形状下拉框，其余页签隐藏该控件。

页面为单文件，`<style>`与`<script>`全部内联，`d3.v5.min.js`仅在`viewer="classic"`时引用。20个主题首帧约130毫秒。

### 工具栏与快捷键

| 控件 | 作用 |
| --- | --- |
| ＋ / － | 以画布中心缩放，补充视图同样适用 |
| 复位 | 气泡页签回到适配视图并清除拖动偏移，补充视图只清当前页签 |
| 框选 | 进入框选模式，拖出矩形后放大，操作一次即退出 |
| 导出PNG | 导出当前页签，词云页签按主题批量导出 |
| 导出CSV | 导出当前这张图自己的数据 |
| A+ | 字号在标准1、放大1.28、紧凑0.8之间循环，默认1.45 |
| 风格 / 配色 | 即时切换，不改数据，不触发重排 |
| 搜索词 | 过滤右栏词条，选中主题时只在该主题内过滤 |
| 语言按钮 | 中英切换，页签内固定文案统一经同一处判定 |

鼠标操作：滚轮缩放，拖拽空白处平移，拖拽单个气泡移动点位，悬停显示占比与前五词，单击选中，双击聚焦，Esc取消选中并退出框选，按住Shift拖拽直接拉框。点击底部图例亦可切换主题。

### λ口径

λ只改变排序，不改变气泡位置与面积。`logprob`存`ln φ`，`loglift`存`ln(φ/p(w))`。选中主题时按`λ*logprob + (1-λ)*loglift`打分：λ=1取主题内概率最高的一批词，λ=0取独特性最高的一批词。未选主题时每个词取偏离最大的主题，按`λ*ln(语料频次) + (1-λ)*loglift`打分。右栏标题在「全部主题的词」与「主题 N 的词」之间切换。

条形长度按relevance归一，与排序同源，不会出现上位短条压住下位长条；右侧数字另表该词在本主题内的概率，λ<1时数字小而条长正常，表示该词主题内占比不高但相对独特。全局视图给语料频次，取整显示，悬停可看两位小数，跨主题去重后可能不足R。

### 框选与缩放

框选目标是用户拖出的矩形。矩形宽高比与画布不一致时，先在较短一轴向两侧补齐至画布宽高比，补齐后两方向倍数相同，画布填满，选区不被裁切，圆不被拉成椭圆。圆心落在框内的气泡连同半径一并计入目标，框内无气泡时按矩形内容放大。放大后自动退出框选。

滚轮探索时气泡半径按`view.k`开方增长，密集时可分开观察。半径基准在`fitView`中存为`rBase`，窗口变宽时半径与坐标同倍变化。补充视图沿用同一补齐口径，不涉及气泡半径。

### 视觉风格与配色

风格与配色抽离至`js/ldavis.styles.js`，注册于`window.LDV_STYLE_PLUGINS`，绘制逻辑只读该表。

- 风格：`bubble`渐变气泡、`report`扁平色块加标签底色、`academic`空心圈加衬线字、`dark`深底亮球
- 配色：`vivid`鲜明、`muted`柔和、`okabe`色弱友好、`cool`冷色、`warm`暖色

更换风格不影响配色，更换配色不影响版式，导出PNG随当前风格。新增风格只需在表中追加一条。预置写法为`prepared_data_to_html(data, style="academic", theme="okabe")`，生成后仍可切换。

### 导出

PNG按2倍像素合成，只保留标题、副标题与图形本身，图注与数据来源不进入导出图，画布底部留白由96像素收缩至26像素。

- 气泡页签为左右双栏，右栏宽度按导出字号放大至520像素；其余页签只导出画布
- 文件名取页面上当前这张图的标题，七张图不再同名，非法字符替换为下划线
- 导出字号在屏幕档位基础上再放大1.5倍，标题区高度按实际字号计算
- 图例的色点半径、文字起点、块宽与行距共用一个缩放因子`Math.min(fontScale, 1.6)`，屏幕最多四行，导出最多五行
- 图区固定为1200×800，不跟随浏览器窗口：屏幕上画布按容器伸缩，窗口一竖或侧栏一占，照抄尺寸导出的图就是竖长条。导出时临时把画布按固定尺寸重建、统一按适配视图重绘，导完再按父容器还原，页面不停在导出状态
- 单栏页签导出为2512×1902，气泡页签含右栏为3600×1902，同为2倍像素
- 词云按主题各导一张，命名`topic_<N>_wordcloud.png`，画布1000×1000、2倍像素，正文方格848见方，四周留白约76像素
- 导出是静态图，共现网与文档分布没有滚轮可拉近：共现网按节点包围盒适配，两维同一缩放系数；文档分布同理，坐标宽高比与画布不同时只在一维留白，不拉伸变形

### 共现网布局口径

坐标不是原生的Fruchterman-Reingold，而是分组布局，分四步。

1. 组内成团：组内按边权跑力导向，并加一层向心重力，稠密子图不会被斥力撑成空心圆环
2. 组间打包：各组缩成圆盘，按由大到小贴着已放好的圆盘摆，小簇不会飞到画布四角
3. 相切消解：按像素半径把过近的节点推开，推到两圆相切即止，最近距离等于预留边距`PAD_PX`
4. 铺满画布：两维同一系数放大到前端的适配上限，比例不变

分组依据分两档：全局网按词的最强主题分组，同一主题的词落在同一块地里；主题子网按连通分量分组，互不相连的小簇并排摆开。只有跨组边、没有组内边的词，会挪到本组朝向跨组邻居的那一侧，桥接关系才读得出来。

吸力、斥力与打包都不取随机数，同一输入的坐标完全一致；节点半径与前端同一口径，为`5`加`16`乘以频次占比的平方根。

### 导出CSV

每个页签都可用，导的是当前这张图自己的数据。文件名取图标题加视图名，表头英文，值按RFC4180转义。

每张表在数据行之后空一行，附当前界面语言的字段说明区，首列为字段名，次列为含义，语言切换后重新导出即跟着变。数据区仍从首行表头开始，旧读法不受影响，需要跳过尾注时读到第一个空行为止。

| 页签 | 后缀 | 列 | 口径 |
| --- | --- | --- | --- |
| 气泡图 | `topic_terms` | term, category, freq, total, prob, logprob, loglift | 只导各主题词表，不含全局占位行；给了`coherence`时多一列`coherence_<度量>` |
| 主题相似度 | `topic_similarity` | 首列主题号，其余K列主题号 | K行K列，格值是1减JS散度，对角线恒为1，可由`sqrt(1-sim)`还原距离 |
| 层次聚类 | `topic_cluster` | step, left, right, distance, size, members | 一步一行，`distance`是原始平均连接距离，叶子记`T<主题号>`，内部节点记`C<步数>` |
| 文档分布 | `doc_topic` | doc_index, 各主题概率, dom_topic, confidence, x, y | 行数与图上点数一致，缺省全量，显式给`max_docs`才抽样 |
| 主题演变 | `topic_flow` | slice_index, slice, topic_id, chain, share, top_terms | 长表，透视即成主题乘时间段；主题号跨段不通用，认链看`chain` |
| 关键词共现 | `topic_cooccurrence` | subnet, source, target, npmi, cooccur, mix, cosine, cross_topic, source_freq, target_freq | 导当前下拉档，主题子网记`T<主题号>`，全局网记`global` |
| 主题词云 | `topic_words` | topic_id, rank, term, weight | 一行一个词，`weight`是主题内概率，`rank`从1起 |

气泡图那列一致性分数要在生成页面时算好，页面本身不跑Python：

```python
from pylda.vis import prepare_views, topic_coherence_scores

scores = topic_coherence_scores(model=lda, corpus=corpus, texts=texts,
                                dictionary=dictionary, coherence="c_v")
views = prepare_views(ttd, dtd, vocab, tf, corpus=texts, coherence=scores)
html = prepared_data_to_html(data, views=views)
```

分数只对同一语料、同一词典、同一`topn`可比。`u_mass`最快但只吃corpus，`c_v`最常用但要分词文本。

### 图注与版式

图注先测量后绘制：`capLines`按画布宽度折行，`capBox`给出整块高度，各视图把它计入底部留白后再定绘图区，`drawCap`自给定y值向下逐行绘制。图例同理，先排布全部色块、测量行数，再倒推绘图区高度。

气泡图短标签以与气泡、与已放置标签的碰撞为约束做四向避让，依次试下、上、右、左，四向皆不可行则跳过，宁可少标也不重叠。主题距离过近、PCoA把坐标压到同一点时，按占比均分至一个小圆并在`__ldv.degenerate`标记。

### 补充视图

页签栏仅在`prepare_views`提供数据时出现。七张图共用一块canvas，右栏切换为该图的读法说明，λ滑杆与词表在该页签下收起。

| 页签 | 数据 | 画法 |
| --- | --- | --- |
| 气泡图 | `prepare`原有产物 | 主视图，交互不变 |
| 主题相似度 | 主题词分布的JS散度 | 方阵热力图，格内标`1`减散度，字号按格子边长自适应，装不下才退到一位小数或省略 |
| 层次聚类 | 同上的距离矩阵 | 平均连接，叶子为主题号 |
| 文档分布 | 文档主题向量 | `pylda.umap`降至二维散点，颜色编码主题，透明度编码置信度，默认不抽样 |
| 主题演变 | 单模型分片或各段独立训练 | `single`画连续色带河流，`aligned`画桑基；在线按导出图区的3:2出图 |
| 关键词共现 | 共现计数与PPMI词向量 | 全局档按频次与排他度混合选40词，边权融合NPMI与余弦，分组力导向布局 |
| 主题词云 | 每主题至多60候选词 | 一主题一格，字号按概率非线性映射，形状可下拉切换 |

全局共现网选词只依据语料内部频次与主题区分度，不含外部标准词表或领域权威性评价，只能称为高频词或主题区分度加权词，不宜直接称为标准关键性指标。

除气泡图与词云图外，补充视图都带悬停交互：相似度格子、聚类叶与枝、文档点、演变色带与桑基节点连线在悬停时显示具体数值并高亮，点击可固定选中；共现网点击节点后该节点与其邻居保持原色，其余节点和边变灰。全局共现网底部附主题颜色图例，只列图中实际出现的主题。

![层次聚类图](https://raw.githubusercontent.com/tao-lk/pylda/main/images/cluster.png)

图2　层次聚类图页。每个主题一行，标签为主题号加前两词；横轴为归一化合并高度，越靠右并合越晚。

演变图存在两套口径，回答的问题不同，均予保留。它默认不算：没给`flow_mode`、分阶段模型、`time_slices`或`n_slices`时，`flow`是一份字段齐全的空骨架，列表为空、`mode`为`None`，页面也不出演变页签，因为把没有时序信息的语料均分成几段画出来的河道读不出真实迁移。骨架而不是`None`，旧代码里`views['flow']['slices']`这类直接取下标的写法照样能跑，拿到空列表。显式开口后`flow_mode`缺省时自动判定，显式指定`aligned`而未给分段模型时抛`ValueError`。

![主题演变](https://raw.githubusercontent.com/tao-lk/pylda/main/images/flow.png)

图3　单模型口径的色带河流。一个模型在全语料上训练，再按顺序或时间标签切片。色带宽度是该主题在该段的平均占比，各段之和恒为1。边界用单调三次插值平滑，累计边界单调不减，插值后不会交叉。主题身份固定，只有强弱迁移，不产生消亡与新生。

![分阶段对齐](https://raw.githubusercontent.com/tao-lk/pylda/main/images/flow_aligned.png)

图4　分阶段对齐的桑基图。每段各训一个模型，主题号跨段无对应关系，按高频词余弦重新配对。节点是阶段与主题的组合，柱内标占比；边是匹配关系，带宽按源节点归一。无入边为新生，无出边为消亡，虚线框标出；一连二为分裂，二并一为合并。

```python
from pylda.models import LdaModel
from pylda.vis import prepare_views, topic_flow

models = [LdaModel(corpus=seg, num_topics=8, id2word=dct, random_state=42)
          for seg in stage_bows]
views = prepare_views(ttd, dtd, vocab, tf, corpus=texts,
                      stage_models=models, stage_corpora=stage_bows,
                      match_threshold=0.30)

flow = topic_flow(models, stage_corpora=stage_bows)
print(flow["born"], flow["died"])
```

图型与口径的对应关系：主题身份唯一时画河流，读者沿横轴读份额；身份跨段不唯一时画桑基，读者沿边读谱系。给单模型画桑基会退化为一束平行带，给分阶段画河流须先强行对齐编号，新生与消亡被压平。

前者稳定，分片训练的漂移不会转成虚假生灭，适合时段短、结构稳的语料；后者能反映结构变化，但K、阈值与种子都会影响生灭结论，样本小时建议换几个种子复核。同一语料上单模型可能无生灭，分阶段却报告若干，属方法差异而非数据矛盾。

相似度矩阵与聚类用完整词表上的Jensen-Shannon散度，对称、有界在0到1，长尾不会像余弦那样抹平差异。跨阶段对齐是另一套口径：两模型词表不同，各取概率最高的60词映射到并集再比余弦。

若干口径说明：

- UMAP用包内`pylda.umap`，邻域数按`max(2, min(15, 文档数 - 1))`收敛，`min_dist=0.12`，固定种子
- 文档分布默认全量绘制，语料有几千篇时图上点数就是篇数；显式给`max_docs`才按固定种子抽样，抽样数与总数写进图注
- 演变图在线按导出图区的3:2居中出图，宽画布两侧留白并描一圈细边框，窄画布上下留白；导出图本身就是3:2，不参与这一步
- 卡片高度不足340像素时不再外套3:2，改为整张画布绘制：这个高度连段名、篇数与图例都排不开，硬套边框会把色带压成一条线
- 画布被窗口压矮时，演变图把段名、图例与图注的位置先算好再定图区，宁可图矮也不让文字互相压住；图例行数按实际字宽量出，不按主题数估
- 演变图两种口径的带宽含义不同：`single`不画边，宽度直接取该主题在该片的平均占比；`aligned`按源节点归一，一个主题可出多条边。两者都先把每片占比归一到和为1
- 共现网络同篇文档内每对词记一次，单篇最多取400个命中词，线宽取融合值而非共现次数
- 布局由圆周起步而非随机撒点，收尾按2%与98%分位裁剪
- 上述图形与气泡图共用风格、配色、字号档位与中英切换
- 缩放、平移与框选在各页签分别保存状态，`复位`只清当前页签

### 词云

词云落位由自实现的网格占位完成，不引入第三方词云库。形状只决定词能否落在该处，词始终水平排列。

![主题词云](https://raw.githubusercontent.com/tao-lk/pylda/main/images/cloud.png)

图5　K=12时一屏12格，格头标注主题号与占比，字号按词在主题内的概率非线性映射。

- 七种形状：圆形、方形、圆角方、星形、心形、三角形、云朵，经工具栏下拉切换，判定函数为`inShape(name, u, v)`
- 字号按`minFs + (maxFs - minFs) * (1 - t) ** 1.25`映射，指数大于1用于拉开前几个词的差距
- 字号由格子边长决定，不乘界面档位；`fnt`内部会乘`fontScale`，调用前须先除回
- 落位用4像素占位网格，候选点自中心按`max(2.5, 词高 * 0.55)`向外扫描，角步长按周长计算
- 每主题一格，格子按`ceil(sqrt(K))`切分；格子小时按面积与最小字号限词，约每1600平方像素一个词、最少12个

## 静态图主题层

`geo`、`assess`、`construct`、`qca`、`pmc`五包的静态图共用`pylda/_style.py`这一层，语言、字体、字号、配色、分辨率都在这里定，出图函数只向它取值，不再各自硬编码中文标签。页面查看器另有一套`style`与`theme`参数，作用于HTML，与此处无关。

### 全局设置与临时覆盖

```python
import pylda

pylda.set_theme(lang="en", style="paper", scale=1.1, dpi=300)
print(pylda.get_theme())

with pylda.theme(style="dark"):        # 退出时逐项还原，嵌套调用逐层还原
    ax = pylda.pmc.plot_radar(scores)

pylda.reset_theme()
```

| 键 | 默认 | 作用 |
| --- | --- | --- |
| `lang` | `"zh"` | 图上固定文案的语言，取`zh`或`en`，别名`cn`、`english`等一并识别 |
| `font` | None | 字体名。缺省按系统中文字体候选顺序探测，装了什么用什么 |
| `font_path` | None | 直接给ttf路径，绕过字体名查找，容器内只有字体文件时用 |
| `scale` | 1.0 | 全图字号倍率，调一档所有文本等比变化 |
| `style` | `"default"` | 配色方案，见下表 |
| `dpi` | 150 | 新建画布的分辨率，出图像素尺寸随之变化 |
| `grid` | False | 是否画浅网格 |

优先级从高到低为函数参数、`theme`上下文、`set_theme`全局、模块默认。函数签名里的`lang=None`表示未指定，按这条链向上取值，因此逐图覆盖不会污染全局。未知键与未知方案名直接抛`TypeError`或`ValueError`，拼错参数不会静默失效。

`transparent`键在`_style`里保留但未接入任何出图路径，需要透明底时由调用方`savefig(transparent=True)`控制。

### 四套配色

| 方案 | 序列色 | 分类色 | 适用 |
| --- | --- | --- | --- |
| `default` | `RdBu_r` | 八色，绿金赭蓝为主 | 屏幕阅读、综合报告 |
| `paper` | `Greys` | 灰阶八档 | 黑白印刷、期刊插图 |
| `muted` | `YlGnBu` | 低饱和八色，接近Tableau | 多系列图、演示 |
| `dark` | `RdBu_r` | 高饱和八色 | 深色底页面、投影 |

`dark`会连画布底色一起换成该方案的深灰，不只换前景色，浅字落在白底上读不出来。走统一收边的图都受影响；`qca`与`geo`保留各自的轴样式，只换前景与配色。

`pylda.colors(style=None)`取某套配色的字典，键为主色序列`categorical`、序列色`seq`、双向色阶`div`、墨色`ink`、辅助级`muted`与`faint`、网格与面板色、线宽与轴框色。自定义配色直接改`pylda.STYLES`，出一套内部规范时不必逐个函数传参。

### 逐图参数

所有静态出图函数都接受这五个参数，缺省读主题层：

| 参数 | 作用 |
| --- | --- |
| `lang` | 单图语言，`zh`或`en` |
| `style` | 单图配色方案 |
| `fontsize` | 基准字号，其余字号按比例派生 |
| `figsize` | 单图画布尺寸，三维曲面建议宽高比1.2左右 |
| `dpi` | 单图分辨率 |

文本标签的显示另有开关，按图型给：曲面与热力图有`annotate`、`annotate_fmt`；雷达有`labels`、`values`、`value_fmt`；条形与折线有`labels`；三维曲面有`markers`、`contour`、`footer`。要改标题字号时传`fontsize`统一缩放，或取出轴的标题对象单独设置，两者不冲突。

中文字体由本层在绘图时逐次挂`FontProperties`，不改`rcParams`，函数返回后调用方`savefig`仍是同样的字形。`geo.use_chinese_font()`保留作兼容入口，走主题层的图不必先调它。

## 地理分析



`pylda.geo`把文档级主题分布落到空间单元，再做空间统计与出图。它只消费已有对象：主题分布来自`LdaModel`或`vis`的中间结果，坐标与情感由调用方提供。本包不做分词、不做情感推断。

### 最小流程

```python
import pylda.geo as geo

units = geo.read_units('boundary.geojson', as_frame=True)
hit = geo.assign_units(coords, units)          # coords为n行2列，经度在前
table = geo.unit_table(topic_matrix,
                       hit['unit_id'].values,
                       sentiment=senti,        # 每条文档的情感得分
                       time=labels,            # 可选的时期标签
                       all_units=units['unit_id'].tolist())
```

`topic_matrix`可由`geo.topics_from_model(model, corpus)`或`geo.topics_from_prepared(prepared)`直接取得，两处都返回矩阵与主题编号，不必自己拆`get_document_topics`的生成器。

`unit_table`输出以`unit_id`为索引，主题列给均值，情感列给均值与正负占比，`n`为样本量。没有样本的单元保留空值而不是填0，因为Moran与核密度会把0当成真实低值；剔除的无归属文档数记在`attrs['dropped']`。

### 公开函数

| 组 | 函数 |
| --- | --- |
| 单元化 | `assign_units`、`grid_units`、`buffer_units`、`unit_centroids` |
| 聚合 | `unit_table`、`topic_shares` |
| 主题编号对齐 | `topic_vectors`、`align_topics`、`match_topics`、`similarity` |
| 空间统计 | `weights_knn`、`weights_radius`、`row_standardize`、`morans_i`、`getis_ord_gi`、`kde_grid` |
| 聚类 | `cluster_topics`、`cluster_spatiotemporal` |
| 时序 | `mann_kendall`、`emerging_hotspot` |
| 出图 | `plot_choropleth`、`plot_panels`、`plot_matrix`、`plot_stack`、`plot_series`、`plot_kde`、`plot_hotspot`、`plot_labels`、`plot_outline`、`plot_sankey`、`plot_cube`、`classify_hotspot`、`use_chinese_font` |
| 读写 | `read_units`、`fetch_units`、`cache_dir`、`unit_digest`、`to_geojson` |
| 对象对接 | `topics_from_model`、`topics_from_prepared` |

`unit_table`给组内均值，主题列加起来不一定是一，适合空间统计；`topic_shares`给份额，每行归一到一，还接`mapping`把跨期主题列重排到同一套编号，适合堆叠带与构成对比。

### 数值口径

- 全局Moran's I按`I = n / S0 * z'Wz / z'z`计算，期望值`-1 / (n-1)`，方差含`S1`、`S2`，可给解析p值与置换p值。权重未行标准化时按原矩阵算
- `getis_ord_gi`是Gi\*，含当前单元自身，权重对角不足1时补到1；`permutations`大于0时另给经验p值
- `kde_grid`的`cell_size`与输入坐标同单位，经纬度即度，内部按111320米每度换算；`bandwidth_m`始终按米，`density`单位为点每平方公里
- `emerging_hotspot`默认只比首末两期，`mode='all'`时要求全期显著才算持续热点
- `cluster_spatiotemporal`把坐标保持米制，主题向量标准化后按`topic_scale`折成米，`eps`是可解释距离而非标准差单位
- `unit_table`的`sentiment_threshold`是正负分界，不是对称半宽。缺省按数据自动取：全非负取0.5，出现负值取0，实际值记在`attrs['sentiment_threshold']`

### 出图

静态图一律走matplotlib，返回`fig`与`ax`，可注入已有Axes，不调`show`，不改全局`rcParams`。行政区带飞地或湖泊时按外环正向、内环反向拼Path，不会整块填死。

交互与三维走plotly的`choropleth`与`scatter_3d`，不碰mapbox底图，因此不需要token；巨大网格或需旋转查看时用`plot_cube`，没有plotly则回退matplotlib的3D散点。

中文字体不在导入时改全局设置。`geo`的出图已接入主题层，中文字体按当前配置逐次传入；`geo.use_chinese_font()`保留作兼容入口，它只把可用中文字体放到`sans-serif`首位并关掉负号字形替换，走主题层时不必调用。

常用参数：

| 图 | 关键参数 |
| --- | --- |
| `plot_choropleth` | `value_col`、`cmap`、`vmin`、`vmax`、`missing_color`、`title`、`colorbar`、`annotate`、`annotate_fmt`、`annotate_min_area`、`outline`、`figsize` |
| `plot_panels` | `tables`、`ncols`、`titles`、`suptitle`、`cbar_label`、`annotate`、`annotate_fontsize`，色标跨面板统一 |
| `plot_matrix` | `annotate`、`annotate_fmt`、`annotate_fontsize`、`cmap`、`linewidth`、`gridcolor` |
| `plot_stack` | `colors`、`cmap`、`x`，每行自动归一到一 |
| `plot_series` | `x`、`cmap`、`marker`，单指标多期折线 |
| `plot_sankey` | `node_width`、`gap`、`cmap` |
| `plot_cube` | `times`、`cmap`，三维时序散点 |

### 边界数据

边界文件不随包分发，包内只负责读取与校验，数据由使用者自备，来源、精度与许可见`geo/DATA_SOURCES.md`。原因有三：中国行政边界的公开使用涉及审图合规，商业数据源多数禁止再分发，PyPI单文件上限也放不下全国县级数据。

### 兼容

`pylda.geo`是纯增量：不改`models`、`vis`、`corpora`的任何文件，`install_requires`一行未动，新依赖只进`geo`、`geo3d`、`geoall`三个extras。删掉整个`geo`目录即回到0.0.19的行为。

## 评价与排序

### 最小流程

```python
from pylda import assess

scan = assess.k_scan(corpus, dictionary, texts=texts, ks=range(3, 11))
rf = assess.rf_table(theta, polarity, topic_names=names)
scored = assess.weighted_score(rf, weights=(0.5, 0.3, 0.2))
stable = assess.weight_perturb(rf, n=23, topk=4)

diag = assess.indicator_diagnostics(rf, weights=(0.5, 0.3, 0.2))
norm = assess.normalization_sensitivity(rf, weights=(0.5, 0.3, 0.2))
base = assess.fusion_baseline(rf, weights=(0.5, 0.3, 0.2))

assess.plot_fusion(base)
assess.plot_perturb(stable)
```

`theta`是文档主题分布，`polarity`是每文档的情感极性，1为正向、-1为负向、0为中性。情感来源不设限，词典分、预训练概率、星级换算均可，先用`polarity_from_score`把0到1的概率转成极性。

### 选K的三条规则

`pick_k`给三条机械规则，缺省`rule='tradeoff'`。`coherence`取一致性最大；`elbow`取困惑度曲线拐点，做法是先按K排序，取最佳已见包络抹掉局部回升，再把横轴与相对降幅各自归一到0到1，取降幅减横轴最大的一格；`tradeoff`把一致性峰值与困惑度最低点按无量纲相对损失折中。

记一致性最大值为Cmax、最小值为Cmin、困惑度最低值为Pmin。候选K的相对一致性损失为`lC = ΔC / SC`，其中`ΔC = Cmax − CK`，`SC`取`|Cmax|`与`Cmax − Cmin`中的较大者且不小于`1e-12`；相对困惑度损失为`lP = ΔP / Pmin`，`ΔP = PK − Pmin`。折中损失为`L = lC + w × lP`，取L最小的K，同损取较小K。`perplexity_weight`即w，缺省0.25，表示1%的相对一致性损失要由4%的相对困惑度改善抵消，一致性权重是困惑度的四倍。规则没有硬阈值，`w=0`退化为一致性最大，`w`越大越偏向困惑度最低。例如次优K一致性相对低1%而困惑度相对低20%，它的L为0.01，一致性最优K的L为`0.25 × 0.25 = 0.0625`，因此选次优K。两项亏损都非负，Pareto被支配的K不会胜出。`coherence`与`elbow`保持旧版行为，旧项目显式传规则即可原样运行。

`k_scan`默认按`random_state`划出20%保留集，`holdout_ratio=0.2`。每格只用训练集训模型，`perplexity`列是在保留集上算的预测困惑度`exp(-Σ n_dw log Σ θ_dk β_kw / 总词次)`，`coherence`在训练集上计算。预测困惑度不含主题词先验项，但仍不保证随K单调下降：局部回升可能来自训练随机性、保留集抽样波动或欠收敛，不能一律解释成未收敛。

`elbow`只是收益递减形态下的机械启发式。局部回升按已见最优包络抹平；困惑度全程几乎不降或整体上升时拐点不可辨认，函数退回一致性峰值。三种情形都给`RuntimeWarning`，报告里要写清用的是哪条规则。`tol`控制判定阈值，缺省0.01，指全程相对降幅不足1%即视为水平。`holdout_ratio=0`可关闭划分，但此时困惑度在训练语料上计算，只适合诊断单个模型。

情感标签还能喂进连续分数，此时先算每主题构成，再叠检验与演化：

```python
prof = assess.sentiment_profile(theta, polarity, topic_names=names)
test = assess.sentiment_test(prof)
trend = assess.sentiment_trend(theta, polarity, dates, topic_names=names, freq='Q')

assess.plot_sentiment_cloud(texts_tokens, polarity)
assess.plot_topic_pie(prof, topics=[0, 2, 5], ncols=3)
assess.plot_sentiment_diff(prof, test=test)
assess.plot_sentiment_trend(trend)
```

### 公开函数

| 环节 | 函数 |
|---|---|
| K寻优 | `perplexity`、`predictive_perplexity`、`k_scan`、`pick_k` |
| 主题与情感交叉 | `sentiment_cross`、`polarity_from_score`、`polarity_profile` |
| 情感结构 | `polarization`、`sentiment_profile`、`sentiment_test`、`sentiment_trend` |
| 象限 | `quadrant`、`ipa` |
| 三维指标与排序 | `rf_table`、`weighted_score`、`weight_perturb`、`classify` |
| 融合诊断与基线 | `indicator_diagnostics`、`normalization_sensitivity`、`fusion_baseline`、`entropy_weights`、`critic_weights`、`fit_sentiment_dist` |
| 情感尺度 | `detect_sentiment_scale`、`normalize_sentiment` |
| 评价出图 | `plot_kscan`、`plot_quadrant`、`plot_priority` |
| 情感出图 | `plot_sentiment_cloud`、`plot_sentiment_hist`、`plot_topic_pie`、`plot_sentiment_diff`、`plot_sentiment_trend`、`plot_polarization` |
| 融合出图 | `plot_fusion`、`plot_perturb` |

### 数值口径

- 困惑度有两套口径。`assess.perplexity(model, corpus)`或`pylda.perplexity(model, corpus)`是`exp(-log_perplexity)`，`log_perplexity`返回每词对数似然下界，含主题词β先验与变分熵项，随K×V增长，只适合描述单个模型，不要用来横向比较不同K；子集评估传`total_docs`。`assess.predictive_perplexity(model, corpus)`或`pylda.predictive_perplexity(model, corpus)`是保留集预测困惑度，`k_scan`的`perplexity`列用它计算，训练与评估语料分离。两者全程双精度，换语料或换词典后绝对值不可比
- `predictive_perplexity`只评估固定模型，不拆分数据也不更新模型。保留集必须用训练词典编码且不能更新词典，OOV按统一规则处理并报告覆盖率；不同K只有使用同一保留集、同一词典和同一预处理才可比。函数按批流式处理，空文档与零权重词项跳过，重复词编号合并权重；β按行归一化且不加平滑，正权重词在全部主题上概率为零时返回`inf`。语料为空、全部词权重为零、词编号越界或非整数、权重为负或非有限值、β含非法值或主题数不一致时抛错。θ优先由`model.inference`批量推断，模型没有该方法时退回`get_document_topics`并补齐主题；`iterations`与`gamma_threshold`会影响结果，比较时应保持一致。`EnsembleLda`需先调用`generate_gensim_representation`。pylda模型的`random_state`在评估前后恢复；预测困惑度只衡量词预测能力，选K仍需结合一致性与主题可读性
- `R`为负面数比正面数，正负失衡的尖锐度。`P`为负面占比，`F`为主题文档占比。`R`是本库组合出来的指标，依据是负面偏差与服务失败研究，不是现成量表
- `weighted_score`的min-max只在参与排序的主题之间做，加进新主题后旧分数不可直接沿用
- `weight_perturb`在满足`w1 > w2 > w3`的权重网格上等距抽n组，网格确定性，同一输入必得同一组权重。Spearman只说明排序对权重不敏感，不说明指标有效
- 不提供KANO。标准KANO靠正反向两道题交叉判定，用单条评论的星级分箱测出来的是满意度分布，套上Better与Worse公式会被误读成属性分类

### 融合前提的诊断

加权把`R`、`P`、`F`合成一个综合分，隐含四个前提：指标方向一致、无量纲化不改变结论、指标之间可互相补偿、指标间冗余可控。四条都要查，权重扰动只覆盖其中一部分。

- `indicator_diagnostics`给出Pearson与Spearman相关阵、VIF、条件数、综合分的标准差与变异系数。两指标相关超过0.9、VIF超过10、变异系数低于0.1这三条都在`notes`里点名
- 条件数按列z标准化后算，不标准化时量纲主导结果，随便一组指标都能算出上万
- `normalization_sensitivity`逐种归一化重算排序。min-max、z-score、除以最大值、除以和都是逐指标仿射变换，同一种方法用于全部指标时排序恒等，τ=1是恒等式而非稳健性证据；只有rank、向量归一与对数压缩这类非线性缩放会动排序
- `fusion_baseline`把等权、TOPSIS、几何平均、熵权、CRITIC与单指标各算一遍，两两比Kendall
- `weight_perturb`的`scheme`可取`grid`、`dirichlet`、`interval`、`loo`、`all`。`loo`逐个删指标并把权重按份额分给其余，删掉后顺序约束失效，此时只查非负
- 扰动结果的`report`含Kendall均值与5分位、Top-k重合率均值与最低、对子反转率均值与最高、区分度最低比值

权重扰动是稳健性检验，不能单独证明加权相加合理。扰动稳定但指标强相关、区分度低时，稳定只说明那个复合方向没变。

### 情感分的取值范围

各家情感模型的输出区间不同，直接混用会让阈值、聚合与分布拟合全线错位。本包把连续情感分统一到0到1、中性0.5，标签统一成1、0、-1。

| 来源 | 原生区间 | 进本包的路径 |
|---|---|---|
| VADER、TextBlob | -1到1 | `normalize_sentiment`映射 |
| SnowNLP、多数中文分类器概率 | 0到1 | 直接可用 |
| 大模型1到5打分 | 1到5 | `normalize_sentiment`映射 |
| 大模型0到10打分 | 0到10 | `normalize_sentiment`映射 |

- `detect_sentiment_scale`按最小与最大值猜区间：出现负值为-1到1，不超过1为0到1，再往上是1到5、0到10、0到100。低于-1或同时有负值又大于1的不猜，直接报错要求显式指定
- `normalize_sentiment(score, source='auto', target='01')`线性映射到0到1，`target='neg11'`可映射回零对称
- 映射是仿射变换，不改变分布形状，拟合结果、KS检验与秩相关不受影响，受影响的是依赖中性点的正负占比
- `fit_sentiment_dist`的`bounds`跟着定义域走，-1到1的数据传`bounds=(-1.0, 1.0)`，beta这类有界族的loc与scale会被钉到该区间
- `plot_sentiment_hist`只收0到1，越界时报错并提示先调`normalize_sentiment`

### 情感分布拟合

`fit_sentiment_dist(score, candidates=None, criterion='aic', bounds=(0.0, 1.0), pool='default')`默认自动挑最合适的分布，不限于beta与正态，也可手动指定。

| 档 | 数量 | 成员 |
| --- | --- | --- |
| `core` | 5 | beta、truncnorm、arcsine、uniform、norm |
| `bounded` | 7 | 前五个加johnsonsb、triang |
| `default` | 12 | 前七个加lognorm、gamma、expon、weibull_min、skewnorm |
| `extended` | 17 | 前十二个加chi2、invgamma、t、laplace、logistic |

- `criterion`支持`aic`、`bic`、`ks`，缺省AIC
- 有界族的loc与scale固定到定义域，右偏族只固定左端到零，被固定的参数不计入自由度，否则AIC会把有界族系统性地判差
- 离散分布如泊松、二项、负二项不能拟合连续情感分，传进来直接报错说明原因
- `candidates`可传任意`scipy.stats`里有`fit`的分布名，`lognorm`、`expon`直接用原名，`normal`、`gaussian`映射到`norm`
- 数据确实来自某个分布，不代表它一定被选中。四百条样本下beta生成的分数，韦布尔的AIC可能低一两个点，这是有限样本的正常波动，报告里写选中项与次优的AIC差即可
- 样本少于20条时`attrs['note']`标出拟合优度只作参考，失败的候选也写在同一处，不会被静默丢掉
- 双峰数据用单峰分布硬拟合时KS必然显著，p接近0不代表代码出错，按极性拆开分别拟合通常就能对上

`plot_sentiment_hist`的`fit`默认`auto`，传`None`不画曲线，传具体分布名只拟合该分布；`pool`与`candidates`决定候选池，`criterion`与`fit_sentiment_dist`一致。

### 情感结构的口径

- `polarization`是归一化熵，分母取标签体系的类别数，由`neutral`是否为None决定二类或三类，不看样本里是否出现中性。缺一类时分子自然变小，表示该主题比均匀分布更集中，跨主题仍可横向比较
- `sentiment_profile`的净情感为正负占比之差，取值-1到1。软权重下主题内极化度没有定义，该列返回NaN，不填一个看起来合理的数
- `sentiment_test`走卡方，同时给Cramér's V与最小期望频数。期望频数小于5的格子超过两成时V会被高估，结论只当方向看
- `sentiment_trend`的时间列可以是日期也可以是数值。日期按`freq`分箱，数值按等宽分箱并把期标签压成`P1`到`Pn`，原边界留在`attrs['bins']`
- 一维硬标签推断主题数时取`max+1`，某期缺掉编号最大的主题会把主题数算少，分片调用时传`num_topics`显式定住

### 出图取舍与参数

情感层只做六张：正负词云对照、直方图叠概率拟合、主题内占比饼、堆叠条配标准化残差、净情感演化、净情感乘极化度散点。三维情感散点与二维重复且读不准，情感雷达与`construct`的雷达重叠，逐主题逐极性的十八宫格词云在小面板上看不清字，这三类不做。

融合层只做两张：`plot_fusion`画方法乘主题的名次热力图配Kendall矩阵，`plot_perturb`画各主题得分区间配τ分布。相关性热图与VIF条形图不做，诊断表已在返回值里。

| 图 | 关键参数 |
| --- | --- |
| `plot_sentiment_hist` | `bins`、`fit`、`pool`、`candidates`、`criterion`、`neutral_band`、`figsize` |
| `plot_topic_pie` | `topics`按主题名或行位置挑图，`ncols`定列数、行数自适应，`min_docs`大于一真正滤掉样本太少的主题，`title_fontsize`默认10.5 |
| `plot_sentiment_diff` | `test`、`sort_by`、`figsize` |
| `plot_sentiment_trend` | `key`、`names`、`figsize` |
| `plot_polarization` | `label`、`figsize` |
| `plot_fusion` | `figsize`、`cmap`、`annotate`，左右子图字色都随格子底色 |
| `plot_perturb` | `figsize`、`bins`、`sort_by`，右侧标签留足边距 |

词云单独挂在`sentiment`这一档extras上，其余五图只要matplotlib。缺`wordcloud`时`plot_sentiment_cloud`抛带安装指引的ImportError，不静默返回空图。

## 构念映射

### 最小流程

```python
from pylda import construct

mapped = construct.seed_mapping(topics, lexicon, topn=30, min_share=0.3)
prob = construct.dim_scores(theta, mapped['matrix'], dims=mapped['dims'])
scores = construct.case_scores(prob, case_keys, valid=valid_mask, scope='both')
quality = construct.mapping_quality(mapped['table'], topics, lexicon, mapped['matrix'])
```

`topics`是每个主题的词表，元素可以是`(词, 概率)`也可以是纯词。`lexicon`是`{构念名: [种子词]}`，对应PERVAL一类理论量表的操作化。

### 公开函数

| 环节 | 函数 |
|---|---|
| 映射 | `seed_mapping`、`label_topics`、`merge_topics` |
| 文档级得分 | `dim_scores` |
| 案例级聚合 | `case_scores`、`coverage` |
| 映射质量 | `mapping_quality` |
| 出图 | `plot_mapping`、`plot_radar` |

### 数值口径

- 份额按主题词的概率质量算，不是词频计数。不同构念的种子词数量差别大，所以份额先跨主题做z值再取最大值，避免种子多的构念变成兜底类
- 硬映射的矩阵是0与1，软映射用份额。`dim_scores`是`theta @ matrix`，`normalize=True`时每篇文档的构念得分归一到一
- `case_scores`一次给三套：`mean`是构念强度均值，`share`是文档内归一后的均值，`cov`是构念得分达到阈值的文档比例。`scope='both'`时`full`与`valid`两套并存，列名带后缀
- 映射本质是内容效度的操作化，不是统计推断。`margin`小于阈值的主题必须人工判读，`mapping_quality`只负责把它们挑出来

### 出图与参数

| 图 | 关键参数 |
| --- | --- |
| `plot_mapping` | `annotate`默认True，每格都标值，格内字色随底色；`annotate_fmt`、`annotate_fontsize`、`cmap` |
| `plot_radar` | `dims`、`labels`、`cmap`、`label_width`限制轴标签宽度、`rpad`留出标签与圆环的间距，多案例叠绘时标签按角度错开 |

## 模糊集比较

### 最小流程

```python
from pylda import qca

cond = qca.calibrate_frame(raw_conditions)
out = qca.calibrate(raw_outcome)
nec = qca.necessity(cond, out)
tt = qca.truthtable(cond, out, freq=1, incl=0.9)
complex_sol = qca.minimize(cond, out, freq=1, incl=0.9, solution='complex')
inter_sol = qca.minimize(cond, out, freq=1, incl=0.9, solution='intermediate',
                         directional={'教育价值': 1, '社会价值': 1})
pars_sol = qca.minimize(cond, out, freq=1, incl=0.9, solution='parsimonious')
core = qca.core_conditions(pars_sol, inter_sol)
```

### 内容分析编码层

fsQCA进入校准之前先要在原始量表上编码。`qca`把这一步独立出来：`codebook`定义变量、角色、量表范围、等级判据、词典与校准锚点；词典法、人工编码、大模型编码只往同一张长表写原始整数与证据，不直接输出0到1隶属度。原始值矩阵先冻结，再由`calibrate_coded`按codebook锚点校准。

```python
import pandas as pd
from pylda import qca

book = qca.codebook({
    "digital": {
        "role": "condition", "kind": "ordinal", "max_value": 2,
        "definition": "数字化建设推进程度",
        "rubric": {0: "未涉及", 1: "单点应用", 2: "系统部署"},
        "terms": ["数字化", "数字平台"], "excludes": ["仅提信息化规划"],
        "example_high": "建设统一数字平台", "example_low": "未涉及数字化",
        "lexicon_cutpoints": (1, 2), "anchors": (0, 1, 2),
    },
    "coordination": {
        "role": "condition", "kind": "binary",
        "definition": "是否建立跨部门协同机制",
        "excludes": ["独立推进"], "example_high": "建立跨部门协同机制",
        "example_low": "各部门独立推进", "anchors": (0, 0.5, 1),
    },
    "performance": {
        "role": "outcome", "kind": "ordinal", "max_value": 2,
        "definition": "绩效目标明确程度",
        "rubric": {0: "未提绩效", 1: "有要求无量化", 2: "有量化指标"},
        "terms": ["绩效"], "example_high": "满意度提升至95%",
        "example_low": "未提绩效", "lexicon_cutpoints": (1, 2),
        "anchors": (0, 1, 2),
    },
})

lex = qca.lexicon_code(texts, book)
man = qca.manual_sheet(book, list(texts), coders=("h1", "h2"))
# 人工填完 raw_value 与 evidence 后
chk = qca.manual_check(man, book, texts=texts)
llm = qca.llm_code(texts, book, backend, runs=2, temperature=0.0, verify=True)
long = pd.concat([lex["long"], man, llm["long"]], ignore_index=True)

review = qca.coding_review(long, book, reference="manual")
raw = qca.to_raw_matrix(long, book, method="manual")
cal = qca.calibrate_coded(raw, book, avoid_half="lower")
cond = cal[book.attrs["condition_ids"]]
out = cal[book.attrs["outcome"]]
```

`backend`由调用者提供，签名是`backend(messages, temperature=..., json_mode=...)`，返回模型回复字符串或结构化对象；包内不发网络请求，不保管凭据。`texts`是按案例组织的字典或文本序列。

口径与边界：

- codebook列顺序固定为`var_id`、`var_name`、`role`、`kind`、`min_value`、`max_value`、`definition`、`rubric`、`terms`、`excludes`、`example_high`、`example_low`、`lexicon_cutpoints`、`anchors`、`notes`。`role`只接受`condition`与`outcome`，必须恰好一个结果变量、至少一个条件变量、条件数不超过10。`kind`只接受`binary`、`ordinal`、`count`。有序变量必须给`max_value`与覆盖全部等级的`rubric`；`anchors`必须严格递增；`lexicon_cutpoints`只用于有序变量，长度等于`max_value - min_value`，取值严格递增正整数
- 结构性错误直接抛错，缺少词典词表、排除项、正反例或锚点这类建议性缺项写入`book.attrs["issues"]`，不阻止只用人工编码的流程。`book.attrs["schema_hash"]`绑定变量定义、量表、判据、词典、示例与锚点，用来核对跨批次编码是否同一套体系
- 长表固定使用`qca.CODING_COLUMNS`，`method`取`lexicon`、`manual`、`llm`，`raw_value`是原始量表上的可空整数，证据、定位、是否回验、置信度与备注都保留。长表不存模糊隶属度，避免把校准选择混进编码环节
- 词典法先做NFKC归一与空白折叠，大小写可忽略，长词优先，已占用字符区间不再复用，英文与数字词要求两侧不是字母或数字。二值变量按是否命中记0或1，计数变量记非重叠命中次数，有序变量按`lexicon_cutpoints`映射等级。词典只做字面匹配，不处理否定、反讽与隐含语义，零命中和词表命中明细要回去看判据
- 人工表由`manual_sheet`按编码者分开生成，初始值留空；`manual_check`检查重复、缺行、未填、正等级缺证据、文本证据回原文与编码者数。人工表里的`final`、`adjudicated`、`adjudicator`、`referee`、`裁决`、`终审`作为裁决者，收矩阵时优先于独立编码者多数决
- 模型编码用`build_coding_prompt`拼四段提示，模型只输出原始整数与逐字证据。`parse_coding_output`容忍代码围栏、裸数组与前后说明；`validate_coding_items`拒绝未知编号、重复编号、非整数、越界值、正等级缺证据与越界置信度，`strict=True`时不合格或缺失变量直接抛错
- 证据回原文在`llm_code`内完成，支持`verify=True`。原文找不到的证据标`verified=False`并在`note`写明，记录仍留在长表里进复核队列，不静默丢弃。零值证据可以留空，若模型给了原文否定表述也照样回验，编造的证据会被标出
- 多轮采样才能测稳定率，`llm_coding_stability`按案例乘变量报多数值、多数占比、不同取值数、极差、平均绝对偏差与稳定/不稳定标记。单轮结果的整体稳定率记NaN并提示未测，不用1.0冒充稳定
- `coding_review`不做三法加权合成。人工内部信度只对独立人工编码者计算，按变量调用Krippendorff alpha，二值与有序变量用ordinal距离，计数变量用interval距离，默认排除裁决者。机器对参照报精确一致率、相差不超过1的比例、平均绝对误差、偏差方向与一致性alpha，二值变量另报精确率、召回率与F1
- 复核队列汇总人工缺失、人工不一致、参照缺失、词典缺失、人工与词典不一致、模型缺失、模型多轮不一致、稳定率低、证据未校验、置信度低、人工与模型不一致、词典与模型不一致与模型多数决平票，分high与medium优先级。取哪套原始值由研究者按复核结果决定
- `to_raw_matrix`按案例乘变量收矩阵。同一格多位编码者或多轮采样按多数决，平票留缺失并记入`attrs["ties"]`；`fill`缺省保留缺失，显式填值必须落在对应变量量程内，补了多少格记在`attrs["filled"]`
- `calibrate_coded`按codebook逐变量锚点校准。有界量表按codebook的理论量程归一，不按样本最小最大值归一，避免样本只观察到1和2时把交叉点1整体错位；无上界计数变量用锚点与观察极值的并集作临时量程，原始锚点与缩放后锚点都记在attrs。缺失保持NaN，进入`truthtable`前必须显式处理
- `avoid_half`是显式选择项，默认不改`calibrate`与`calibrate_frame`旧行为，交叉点仍可能返回0.5。取`lower`把恰好0.5替换为0.499，取`upper`替换为0.501，也可传0到1之间的具体值，结果attrs记录实际替换值

### 公开函数

| 环节 | 函数 |
|---|---|
| 变量体系与长表 | `codebook`、`make_coding_long`、`CODING_COLUMNS`、`METHODS` |
| 词典法 | `lexicon_code` |
| 人工编码 | `manual_sheet`、`manual_check` |
| 大模型编码 | `build_coding_prompt`、`parse_coding_output`、`validate_coding_items`、`llm_code`、`llm_coding_stability` |
| 复核 | `coding_review` |
| 原始矩阵 | `to_raw_matrix` |
| 校准 | `calibrate`、`calibrate_frame`、`calibrate_coded` |
| 必要性 | `necessity` |
| 真值表 | `truthtable` |
| 布尔最小化 | `minimize`、`core_conditions`、`solution_membership` |
| 出图 | `plot_xy`、`plot_solution` |

### 数值口径

- 直接校准走Ragin 2008的三锚点法，在对数几率尺度上以交叉点为0.5分段线性接1与0，与R语言QCA包的`calibrate`默认行为一致。缺省锚点取样本的5、50、95分位数
- `calibrate_coded`按codebook量表的理论量程归一，再套用各变量锚点；计数变量量程无上界，用锚点与观察极值的并集归一。`avoid_half`默认None，保持交叉点0.5的旧行为，取`lower`或`upper`时只替换严格等于0.5的隶属度
- 必要条件一致性为`Σmin(X,Y)/ΣX`，覆盖度为`Σmin(X,Y)/ΣY`，`RoN`为`Σ(1-X)/Σ(1-min(X,Y))`。`RoN`低说明条件接近恒为1，一致性过得去但没解释力
- 真值表的组态隶属度取该组案例各条件的最小值，不是先把案例二分化再算
- 复杂解只用赋值为1的观察组态；简约解把全部未观察组态当无关项；中间解只纳入与方向性期望兼容的余项
- 中间解不给`directional`时不报错，行为与R包一致：照常输出，但内容等于复杂解，`actual_solution`记为`complex`，`diagnostics.note`写明原因并发出`RuntimeWarning`。需要真正的中间解必须显式给方向性期望
- 核心条件指同时出现在简约解与中间解中的条件，只出现在中间解中的是边缘条件
- 条件数上限为10，超过直接拒绝。真值表行数与素蕴含项数量随条件数指数增长

### 出图与参数

两张图都按教科书读法补足示意，不只看散点形状。

| 图 | 读法 | 关键参数 |
| --- | --- | --- |
| `plot_xy` | 横轴条件隶属度、纵轴结果隶属度，四个象限标出充分性、必要性与两条对角线，图内给出一致性、覆盖度与每个象限的案例数 | `label`标案例名、`s`点大小、`quadrants`开关象限与辅助线、`color` |
| `plot_solution` | 横轴解的整体隶属度、纵轴结果，格内标命中案例，图下方列出各解项与核心、边缘标记，并给一致性、覆盖度、PRI | `list_terms`开关解项清单、`terms_max`清单上限、`s`点大小 |

两张图高度较矮、宽度保持，排在一起时同一行对齐；字号偏小是为了容纳象限说明与解项清单，需要大图时直接传`ax`到自建figures。

## 政策文本指数

PMC指数模型把一篇政策文本压成若干一级变量的二值编码，一级得分为该维二级变量的算术平均，指数为各维之和，九个一级变量按列填进3×3方阵得到曲面。模型本体只有这五条，维度要按研究问题自建：原文献的十维测的是政策建模类论文的质量，不是政策内容，直接搬会把「有没有用某个模型」当成「政策有没有某性质」。

三种编码法共用一张编码长表，`pmc.LONG_COLUMNS` 十四列，`method` 分词典、人工、LLM，`measure` 分「有没有提到」与「支持还是反对」。比较、合并、复核、信度全部只认这张表，换方法不必换下游代码。

### 最小流程

```python
import pandas as pd
from pylda import pmc

schema = pmc.variable_table(spec)  # 九维，每维至少三个二级变量
lex = pmc.lexicon_encode(texts, schema)  # 词典法，返回 long、hits、coverage、notes
man = pmc.manual_sheet(schema, list(texts), coders=('a', 'b'))
llm = pmc.llm_encode(texts, schema, backend)  # backend 由调用者提供，包内不发网络请求
long = pd.concat([lex['long'], llm['long'], man], ignore_index=True)

cons = pmc.consensus(long, schema=schema)  # 三法合并，另给 provenance 与 pending
scores = pmc.score_table(cons['matrix'], schema)  # 一级得分
index = pmc.pmc_index(scores)  # 指数
level = pmc.grade(index)  # 按比值分级
surf = pmc.surface(scores)  # 3×3 方阵

alpha = pmc.alpha(coder_wide)  # 人工内部信度
report = pmc.compare(long, truth='manual', machine=('lexicon', 'llm'))  # 机器对人工
queue = pmc.review_queue(long, schema=schema)  # 需要人读原文的格子
```

缺方法不影响整条链。只有词典法时长表里没有 manual 与 llm 行，`consensus`、`score_table`、`pmc_index`、`surface` 照常跑完；缺人工时平票格子留缺失并进 `pending`，不会静默补零。

### 公开函数

| 环节 | 函数 |
|---|---|
| 变量体系 | `variable_table`、`screen_dimensions`、`dims_of`、`vars_of`、`schema_hash` |
| 词典法 | `lexicon_encode`、`lexicon_matrix`、`lexicon_audit`、`normalize` |
| 编码长表与人工表 | `make_long`、`to_matrix`、`manual_sheet`、`manual_check` |
| LLM法 | `llm_encode`、`llm_stability`、`build_prompt`、`parse_llm_output`、`validate_items` |
| 合并与复核 | `consensus`、`review_queue` |
| 指数 | `score_table`、`pmc_index`、`grade`、`compare_dimensions` |
| 曲面 | `surface`、`surface_gap`、`polarity`、`concavity`、`surface_summary` |
| 信度 | `alpha`、`compare`、`agreement_table` |
| 出图 | `plot_surface`、`plot_surface3d`、`plot_radar`、`plot_radar_compare`、`plot_scores`、`plot_pmc`、`plot_compare` |

### 数值口径

- 一级得分的分母是该维全部二级变量个数，不是固定等分。原文表5里X1有七个二级变量，六个命中得0.86，X5有八个，五个命中得0.62，测试按这两个数反算校验
- 指数是各维之和的连续值。原文写成0到10的整数是舍入结果，包内不舍入，出报告时再取两位
- 缺失默认记0且分母不变，补了几格记在`imputed`，是否全格齐备记在`complete`。`missing='nan'`让该维得分直接缺失，`'partial'`改用实际有值的个数作分母
- 分级按比值不按绝对分，三条线是0.9、0.7、0.5。维度数一变，绝对分就不可比：九维得4.5与十二维得6都是「一半维度提到」，直接比绝对分会把维度多的政策抬成更好
- 曲面按列填充，`reshape(3, 3, order='F')`，得到`[[X1,X4,X7],[X2,X5,X8],[X3,X6,X9]]`，与原文表达式一致。按行填得到转置方阵，图形状正常但坐标含义全错，所以`order`必须显式给，不足九维直接报错
- 词典匹配先做NFKC归一与空白折叠，长词优先，命中区间不再复用；英文与数字词要求两侧不是字母数字，中文不加词边界。否定窗口只对`stance`生效，`mention`问到即记1
- LLM输出必须过证据回原文校验，证据句逐字找不到时`verified`记`False`，无论判0还是判1。多轮采样另报稳定率
- α只用于人工之间，机器对人工用精确率、召回率、F1与kappa。两套数字分开报：混在一张α表里会被机器的高一致率拉高，看上去很好而实际什么都没测。正例稀少时kappa与一致率都可能虚假地好看，三个一起看才够

### 三法分工与互补

| 方法 | 定位 | 失效处 |
|---|---|---|
| 词典法 | 全量初筛、打底、给出可举证的命中位置，支撑敏感性分析 | 反讽、条件句、省略，以及同一表述在不同语境下含义相反 |
| 人工编码 | 建金标准、校准词表、复核机器分歧，出效度证据 | 成本、编码者漂移，无法全量 |
| LLM编码 | 扩样本、做预标注，读得懂语境且能全量跑 | 不可复现与幻觉，会编出听起来像原文的句子 |

互补有四条：词表全样本零命中的变量往往说明判据写得太抽象，先改判据再看模型输出；模型命中的表述而词表没有，是人扩充词表的候选，不必全量人读；词典与LLM相反、LLM多轮不稳、证据回原文找不到，这三类必进复核队列，其余由机器定案并留痕；信度分层报，人工内部α，机器对人工精确率召回率。

### 出图与参数

七张图都返回`(figure, axes)`，传入`ax`即画在该轴，不落盘，不改全局。七张都接受`lang`、`style`、`fontsize`、`figsize`、`dpi`，缺省读主题层。唯一例外是`plot_surface3d`在`faceted=True`时返回`(figure, axes列表)`。

| 图 | 读法 | 关键参数 |
|---|---|---|
| `plot_surface` | 单份政策的九宫格方阵，格内上方小字标维度编号与名称、居中大字标分值，按底色取黑白字 | `doc`选文档、`order`九维顺序、`cmap`默认取当前配色的双向色阶、`annotate`、`cbar` |
| `plot_surface3d` | 同一方阵抬成三维曲面，九个格点按原值打点并挂维度编号，格间双三次插值，底面投等高线，峰谷对应长板与短板；左栏留出九维分表，标题下行写指数与等级，右缘竖排色条，末行给出维度名，单图即可读数 | `doc`、`order`、`total_order`总分维度表、`table`左栏分表、`subtitle`指数等级副标题、`panel`面板编号、`labels`格点分值、`label_id`格点编号、`label_fmt`标值格式、`mesh`曲面网格线、`floor`地板投影、`levels`地板等高线级数、`view`视角预设`iso`/`front`/`top`、`faceted`多文档拼版、`elev`仰角、`azim`方位角、`factor`插值倍率、`contour`、`markers`、`zlim`固定0到1、`footer`、`footer_size`底部维度行字号、`footer_color`底部维度行颜色 |
| `plot_radar` | 一级得分雷达，径向固定0到1不按最大值缩放，维数不限，四维到十二维都能看形状 | `doc`、`order`扇区次序、`fill`填充透明度、`gridlines`环数、`labelpad`、`values`顶点标值、`labels`、`value_fmt` |
| `plot_radar_compare` | 多份政策叠加在同一张雷达图对比维度差异，自动分配分类颜色、实线虚线点划线点线与顶点标记，右侧图例列出政策 | `docs`选择政策、`order`扇区次序、`fill`多条填充默认关闭、`legend`、`markers`、`values`顶点标值、`value_fmt` |
| `plot_scores` | 文档乘维度热力图，行按指数降序，刻度只留`X1`到`X9`，维度名与编号的对照居中折行放在轴下 | `order`列顺序、`cmap`、`annotate`、`names`关掉对照行、`figsize`、`footnote_size`对照行字号、`footnote_color`对照行颜色 |
| `plot_pmc` | 指数条形图，条按分级着色，三档阈值按维度数换算到指数刻度并注明分界值 | `ref`改参考线、`annotate`、`xlim`、`figsize` |
| `plot_compare` | 精确率、召回率、F1三根条并排，短板立刻显现，横轴方法名带κ | `ax`、`title`、`figsize` |

二维与三维回答的问题不同：二维方阵便于逐格读数与放进两栏排版的论文，三维曲面便于一次看清九个维度的相对高低与整体形态，跨文档比较时`zlim`钉住0到1才可比。曲面要求九个一级变量、按列填充，雷达不要求，八维或十维体系可直接看雷达，多份政策可用`plot_radar_compare`叠在一张图上比较。十维体系若仍想画三维曲面，可把九个维度传给`order`、把全部十个维度传给`total_order`，隐藏的第十维不进入曲面与分表，但仍计入副标题和分表里的PMC指数与等级。

三维曲面的默认形态按期刊单栏设计：`figsize`取5.6乘4.8英寸，画布左侧三成留给分表，曲面本体占右七成，六号字以下不出现，色条与地板等高线同时承担读数与形态两个任务。多份政策比较用`faceted=True`，两列排布，各格标题带指数与等级，左上角标面板字母，九维名只在最后一格下方写一次，色条共享一条以免同色不同义。

九个格点始终标注维度编号，编号是曲面与左栏分表之间的唯一锚点，关掉就只剩位置对应关系。分值是否注明由`labels`决定，缺省跟随拼版：单图不写，因为分表已经给了九个数；拼版每格没有分表，默认写明并把编号与分值排成两行，避免半幅宽的格子里横排相撞。要强制开关就显式传`labels=True`或`False`，`label_id=False`可单独去掉编号。

三维曲面默认不写格点分值。九个格点都压数字会盖住曲面形态，数值由左栏分表承担；拼版与答辩单页需要图内直接读数时`labels`缺省已开，单图要开就传`labels=True`，`label_fmt`给格式化串。

热力图轴下的`X1`到`X9`对照行与三维图底部维度行不再依赖灰色小字后处理。两行都按画布宽度自动折行并居中，缺省字号接近基准字号、颜色取主文字色；`plot_scores`用`footnote_size`、`footnote_color`直接指定，`plot_surface3d`用`footer_size`、`footer_color`指定。新参数都放在签名末尾并有缺省值，旧调用、旧后处理按`X1`开头定位唯一文本对象的写法仍可用。

两处口径：缺值格画灰底斜线，因为缺值在双向色阶上落成白色，与刚好0.5分不开；九维时阈值线落在8.1、6.3、4.5，各文档维度数不一致时不画，阈值对不上同一刻度。精确率或F1的分母为零时柱高是NaN，位置上留短横而不是空白。

### 边界

- 不自建维度。`variable_table`只校验结构：五项字段缺一不可，每维二级变量不少于三个，排除项不能与典型表述相同。维度是否适配研究对象是人来判断的
- 不做文本清洗、分词与OCR。输入按原样处理，PDF缺段与表格混排会连带三种方法一起错
- 不内置网络调用。`llm_encode`只接受`backend`可调用对象，模型选择、凭据与数据外发留在包外
- 不做自动维度发现，不做KANO式加权。一级变量等权是原模型设定，加权会把指数变成自定义指标，与文献不可比
- 曲面的`concavity`只是中心与八邻域均值之差这个描述量，不是文献06的凹度指数，不借它的名义

## 绘图通用约定

五个分析包的静态图共用两层：`_style.py`管语言、字体、字号、配色与分辨率，`_draw.py`只管热力图里该用什么字色。口径统一，便于组合成多子图。

| 约定 | 说明 |
| --- | --- |
| 返回与注入 | 一律返回`(figure, axes)`，传入`ax`即画在该轴上，不新建figure |
| 不落盘、不调`show` | 出图函数只画，存图由调用方`savefig`决定，路径与格式不写进库 |
| 不长期改全局 | 字体按主题层逐文本挂`FontProperties`，不写`rcParams`；负号字形在绘制期间临时关掉U+2212替换，随即还原 |
| 主题参数 | `lang`、`style`、`fontsize`、`figsize`、`dpi`五个，缺省读主题层，函数参数优先 |
| 热力图数字 | 全部走`matrix_text_color`：先按色阶把数值映射成真实底色，再按亮度选黑白墨色。YlGnBu这类色阶的数值方向与亮度方向不一致，只按数值取亮度会读错 |
| 标注格式 | `annotate`开关逐格标数，`annotate_fmt`控制小数位，`annotate_fontsize`控制字号，`annotate_min_area`在填色图里跳过过小的格 |
| 尺寸 | 逐图可传`figsize`，缺省按图型；`dpi`缺省150，成图后再放大只会插值，要印刷级分辨率请在绘图时传`dpi=300` |
| 字号 | `scale`调全局倍率，`fontsize`调单图基准，两者相乘生效；要单独改某处文本时取出对象设置，不改库内默认 |
| 边距 | 需要外置标签的图在右侧预留空间，标签不越出坐标轴，`plot_perturb`、`plot_radar`、`plot_solution`均按此处理 |

## 模块覆盖范围

| 模块 | 内容 |
| --- | --- |
| `pylda.models` | `LdaModel`、`LdaState`、`LdaMulticore`、`LdaSeqModel`、`EnsembleLda`、`CoherenceModel`、四个回调、`LdaWorker`、`Dispatcher` |
| `pylda.corpora` | `Dictionary`、`MmCorpus`、`IndexedCorpus` |
| `pylda.topic_coherence` | 一致性管道的分段、概率估计、确认度量、聚合 |
| `pylda.matutils` / `utils` / `interfaces` | 稀疏矩阵与BoW互转、`dirichlet_expectation`、语料判定、`SaveLoad`、转换基类 |
| `pylda._matutils`、`corpora._mmreader` | 两个Cython扩展 |
| `pylda.vis` | pyLDAvis 3.4.1的内核加自实现canvas查看器，前端源码在`vis/js` |
| `pylda.umap` | umap-learn的精简移植，仅服务文档分布一图 |
| `pylda._style` | 静态图主题层，中英文案表与四套配色 |
| `pylda.geo` / `assess` / `construct` / `qca` / `pmc` | 地理分析、评价与融合、构念映射、模糊集比较、政策文本PMC指数 |

## 与上游实现的差异

1. 包名，`import gensim`改为`import pylda`
2. 除下列各条外，其余源文件在还原包名后与gensim逐字节一致，实现零改动
3. `topic_coherence/text_analysis.py`：`Word2Vec`由模块顶层导入改为`WordVectorsAccumulator.accumulate`内的延迟导入。理由是pylda不携带word2vec，而四条常用一致性路径都不经过该累加器
4. `topic_coherence/probability_estimation.py`：新增内部函数，按语料规模下调进程数。公开接口与数值不变
5. `models/ldamulticore.py`：worker进程池跨模型复用，新增模块级名字均以下划线开头，`update`的对外行为不变
6. 分布式对象前缀改为`pylda.lda_worker`与`pylda.lda_dispatcher`，两套包在同一机器上并行运行分布式时不会争用同名Pyro4对象
7. `utils`中的版本别名保持上游名称`gensim_version`，取值同`pylda.__version__`
8. 根包`__version__`与上游解耦，按本包节奏递增
9. 新增`pylda.vis`，把pyLDAvis 3.4.1的可视化模块整体纳入包内，另加一个不依赖d3的canvas查看器与六张补充视图。`pylda.vis.__version__`仍为`3.4.1`
10. 新增`pylda.umap`，源码取自umap-learn 0.5.7，10个模块的相对导入已改写，`_compat.py`用`inspect.signature`把`ensure_all_finite`转成`force_all_finite`，因此不依赖已安装的umap-learn版本
11. `models/coherencemodel.py`摘掉`c_w2v`这一支，它要词向量与`KeyedVectors`，本包只带LDA分支。`COHERENCE_MEASURES`、`SLIDING_WINDOW_BASED`、`SLIDING_WINDOW_SIZES`三张表各少一项，不支持的度量在入口处直接报`ValueError`
12. 新增`pylda.geo`、`pylda.assess`、`pylda.construct`、`pylda.qca`、`pylda.pmc`五个分析包，全部延迟导入，不影响`import pylda`的耗时
13. 新增`pylda._style`主题层，五个分析包的出图统一从它取语言、字体、字号、配色与分辨率；根包转出`set_theme`、`get_theme`、`reset_theme`、`theme`、`colors`与`STYLES`、`TEXTS`，均为新增入口，不改变任何既有函数的行为
14. 新增`pylda.perplexity`与`assess.perplexity`，把`log_perplexity`的每词对数似然下界换算为`exp(-bound)`。`LdaModel.log_perplexity`的日志与`PerplexityMetric`同步改用这一换算，`log_perplexity`返回值保持上游口径不变
15. 新增`pylda.predictive_perplexity`与`assess.predictive_perplexity`，由θ与β计算保留集预测困惑度，不含β先验项。`k_scan`改为默认划分20%保留集训练、在保留集上算预测困惑度，一致性在训练集上算；`pick_k`的拐点规则在困惑度整体上升时告警并退回一致性峰值。`perplexity`行为与口径不变
16. `pick_k`新增缺省规则`tradeoff`，以相对一致性损失与相对困惑度损失的加权和选K，缺省`perplexity_weight=0.25`，一致性权重为困惑度的四倍，没有硬阈值。`coherence`与`elbow`两条旧规则保留原行为

## 性能优化与实测

三处改动的共同前提是不改公开接口与数值，数据来自同一台机器。

| 场景 | 配置 | 改动前 | 改动后 |
| --- | --- | --- | --- |
| 一致性 | `processes=1` | 0.20s | 0.19s |
| 一致性 | `processes=4` | 3.73s | 0.19s |
| 一致性 | `processes=11` | 6.91s | 0.20s |
| 多核训练 | `workers=1` 每个模型 | 6.88至7.01s | 3.96至4.47s |
| 多核训练 | `workers=11` 每个模型 | 7.52至8.55s | 1.54至1.94s |
| 出图准备 | K=3、词表480、5942篇 | 2.27s | 0.02s |
| 出图准备 | K=20、词表20000、3000篇 | 2.11s | 1.06s |

- 一致性：c_v默认每进程起一个`multiprocessing.Process`，Windows上子进程重导入依赖约0.6秒，11个进程启动即6.7秒，而5942篇文本的统计本身只要0.2秒。现按token总量下调进程数，单进程约17万token每秒，阈值取每进程10万token，低于该值走串行累加。合并是整数计数相加，串行与并行逐位相同，三者c_v同为`0.39830723977457366`。K=2至K=20扫描由213秒降至149秒
- 多核训练：`LdaMulticore.update`原每次新建`Pool`，训练结束即销毁，每个worker重导入依赖要1至3秒。现改为模块级缓存，进程存活至解释器退出，只在首模型付冷启动。连续19个模型合计由约133秒降至27.8秒。`workers=1`与改动前逐位相同；`workers>1`时上游本身不可复现，新旧交叉差2.14e-03，仍在原版2.11e-03的波动内
- 出图准备：`_find_relevance`原用joblib为每个λ分片起进程，101个分片投入11个进程。现改为`np.argpartition`取前R个候选、`np.lexsort`定序的纯numpy实现，三个中间表与pyLDAvis 3.4.0逐值相等

### M步更新粒度

`LdaModel`每`update_every * chunksize`篇做一次M步，`LdaMulticore`固定`chunksize * workers`，300篇、chunksize=50、workers=11时分别为30次与5次。只调窗口能对齐步数，无法对齐结果：worker执行E步时用的是派发时刻的lambda，队列容量为`2 * workers`，父进程提前派发。两个内部开关`_MSTEP_CHUNKS`、`_MSTEP_SYNC`默认关闭，作为按需取舍的实验入口。

| 配置 | 窗口 | M步 | 耗时 | top10配对 | c_v |
| --- | --- | --- | --- | --- | --- |
| `LdaModel` | 100 | 200 | 1.00s | - | 0.5452 |
| w=11上游 | 1100 | 20 | 0.35s | 0.190 | 0.4957 |
| w=11只对齐窗口 | 100 | 200 | 0.31s | 0.220 | 0.5205 |
| w=11对齐加同步 | 100 | 200 | 1.26s | 0.670 | 0.5380 |

结论：步数可对齐，结果无法逐位对齐，同步换取收敛会抵消并行收益。需要逐位一致时只能用`LdaModel`本身。

## 测试与实验验证

```bash
python -m pytest test -q
```

`test`目录为移植自gensim的官方LDA测试，仅改导入路径，覆盖训练、推理、增量更新、序列化、多核与一致性；`test_api_compat.py`逐模块核对公开名字集合、签名、成员与基类，并确认导入pylda不加载gensim。新包另有`test_geo.py`、`test_assess.py`、`test_construct.py`、`test_qca.py`、`test_qca_coding.py`、`test_pmc.py`、`test_views.py`。

本机当前完整套件收集303项，近期实测`qca`、`test_qca_coding.py`、`pmc`与`test_api_compat.py`四组合计95项全部通过。全量像卡住是因为`ensemblelda`三条用例连续占约70秒、`multiprocessing`按逻辑核拉起子进程各自重导入依赖，`-q`期间无输出。想要更快的反馈可加：

```bash
$env:OMP_NUM_THREADS=4; $env:NUMBA_NUM_THREADS=4
python -m pytest test -q -p no:cacheprovider -k "not multiprocessing"
```

可视化回归含三项：图注不越界、导出图无底部残留、七页签截图人工复核；多K回归用5942篇语料训练五档模型，七页签乘五档全部通过。`pyproject.toml`的`testpaths`只收`test`，`umap/tests`不进入收集。基准脚本依赖本地语料，不随仓库分发。

## 版本兼容性

0.2.x各版之间保持源码级兼容，只增不改：旧代码不改一行即可在新版上运行。下面是拿0.2.14的cp38 wheel与当前版本逐模块比对的结论，比对覆盖全部公开模块的可调用对象、签名与默认值。

| 项目 | 结果 |
| --- | --- |
| 仅新版有的名字 | 7个，见下 |
| 仅旧版有的名字 | 0个 |
| 签名变化 | 31项，全部在参数表末尾追加可选参数，未调整已有参数的位置与名称 |

新增的7个名字都是可选入口，不调用不影响任何既有行为：`pylda.set_theme`、`pylda.get_theme`、`pylda.reset_theme`、`pylda.theme`、`pylda.colors`、`pylda.pmc.plot_surface3d`、`pylda.pmc.plot_radar`。31项签名变化是给既有出图函数加`lang`、`style`、`fontsize`、`figsize`、`dpi`、`labels`、`cmap`、`cbar_label`一类参数，位置参数调用、关键字调用、只传原有参数三种写法都不受影响。

默认值改变有四处，均只影响观感，不改变数值与形状：

| 函数 | 旧默认 | 新默认 | 影响 |
| --- | --- | --- | --- |
| `assess.plot_priority`、`plot_sentiment_hist`、`qca.plot_xy`、`qca.plot_solution` | `color='#3B6EA5'` | `color=None` | 取当前配色的第4个分类色，默认方案下仍是`#3B6EA5` |
| `assess.plot_topic_pie` | `title_fontsize=10.5` | `title_fontsize=None` | 按主题层基准字号派生，字略大 |
| `geo.plot_cube`、`plot_stack` | `z_label='时间'`、`ylabel='份额'` | `None` | 由文案表提供，中文默认仍为原字，切英文时自动成英文 |
| `assess.plot_kscan`、`plot_quadrant`、`plot_priority` | 分辨率取matplotlib默认100 | 150 | 同尺寸下像素数增至1.5倍，版面不变 |

需要逐像素复现旧图时，把`color`、`title_fontsize`、`dpi`显式传回旧值即可，无需降版本。`vis`层未变，`prepare`的`mds`默认值仍是`js_PCoA`函数对象，签名比对里显示的函数地址差异不构成变化。



## 典型失效模式

- 变量遮蔽：循环变量与测量变量同名，主题一多标签就重叠，循环变量单独命名
- 图注向上堆叠会侵入图形区，折行文本须自固定y值向下绘制，底部留白随行数变化
- 只缩放图例的半径或行高其中几项，导出提档后必然错位，应共用同一因子
- 半径与坐标须同源，窗口变宽时基准要存为`rBase`，否则只缩放一半
- 热力图字色不能只按数值取亮度，须先映射成真实底色再取墨色
- 坐标轴边界要给外置标签留空间，右侧端点、雷达轴标签、解项清单都会越界
- `.gitignore`含`*.js`，改前端源码须`git add -f`；页面内联JS，改完必须重新生成HTML；Windows多进程须有`__main__`保护

## 已知限制

- `workers`大于1时训练结果不可逐位复现，由上游多进程合并顺序决定；需要逐位一致时用`LdaModel`
- `pylda.umap`为精简移植，只保证`UMAP(n_neighbors=..., min_dist=..., random_state=...).fit_transform`路径可用，`transform`新样本、监督式降维与参数化UMAP未验证
- 星形、云朵、三角形在词数较少时轮廓不明显，需要明确轮廓时选圆形或方形
- 词云格子按`ceil(sqrt(K))`切分，K较大时每格仅十余词，要看细节应单独导出某主题
- 图例在屏幕上最多四行、导出最多五行，超出时尾部主题不在图例中，但画布上的气泡仍在
- 补充视图的框选与缩放只影响当前页签，切换页签不会复位
- 情感分布拟合只支持连续分布，离散分布显式拒绝；样本少于20条时结论只作参考
- 五个分析包的图都是静态matplotlib，交互与三维只在`geo`里提供
- `qca`的编码层只接受`binary`、`ordinal`、`count`三种原始量表，不把三种编码法加权合成为一个分数，也不替研究者决定采用哪套原始值。大模型编码需要调用者传入`backend`，包内不发网络请求也不保管凭据；证据未回验或多轮不稳的格子必须进入复核队列
- `qca`的词典法只做字面匹配，不处理否定、反讽与隐含语义；`calibrate_coded`遇到缺失保留NaN，进入真值表前要显式补值或删例，不能把缺格自动当零
- `pmc`的曲面要求九个一级变量、按列填充，八维或十维体系先用`plot_radar`或`plot_radar_compare`看形状，或按零方差规则删并后再进曲面；十维体系可把九个可视化维度传给`order`、全部维度传给`total_order`，让隐藏维度仍计入指数；曲面是描述性呈现，凹陷面积与体积都不作统计量
- `pmc`的词典法只做字面匹配，不做同义扩展与句法分析；LLM编码的结果未过证据回原文校验就不可用于报告
- `pmc`不自带模型调用，`llm_encode`需要调用者传入`backend`，包不保管凭据
- 静态图主题层的`dark`方案连画布底色一并换掉，`qca`与`geo`保留各自的轴样式，只换前景与配色；`transparent`键暂未接入出图路径

### 不包含

word2vec、fasttext、doc2vec、hdp、lsi、nmf、tfidf、bm25、atmodel、phrases、poincare、translation_matrix等非LDA模型；`parsing`、`similarities`、`downloads`；除`Dictionary`与`MmCorpus`之外的语料格式。

## 许可

LGPL-2.1-only，继承自gensim 4.4.0。各派生文件保留上游版权声明与许可证头，并按LGPL-2.1第5条添加修改说明。全文见`LICENSE`。

对使用者的实际含义：作为依赖引入不传染；修改本包本体并以二进制形式分发时，须以同一许可证开放对应源码；派生作品须保留同样的许可与版权声明。
