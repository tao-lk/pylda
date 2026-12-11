<h1 align="center">pylda</h1>

<p align="center">从gensim 4.4.0原样提取的LDA包，外加一套不依赖pyLDAvis和d3的可视化。</p>

<p align="center">
  <a href="https://github.com/tao-lk/pylda"><img src="https://img.shields.io/badge/python-3.8%20%7C%203.9%20%7C%203.10%20%7C%203.11%20%7C%203.12-3776ab" alt="Python"></a>
  <a href="https://github.com/tao-lk/pylda/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-LGPL--2.1--only-4c1" alt="License"></a>
  <a href="https://pypi.org/project/pylda-topic/"><img src="https://img.shields.io/pypi/v/pylda-topic?color=0073b7" alt="PyPI"></a>
</p>

除包名不同外，模块路径、类名、方法签名、参数默认值、属性、数值行为都与gensim一致，代码里把`gensim`换成`pylda`就能继续用。可视化部分单独成模块`pylda.vis`，`import pylda.vis`不会再去加载pyLDAvis。

包自身版本号由`pylda.__version__`给出，与上游4.4.0解耦，后续按本包节奏发版。`utils.gensim_version`为同值别名，名字沿用上游不做改动。

![主题气泡图](https://raw.githubusercontent.com/tao-lk/pylda/main/images/bubble.png)

5942篇文旅语料训练出的K=20主题气泡图。圆面积表示主题占比，右侧按词频排全部主题的高频词，底部图例给主题号与占比，λ滑杆控制词的两端偏好。

## 目录

- [能做什么](#能做什么)
- [仓库结构](#仓库结构)
- [安装](#安装)
- [快速开始](#快速开始)
- [可视化](#可视化)
- [携带范围](#携带范围)
- [与gensim的差异](#与gensim的差异)
- [性能优化](#性能优化)
- [M步粒度](#m步粒度)
- [验证](#验证)
- [踩过的坑](#踩过的坑)
- [已知限制](#已知限制)
- [许可](#许可)
- [发布](#发布)

## 能做什么

- 训练、推断、增量更新与多进程训练，接口与gensim完全一致
- c_v、u_mass、c_uci、c_npmi四条一致性，小语料不再为并行付出进程启动成本
- 连续扫K训练多个模型时，worker进程池跨模型复用，19个模型从133秒降到27.8秒
- 一份语料、任意K，出六张图：气泡图、主题相似度、主题聚类、文档分布、关键词共现、主题词云；再给各段模型，多一张主题演变
- 单文件HTML交付，脚本样式全内联，离线双击可开，不需要网络也不需要npm
- 导出2倍像素PNG，按主题批量导出词云，词表导出CSV
- 四套视觉风格、五套配色、中英双语、三档字号，出版与汇报两种场合都能直接用

## 仓库结构

仓库根就是包目录，`package_dir`把`pylda`映射到根，pip装好后`import pylda`命中的是根下的`__init__.py`。

```text
├── __init__.py              包入口，__version__
├── models/                  LdaModel、LdaMulticore、LdaSeqModel、EnsembleLda、CoherenceModel
├── corpora/                 Dictionary、MmCorpus、IndexedCorpus
├── topic_coherence/         一致性管道的分段、概率估计、确认度量、聚合
├── matutils.py              稀疏矩阵与BoW互转、dirichlet_expectation、logsumexp
├── utils.py                 语料判定、随机数、SaveLoad
├── interfaces.py            转换接口基类
├── _matutils.pyx            Cython扩展源码
├── _matutils_np1.c          按numpy 1.x预生成的C，供装不到numpy 2的解释器
├── vis/                     七页签查看器，前端源码在vis/js
├── umap/                    精简移植的umap-learn
├── skills/pylda/            随包分发的agent skill，import时同步到用户主目录
├── test/                    移植自gensim的测试
├── images/                  README效果图
├── setup.py                 构建入口，扩展与打包元数据
├── pyproject.toml           构建后端与pytest配置
├── LICENSE                  LGPL-2.1全文
└── README.md
```

## 安装

支持Python 3.8到3.12，`python_requires`声明`>=3.8`，classifiers逐个小版本标了。装完用`python -c "import pylda; print(pylda.__version__)"`确认版本，下面几种装法按环境挑一种。

PyPI上的项目名是`pylda-topic`，导入名仍是`pylda`。`pylda`这个键名在PyPI被判与已有项目过于相似，注册不下来，包内代码与`import`语句不受影响。

预编译包直接装：

```bash
pip install pylda-topic
pip install "pylda-topic[vis]"                             # 出图另需 pandas、scikit-learn、numba 等
uv add pylda-topic                                        # uv 读同一个 index
```

国内网络换源，腾讯云实测最快，阿里云备用：

```bash
pip install "pylda-topic[vis]" -i https://mirrors.cloud.tencent.com/pypi/simple
pip install "pylda-topic[vis]" -i https://mirrors.aliyun.com/pypi/simple
pip config set global.index-url https://mirrors.cloud.tencent.com/pypi/simple   # 长期换源
```

两个Cython扩展必须编译，否则`matutils`在导入时按上游逻辑抛`NO_CYTHON`。源码安装：

```bash
pip install --no-build-isolation .
```

Windows上这条命令要MSVC Build Tools，并且先把`cl.exe`所在环境注入当前进程：调`vcvarsall.bat x64`，把`set`的输出逐行写回环境变量，再把`VCToolsInstallDir\bin\Hostx64\x64`提到PATH最前，设`DISTUTILS_USE_SDK=1`与`MSSdk=1`。

### 两代numpy的wheel分工

扩展与numpy的ABI单向硬绑定，numpy 1.x编出来的扩展在numpy 2.x下导入直接报`numpy.core.multiarray failed to import`，反过来同样不行，所以一个wheel只能服务一代numpy。

| Python | 预编译wheel用 | 运行期要求 | 原因 |
| --- | --- | --- | --- |
| 3.8 | numpy 1.24 | numpy 1.x | numpy 2不支持3.8，天然只有1.x |
| 3.9到3.12 | numpy 2.x | numpy 2.x | numpy 2编译的扩展只能在2.x上跑 |

`install_requires`按解释器打了环境标记，3.9以上装包时numpy会被抬到2.x。必须留在numpy 1.x的，绕开依赖解析从源码现编：

```bash
pip install pylda-topic --no-deps --no-build-isolation
```

`--no-deps`连scipy与smart_open的检查一起跳过，装前自己确认这两项在。源码树本身兼容两代numpy：

| 本机numpy | 编译源 | 要不要Cython |
| --- | --- | --- |
| 2.x | `pylda/_matutils.pyx`、`pylda/corpora/_mmreader.pyx` | 要，构建时现场生成C |
| 1.x | `pylda/_matutils_np1.c`、`pylda/corpora/_mmreader_np1.c` | 不要，随包的分支直接编 |

原因是Cython在numpy 2下生成的C会直接调`PyDataType_ELSIZE`这类numpy 2才有的接口，numpy 1.x的头文件里没有，硬编会报一串隐式声明。包里另备一份按numpy 1.x生成的C，3.8、3.10、3.12这类装不到numpy 2的环境走这条分支，不必再装Cython。

这份`_np1.c`由Cython 3.1.6生成，文件头限定`Python 3.8+`，所以3.8也能编。Cython 3.3起生成物的下限抬到3.9，拿新Cython重生成会把3.8挡住，要重生成就挑3.1.x。

Windows上编译要MSVC Build Tools，并且`cl.exe`要在PATH最前：调`vcvarsall.bat x64`后把`set`的输出注入当前进程，再把`VCToolsInstallDir\bin\Hostx64\x64`提到PATH前，设`DISTUTILS_USE_SDK=1`与`MSSdk=1`。`setuptools`自己认不出新版本VS时会报`Microsoft Visual C++ 14.0 or greater is required`，缺的正是这套环境。MinGW也能编，但`--compiler=mingw32`在3.9上会因MSVC版本号识别失败抛`Unknown MS Compiler version 1929`，要编就绕开setuptools直接调gcc。

依赖分两层。核心是`numpy`、`scipy>=1.7.0`、`smart_open>=1.8.1`，numpy的版本下界按解释器分：3.8用`>=1.18.5,<2`，3.9以上用`>=2.0`，与wheel的编译方式对应。分布式模式另需`Pyro4`。`smart_open`是硬依赖，`pylda/utils.py`在模块顶层就`from smart_open import open`，缺它连`import pylda`都过不去。

出七页签另需`pandas`、`scikit-learn`、`jinja2`、`numba`、`pynndescent`、`tqdm`、`threadpoolctl`，走`pylda.vis.gensim_models`还要`funcy`。补充视图用包内自带的`pylda.umap`，不额外装umap-learn，但它底下仍然要`numba`与`pynndescent`：

```bash
pip install "pylda-topic[vis]" -i https://mirrors.cloud.tencent.com/pypi/simple
```

实测矩阵，同一份400篇语料、K=5、passes=2、`random_state=42`，五套解释器各编一次扩展：

| 解释器 | numpy | 训练 | c_v | 多核 | 七页签 |
| --- | --- | --- | --- | --- | --- |
| 3.8.10 | 1.24.4 | 通过 | 0.353996 | 通过 | 通过 |
| 3.9.13 | 2.0.2 | 通过 | 0.353996 | 通过 | 通过 |
| 3.10.11 | 1.26.4 | 通过 | 0.353996 | 通过 | 通过 |
| 3.11.9 | 2.2.6 | 通过 | 0.353996 | 通过 | 通过 |
| 3.12.3 | 1.26.0 | 通过 | 0.353996 | 通过 | 通过 |

c_v在numpy 1.24、1.26、2.0、2.2四代下逐位一致，跨版本没有数值漂移。七页签首次调用要等numba编译，约80到100秒，之后同一进程内不再等。

### 自带的agent skill

包里带一份`skills/pylda/SKILL.md`，写清了建模步骤、七个视图的调用、演变双口径怎么选和常见坑。`import pylda`时自动同步到用户主目录：

| 系统 | 落点 |
| --- | --- |
| Linux | `~/.agents/skills/pylda` |
| macOS | `~/.agents/skills/pylda` |
| Windows | `%USERPROFILE%\.agents\skills\pylda` |

同步按版本号判断，目录里的`.pylda-version`与`pylda.__version__`一致就不动，包升级后第一次import自动覆盖。写盘失败、目录只读、磁盘满都只跳过同步，不影响建模。不想要这份skill就把环境变量`PYLDA_NO_SKILL`设为任意非空值。

覆盖是逐文件复制，你在这个目录里自己加的附件不会被删掉，但同名的`SKILL.md`会被包里的版本盖掉。

## 快速开始

训练与一致性，写法与gensim一致：

```python
from pylda.corpora import Dictionary, MmCorpus
from pylda.models import LdaModel, LdaMulticore, CoherenceModel

texts = [['human', 'interface', 'computer'], ['survey', 'user', 'computer', 'system']]
dictionary = Dictionary(texts)
corpus = [dictionary.doc2bow(text) for text in texts]

model = LdaModel(corpus, num_topics=2, id2word=dictionary, passes=10, random_state=42)
print(model.print_topics(num_topics=2, num_words=5))
print(model[corpus[0]])
print(CoherenceModel(model=model, texts=texts, dictionary=dictionary,
                     coherence='c_v').get_coherence())
```

出图。`prepare`要的是五份分布，先从模型与语料里取出来。这一步与pyLDAvis的底层入口一致，把`gensim`换成`pylda`即可：

```python
import numpy as np
import pylda.vis
from pylda.corpora import Dictionary, MmCorpus
from pylda.models import LdaModel

model = LdaModel.load("output_pylda/lda_model")
corpus = list(MmCorpus("output_pylda/corpus_bow.mm"))
id2word = Dictionary.load("output_pylda/id2word.dict")

ttd = np.asarray(model.get_topics(), dtype=float)                     # 主题 × 词
dtd = np.array([[p for _, p in model.get_document_topics(d, minimum_probability=0.0)]
                for d in corpus], dtype=float)                        # 文档 × 主题
dtd = dtd / dtd.sum(axis=1, keepdims=True)
lengths = np.array([sum(c for _, c in d) for d in corpus], dtype=float)
vocab = [id2word[i] for i in range(len(id2word))]
tf = np.zeros(len(id2word))
for d in corpus:
    for i, c in d:
        tf[i] += c

data = pylda.vis.prepare(ttd, dtd, lengths, vocab, tf, R=30)
html = pylda.vis.prepared_data_to_html(data, viewer="plus", lang="zh",
                                       title="文旅事件主题图谱",
                                       subtitle="语料 5942 篇，K=3")
open("主题气泡图.html", "w", encoding="utf-8").write(html)
```

`pylda.vis.gensim_models.prepare(model, corpus, dictionary)`是等价的薄封装，直接从模型与语料抽上面五份分布再调`prepare`。它内部走`gensim.matutils`做语料转CSC，所以只在同时装了gensim的机器上可用；纯pylda环境请用上面的显式写法。

要多几张图，把同一批分布再交给`prepare_views`，语料和`id2word`给共现网络用，各段模型给演变图用：

```python
views = pylda.vis.prepare_views(ttd, dtd, vocab, tf, corpus=texts)
html = pylda.vis.prepared_data_to_html(data, lang="zh", views=views,
                                       title="文旅事件主题图谱", caption="语料与模型口径写在页脚")
```

`corpus`可以是分词后的词列表，也可以是BoW，后者需要同时给`id2word`。不传`views`时页面上没有页签，与旧版完全一样。

## 可视化

### 入口函数

`prepare`与pyLDAvis同名同义，多一个`n_jobs`参数保留但不再生效。

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `topic_term_dists` | 必填 | 主题 × 词的概率矩阵，取自`model.get_topics()` |
| `doc_topic_dists` | 必填 | 文档 × 主题的概率矩阵 |
| `doc_lengths` | 必填 | 每篇文档的词数 |
| `vocab` | 必填 | 词表，顺序与矩阵列对齐 |
| `term_frequency` | 必填 | 每个词在语料中的总频次 |
| `R` | 30 | 每个主题保留的候选词数 |
| `lambda_step` | 0.01 | λ的离散步长，决定预计算多少个分片 |
| `mds` | `js_PCoA` | 降维函数，也可换成任意接收距离矩阵的函数 |
| `sort_topics` | True | 按主题占比重排，主题号从`start_index`开始 |

`prepare_views`吃同一批分布，语料只给共现网络用：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `topic_term_dists` | 必填 | 与`prepare`同一份 |
| `doc_topic_dists` | 必填 | 与`prepare`同一份 |
| `vocab` | 必填 | 词表 |
| `term_frequency` | None | 不给就不画共现网络 |
| `corpus` | None | 分词后的词列表，或gensim的BoW |
| `id2word` | None | `corpus`是BoW时必填 |
| `flow_mode` | None | 不给就按`stage_models`自动选：有分段模型走`aligned`，否则走`single` |
| `stage_models` | None | 按时间顺序排好的各段模型，`aligned`模式必填 |
| `stage_corpora` | None | 与`stage_models`对应，用各段语料估主题占比 |
| `stage_shares` | None | 直接给各段占比，与`stage_corpora`二选一 |
| `stage_labels` | None | 各段名称，默认`第 1 段` |
| `match_threshold` | 0.35 | 余弦相似度低于此值不连边，视为消亡或新生 |
| `time_slices` | None | `single`模式下每篇文档的时间标签，不给就按顺序等分 |
| `n_slices` | 4 | `single`模式等分的段数 |
| `max_docs` | 4000 | 文档分布最多画多少篇，固定种子抽样 |
| `top_terms` | 40 | 共现网络的节点数 |
| `min_cooccur` | 6 | 共现次数低于此值的边不画 |
| `cloud_terms` | 60 | 每个主题的词云词数 |
| `random_state` | 42 | 抽样与布局的随机种子 |

`prepared_data_to_html`的参数：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `viewer` | `"plus"` | `"plus"`出自包含单文件，`"classic"`仍走原来的d3页面 |
| `title`、`subtitle`、`caption` | None | 标题、副标题、页脚图注的初始文案，页面上仍可改 |
| `lang` | `"zh"` | 初始语言，`"zh"`或`"en"` |
| `style` | None | 初始风格，`bubble`、`report`、`academic`、`dark` |
| `theme` | None | 初始配色，`vivid`、`muted`、`okabe`、`cool`、`warm` |
| `views` | None | `prepare_views`的产物，给了才出现页签 |
| `template_type` | `"general"` | 只在`viewer="classic"`时生效 |
| `visid` | 随机 | 容器id，不能含空格 |

### 页面结构

自上而下是标题区、工具栏、页签栏、主区、页脚。标题、副标题、页脚三处`contenteditable`，改完切语言也不会覆盖用户写的字。主区左边是画布，右边是词表；选中主题时词表换成该主题的高频词，未选中时是跨主题的λ相关度排序。词云页签会额外露出形状下拉框，其余页签下这个下拉框隐藏。

页面是单文件，`<style>`与`<script>`全部内联，`d3.v5.min.js`只在`viewer="classic"`时才被引用。20个主题首帧约130毫秒。

### 工具栏与快捷键

| 控件 | 作用 |
| --- | --- |
| ＋ / － | 以画布中心缩放，补充视图同样可用 |
| 复位 | 气泡页签回到适配视图并清掉拖动偏移，补充视图只清当前页签的缩放平移 |
| 框选 | 进入框选模式，拖出矩形后按[框选与缩放](#框选与缩放)的口径放大，一次即退出 |
| 导出PNG | 当前页签出图，词云页签按主题批量出图 |
| 导出CSV | 词表全量字段，`term, category, freq, total, logprob, loglift` |
| A+ | 字号在标准1、放大1.28、紧凑0.8之间循环，默认1.45 |
| 风格 / 配色 | 即时切换，不改数据也不重排 |
| 搜索词 | 过滤右栏词条，选中主题时只在该主题内过滤 |
| 语言按钮 | 中英切换，页签内固定文案统一走一处语言判定 |

鼠标：滚轮缩放，拖空白平移，拖单个气泡移动点位，悬停看占比与前五词，单击选中，双击聚焦，Esc取消选中并退出框选，Shift拖动直接拉框。点底部图例也能切换主题。

### λ口径

λ只改排序不改气泡位置与面积。选中主题时按`λ*logprob + (1-λ)*loglift`给该主题的词打分；未选主题时跨主题取每个词最偏的那个主题的提升度，左端用词频，这样λ=1得到「始祖鸟699」这类高频词，λ=0得到「爆炸、有钱人、始祖鸟」这类独特词。右栏标题会在「全部主题的高频词」与「全部主题的词」之间切换，滑杆贴底固定，词表再长也能随手调。拖动λ时右栏词表与气泡下方短标签同步重排。

条形长度与右侧数字同源，都按当前显示值归一化，不会出现数字更大而条形更短的矛盾。表格上方写明λ、每主题词数与数值口径，换参数后图本身就能复现。

### 框选与缩放

框选的目标就是用户拖出的矩形。矩形宽高比与画布不一致时，先把矩形在较短的一轴往两侧补到画布的宽高比，补完两个方向的倍数相同，于是画布被填满、选区不被裁、圆不会被拉成椭圆，代价只是较松那轴多看到一点周边。

圆心落在框里的气泡会连半径一起并进目标，选中的球不会被边框切掉半颗；框里一个气泡都没有时目标仍是矩形，照样按其内容放大。气泡半径、编号、短标签、色块一起同比放大，效果等同于对选中区域做一次resize。一次放大后自动退出框选，放大后滚轮继续在同一口径下推拉。

滚轮探索时气泡半径按`view.k`开根号增长，主题挤在一起时能把点位分开看而气泡不糊成一片。半径的基准在`fitView`里存成`rBase`，改窗口宽度时半径与坐标一起走同一个倍数，不会出现坐标变了半径没变的变形。

补充视图的框选用同一套口径，只是按`w / h`补比例，不涉及气泡半径。

### 视觉风格与配色

风格与配色从绘制代码里抽到`js/ldavis.styles.js`，注册在`window.LDV_STYLE_PLUGINS`，绘制只读这张表。

- 风格：`bubble`渐变气泡、`report`扁平色块加标签底色、`academic`空心圈加衬线字、`dark`深底亮球
- 配色：`vivid`鲜明、`muted`柔和、`okabe`色弱友好、`cool`冷色、`warm`暖色

换风格不动配色，换配色不动版式，导出PNG跟着当前风格走。要加一套风格就在表里补一条，不用碰绘制逻辑；整份替换掉这个文件也能用，只要仍然暴露`window.LDV_STYLE_PLUGINS`。预置写法是`prepared_data_to_html(data, style="academic", theme="okabe")`，生成后仍可切换。

### 导出

PNG按2倍像素合成，出图只保留标题、副标题和图形本身。图注与数据来源那几行只留在页面上，不进图，也不留它们的位置，画布底部那块留白从96像素收到26像素。补充视图里画布内那行口径同样不进导出，底部留白随之收紧。

- 气泡页签是左右双栏，左边气泡图带图例，右边是与侧栏同源、同排序、同λ条件的词条条形图，右栏宽度按导出字号放大到520像素
- 其余页签只出画布这一栏，不再拼右侧词表
- 导出字号在屏幕档位基础上再放大1.5倍，标题、副标题全部走`fontScale`；标题区高度按实际字号算，副标题不会压到图上
- 图例的色点半径、文字起点、块宽、行距共用一个缩放因子`Math.min(fontScale, 1.6)`，只缩放其中几项会让色点撑出块宽、占比数字骑到下一个主题上；屏幕最多四行，导出最多五行，K=20时二十个主题一个不少
- 词云按主题各出一张，`topic_<N>_wordcloud.png`，1400×980、2倍像素，正文区取正方形，图上只有标题与主题占比

### 图注与版式

图注统一先量后画。`capLines`按画布宽度折行，`capBox`给出整块高度，各视图把它算进底部留白再定绘图区，`drawCap`从给定y往下逐行画。早先的写法是把折好的行往上堆，主题一多图注就顶进图里；现在图例也改成先排完所有色块、量出行数，再倒推绘图区高度。`drawCap`还留了一道兜底：万一某个视图的留白算少了，整块图注上提，绝不越出画布。

气泡图的短标签按与气泡、与已放标签的碰撞做四向避让，下、上、右、左依次尝试，四个方向都放不下就跳过，宁可少标几个也不叠成一团。主题间距离过小、PCoA把坐标压成同一个点时，查看器会把主题按占比均分到一个小圆上并在`__ldv.degenerate`标记，避免画面上只剩一个圆。

### 补充视图

页签栏在工具栏下方，`prepare_views`给了数据才出现。七张图共用同一块canvas，右栏换成这张图的读法说明，λ滑杆与词表在该页签下收起。

![主题聚类](https://raw.githubusercontent.com/tao-lk/pylda/main/images/cluster.png)

主题聚类页，纵轴是归一化合并高度，横轴是聚类后的主题次序，叶子按主题配色。

演变图有两套口径，回答的问题不一样，都保留。`flow_mode`不传时自动判定：给了`stage_models`走`aligned`，没给走`single`，显式写`aligned`却没给分段模型会直接抛`ValueError`。

![主题演变](https://raw.githubusercontent.com/tao-lk/pylda/main/images/flow.png)

单模型分片：一个模型跑全语料，再按顺序或时间标签切片，柱内是各主题在该段的平均占比。主题身份由模型固定，带子只连同一个主题，没有生灭，适合看哪类话题在涨、哪类在退。

```python
views = prepare_views(ttd, dtd, vocab, tf, corpus=texts,
                      flow_mode="single", n_slices=4)
# 有真实时间标签就传 time_slices=labels，不用等分
```

![分阶段对齐](https://raw.githubusercontent.com/tao-lk/pylda/main/images/flow_aligned.png)

分阶段对齐：每段各训一个模型，主题号跨段没有意义，按主题高频词的余弦相似度重新配对。只有出边的主题在下段消亡，只有入边的是新生，虚线框标出这两类，一个主题连出两条是分裂，两条并进一条是合并。

```python
from pylda.models import LdaModel
from pylda.vis import prepare_views, topic_flow

# 每段各训一个，词表与超参保持一致，seed 固定住结果才可复现
models = [LdaModel(corpus=seg, num_topics=8, id2word=dct, random_state=42)
          for seg in stage_bows]
views = prepare_views(ttd, dtd, vocab, tf, corpus=texts,
                      stage_models=models, stage_corpora=stage_bows,
                      match_threshold=0.35)

# 只要对齐结果自己画，直接调这个，返回节点、匹配边与生灭清单
flow = topic_flow(models, stage_corpora=stage_bows)
print(flow["born"], flow["died"])
```

两套口径的分工：前者稳，分片训练的漂移不会变成假生灭，适合短时段、主题结构稳定的语料；后者能看到结构变化，但K、阈值、种子都会影响生灭结论，样本少时尤其要谨慎，换几个种子复核。同一份语料上，单模型可能一个生灭都没有，分阶段却报出若干个，这是方法差异，不是数据矛盾。

相似度只在前60个高频词上算。全词表上算会被长尾拉平，每个主题都有一万个小概率词，两两相似度挤在0.7以上，分不出是不是同一个主题。

| 页签 | 数据 | 画法 |
| --- | --- | --- |
| 气泡图 | `prepare`原有产物 | 主视图，交互不变 |
| 主题相似度 | 主题词分布两两的Jensen-Shannon距离 | 方阵热力图，行配色区分主题，格内写距离，越深越相似 |
| 主题聚类 | 同上的距离矩阵 | 平均连接层次聚类，`scipy.cluster.hierarchy`出树，叶子是主题号 |
| 文档分布 | 文档主题向量 | `pylda.umap`降到二维后散点，颜色为主题归属，透明度为置信度 |
| 主题演变 | 各段独立训练的模型 | 竖柱按段占比堆叠，相邻段按主题词分布匹配后画带，无匹配的标记为消亡或新生 |
| 关键词共现 | 语料共现计数 | 频次前40词做节点，同文档共现算边，Fruchterman-Reingold布局，颜色为主题偏向 |
| 主题词云 | 每个主题概率最高的60个词 | 一主题一格，字号按概率非线性映射，权重越大字越大越靠中心，形状可下拉切换 |

几处口径值得记下来：

- UMAP是包内的`pylda.umap`，邻域数按`max(2, min(15, 文档数 - 1))`收，`min_dist=0.12`，固定种子。文档很少时邻域上限跟着收，不会取到空邻居
- 文档分布默认最多画4000篇，随机抽样，抽样数与总数在图注里写明
- 演化图两种口径的带宽算法不同。`single`的带子固定连同一主题，宽度取相邻两片该主题占比的较小值，只有平行带，没有交叉；`aligned`先按相似度在两侧分配占比，再取较小的一份，一个主题能分叉到多个、多个也能汇入一个，所以会出现交叉斜带。两种都是每片占比先归一化到和为1，空段不会把高度压扁
- 共现网络在同一篇文档内每对词记一次，单篇最多取400个命中词，边权按最大权重归一化后作为线宽，噪声太多就调高`min_cooccur`
- 布局从圆周起步而不是随机撒点，纯随机初值在节点少、边稀疏时会有一半节点叠在中心；收尾按2%与98%分位裁剪再线性映射，避免个别飞点把其余节点压成一小坨
- 这些图与气泡共用工具栏里的风格、配色、字号档位与中英切换
- 缩放平移框选在各页签各存一份状态，`复位`只清当前页签

### 词云

词云的落位是自写的网格占位，不引第三方词云库。形状只决定词能不能落在这里，词本身永远水平排，中文竖排或斜排都读不了。

![主题词云](https://raw.githubusercontent.com/tao-lk/pylda/main/images/cloud.png)

K=12时一屏12格，格头写主题号与占比，字号按词在主题内的概率非线性映射，权重越大越靠中心。

- 七种形状：圆形、方形、圆角方、星形、心形、三角形、云朵，工具栏下拉切换。判定写成`inShape(name, u, v)`，`u`、`v`按格子归一化到`[-1, 1]`，同一套逻辑在格子大小不同时都成立
- 字号按词在主题内的概率取对数后映射，`minFs + (maxFs - minFs) * (1 - t) ** 1.25`，指数大于1是为了让头几个词拉开差距，权重分布尾巴很厚，线性映射会显得最大的词不够突出
- 字号按格子边长定，不乘界面档位：词云的字号本身在编码权重，跟着档位放大会把格子挤爆。`fnt`内部会乘`fontScale`，调用前先除回去
- 落位用4像素占位网格，形状外的格子先标占用，每放一个词把它覆盖的格子标上，候选点从中心按半径步长`max(2.5, 词高 * 0.55)`往外扫，角步长按周长算，外圈自动变密。矩形两两比较在中文短词上也够用，词一多就慢，网格一次能查一片
- 每个主题一格，格头写主题号与占比，格子按`ceil(sqrt(K))`切。格子小的时候按面积给词数封顶，约每1600平方像素放一个词、最少12个，字号下限同步抬高；否则60个词塞进186像素见方的格子里每个都只有八九像素，谁也读不出来

### 可视化自检

版式回归靠一组Playwright脚本驱动，缺Chromium时自动回落`channel="msedge"`。这些脚本依赖本地语料与截图产物，不随仓库分发，需要时照下面的用途自己搭：

- `make_vis_demo.py`出真实模型与合成分布两个演示页，`make_vis_ks.py 3 5 8 12 20`按不同K出页
- `verify_vis.py`采集控制台错误、渲染耗时与交互结果，`check_views.py`逐个点开七个页签截图
- `check_caps.py`读回图注与绘图区坐标查越界，`check_export_no_caption.py`查六个页签导出图底部残留
- `check_cloud_*`覆盖词云截图与分主题导出，`check_style*`与`check_lambda_rows.py`覆盖风格切换与λ拖动后的重排

## 携带范围

| 模块 / 目录 | 内容 |
| --- | --- |
| `pylda.models.ldamodel` | `LdaModel`、`LdaState`、`update_dir_prior` |
| `pylda.models.ldamulticore` | `LdaMulticore` |
| `pylda.models.lda_worker` | `LdaWorker`，分布式worker |
| `pylda.models.lda_dispatcher` | `Dispatcher`，分布式调度 |
| `pylda.models.ldaseqmodel` | `LdaSeqModel`，LDA序列模型 |
| `pylda.models.ensemblelda` | `EnsembleLda`，LDA模型集成 |
| `pylda.models.coherencemodel` | `CoherenceModel` |
| `pylda.models.callbacks` | `Callback`、`PerplexityMetric`、`CoherenceMetric`、`DiffMetric`、`ConvergenceVisualizer` |
| `pylda.topic_coherence` | 一致性管道的分段、概率估计、确认度量、聚合 |
| `pylda.corpora.dictionary` | `Dictionary` |
| `pylda.corpora.mmcorpus` | `MmCorpus` |
| `pylda.corpora.indexedcorpus` | `IndexedCorpus`，语料基类 |
| `pylda.matutils` | 稀疏矩阵与BoW互转、`dirichlet_expectation`、`logsumexp`等 |
| `pylda.utils` | 语料判定、随机数、`SaveLoad`等 |
| `pylda.interfaces` | 转换接口基类 |
| `pylda._matutils`、`pylda.corpora._mmreader` | 两个Cython扩展 |
| `pylda.vis` | pyLDAvis 3.4.1的可视化内核，加自写canvas查看器 |
| `pylda.vis.js` | 查看器前端源码，自写四份`ldavis.plus.js`、`ldavis.views.js`、`ldavis.styles.js`、`ldavis.plus.css`，另有pyLDAvis原版样式与d3副本 |
| `pylda.umap` | umap-learn的精简移植，只服务文档分布那一张图 |

## 与gensim的差异

1. 包名，`import gensim`改为`import pylda`。
2. 21个源文件在还原包名后与gensim逐字节一致，实现零改动。
3. `topic_coherence/text_analysis.py`：把`Word2Vec`从模块顶部导入改为`WordVectorsAccumulator.accumulate`内的延迟导入。原因是pylda不携带word2vec，而LDA常用的c_v、u_mass、c_uci、c_npmi四条一致性路径都不经过这个累加器。
4. `topic_coherence/probability_estimation.py`：新增内部函数按语料规模下调进程数，见[性能优化](#性能优化)。这是与上游唯一的性能实现差异，公开接口与数值都不变。
5. `models/ldamulticore.py`：worker进程池跨模型复用，新增的模块级名字全部以下划线开头，`update`的对外行为与数值不变。
6. 分布式对象前缀改为`pylda.lda_worker`与`pylda.lda_dispatcher`，与gensim的`gensim.lda_worker`区分开，同一台机器上两套包同时跑分布式时不会抢同名Pyro4对象。
7. `utils`里的版本别名保持上游名字`gensim_version`，不做改名，取值同`pylda.__version__`。
8. 根包`__version__`声明与上游版本解耦，按本包节奏递增。
9. 新增`pylda.vis`，把pyLDAvis 3.4.1的可视化模块整体搬进包内，导入路径改成相对导入，另加一个不依赖d3的canvas查看器与六张补充视图。`pylda.vis.__version__`仍是`3.4.1`，标的是它继承的内核版本。
10. 新增`pylda.umap`，源码取自umap-learn 0.5.7，10个模块的相对导入已改写，`_compat.py`用`inspect.signature`把sklearn 1.3不认的`ensure_all_finite`翻成`force_all_finite`，因此不依赖已装的umap-learn版本。

## 性能优化

### 一致性计算不再为小语料启动进程池

c_v的概率估计默认走`ParallelWordOccurrenceAccumulator`，它会为每个进程创建一个`multiprocessing.Process`。在Windows上每个子进程都要重新导入numpy、scipy与pylda，实测约0.6秒，因此11个进程光启动就要6.7秒，而5942篇短文本的统计本身只需0.2秒。

`probability_estimation._workers_worth_spawning`现在按token总量下调进程数：一个进程约能处理17万token每秒，扣除每个进程0.6秒启动成本，阈值取10万token每进程，低于该值就走单进程串行累加。合并结果是整数计数相加，串行与并行逐位相同，所以这项改动不影响任何数值。

实测同一份语料、同一个模型：

| 配置 | 改动前 | 改动后 |
| --- | --- | --- |
| `processes=1` | 0.20s | 0.19s |
| `processes=4` | 3.73s | 0.19s |
| `processes=11` | 6.91s | 0.20s |

三者的c_v完全相同，都是`0.39830723977457366`。完整跑一遍K=2到K=20的扫描，总耗时从213秒降到149秒，其中一致性部分从71秒降到7秒。语料规模超过阈值后自动恢复并行，行为与上游一致。

### 训练进程池跨模型复用

`LdaMulticore.update`原先每次调用都新建一个`Pool`，训练结束就`terminate`。Windows上一个worker要重新导入numpy、scipy与pylda，实测约1到3秒，跟机器空闲程度有关，所以扫K时这部分成本每个模型都要付一次。

现在worker进程在模块级缓存，按`workers`数量分组，进程首次创建后一直存活到解释器退出，`atexit`负责回收。训练新模型时不再重建进程，只把新模型通过队列投递一次重新绑定消息，worker换掉手里的模型并回报进程号，父进程按不同进程号计数确认绑定完成。绑定用弱引用判等身份，不用`id()`，因为对象回收后`id`会被复用。

三个保障：

1. 子进程就绪时主动回报`_READY`，父进程等待就绪的时间按进程数放宽，并且一旦发现某个进程已死亡就立刻放弃，不靠固定短超时猜。
2. 绑定失败或进程异常时回退到原来的私有`Pool`，行为与上游完全一致，只多打一条warning。
3. 公开接口不变：`worker_e_step`的签名与投递格式保持原样，新增的模块级名字全部以下划线开头，`test_api_compat.py`的公开名字集合比对仍然通过。

实测同一份语料、K=3、passes=8、chunksize=1000，逐个模型计时，第一个模型包含冷启动：

| 配置 | 改动前每个模型 | 改动后第一个模型 | 改动后后续模型 |
| --- | --- | --- | --- |
| `workers=1` | 6.88至7.01s | 7.33s | 3.96至4.47s |
| `workers=11` | 7.52至8.55s | 7.44s | 1.54至1.94s |

单个模型的用户不受影响，第一个模型的耗时与改动前持平。连续训练19个模型，`workers=11`合计从约133秒降到27.8秒，平均每个模型1.46秒。完整扫描K=2到K=20的端到端耗时从149秒降到48.2秒，其中训练30.7秒、困惑度10.4秒、c_v 7.2秒。

### 数值一致性

`workers=1`与改动前逐位相同，chunksize取1000、2000、10000三种，`expElogbeta`最大差都是0.0。

`workers`大于1时上游本身就不可逐位复现：多进程结果按到达顺序合并，浮点求和顺序每次不同。实测原版连跑五次，两两最大差2.11e-03；新版五次内部最大差1.47e-03，新旧交叉最大差2.14e-03，都落在原版自身的波动范围内，没有引入额外偏差。

### prepare去掉进程池

pyLDAvis的`_find_relevance`用joblib给每个lambda分片起进程，101个分片扔进11个进程，光进程池启动就占了大半时间。现在改成`_top_terms`纯numpy实现：每个lambda用`np.argpartition`取前R个候选，再用`np.lexsort`按相关度降序、同值按词id升序排定，按主题拼接后`np.unique`保首次出现去重。

| 数据 | 改动前 | 改动后 |
| --- | --- | --- |
| 真实模型，K=3、词表480、5942篇 | 2.27s | 0.02s |
| 合成分布，K=20、词表20000、3000篇 | 2.11s | 1.06s |

`topic_info`、`token_table`、`topic_coordinates`三个表与pyLDAvis 3.4.0逐值相等，逐一`DataFrame.equals`为True。合成数据剩下的1.06秒主要是`argpartition`本身，约0.37秒。

### 复现方式

训练与一致性两张表由本地两个基准脚本复现，每个配置重复三次取最小值，因为本机在其它进程抢占时会漂移一倍以上，单次测量不足为据。这两个脚本依赖本地语料，不随仓库分发。

进程池专项另有一组脚本本地保留：逐模型计时做新旧对照、用改动前存下的基准数组做逐位校验、采样多worker的浮点波动、单独诊断绑定与派发、扫worker数与chunksize的组合；稀疏性与稠密化、collapsed Gibbs对照、M步对齐各有独立用例。

## M步粒度

`LdaModel`每`update_every * chunksize`篇做一次M步，默认`update_every=1`；`LdaMulticore`写死`chunksize * workers`。300篇、chunksize=50、workers=11时，前者30次，后者只有5次，收敛路径自然不同。

原因有两层，第二层常被忽略：

1. 窗口大小差workers倍。
2. worker做E步用的是派发那一刻的lambda。作业队列容量是`2 * workers`，父进程会提前派发，所以即便把窗口调成和`LdaModel`一样，结果也不会一样。

`ldamulticore`里留了两个内部开关，默认都是关闭的，公开接口与上游数值都不动：

- `_MSTEP_CHUNKS`，窗口以chunksize为单位，设成1即与`LdaModel`步数相同
- `_MSTEP_SYNC`，一个窗口派完就等齐结果做完M步再派下一个，代价是打断流水线

2000篇、K=10、passes=10、chunksize=100，进程池预热后计时：

| 配置 | 窗口 | M步 | 耗时 | expElogbeta差 | top10配对 | c_v |
| --- | --- | --- | --- | --- | --- | --- |
| LdaModel | 100 | 200 | 1.00s | - | - | 0.5452 |
| w=11上游 | 1100 | 20 | 0.35s | 3.01e-03 | 0.190 | 0.4957 |
| w=11只对齐窗口 | 100 | 200 | 0.31s | 2.91e-03 | 0.220 | 0.5205 |
| w=11对齐加同步 | 100 | 200 | 1.26s | 9.57e-04 | 0.670 | 0.5380 |
| w=1对齐加同步 | 100 | 200 | 1.24s | 1.01e-03 | 0.590 | 0.5246 |

300篇、K=5、chunksize=50的小数据上，同步版把概率空间差从1.38e-03压到1.21e-04，top10配对从0.380升到0.900。

结论：步数可以对上，结果不能逐位对上。只改窗口几乎没用，必须同步才有明显收敛，而同步把并行收益吃掉了，耗时与串行`LdaModel`持平。要逐位一致只能用`LdaModel`本身。因此这两个开关默认关闭，作为按需取舍的实验入口。

## 验证

`test`目录下是移植自gensim的官方LDA测试，只改了导入路径：

- `test_ldamodel.py`，覆盖训练、推理、增量更新、序列化、多核、一致性、旧版本模型加载
- `test_ldaseqmodel.py`、`test_ensemblelda.py`、`test_lda_callback.py`

`test_api_compat.py`是接口比对测试，逐模块核对公开名字集合、每个名字的类型、函数与类的签名、类的成员与基类链条，并确认导入pylda全程不会加载gensim。

```bash
python -m pytest test -q
```

本机3.12加numpy 1.26的实测结果是60 passed、14 skipped。跳过分两类：一类是上游带的多核与平台条件用例，另一类是9个加载gensim历史模型的对照用例，`test_data`里的`.state`与`ensemblelda`参考模型是gensim序列化的，pickle里带gensim命名空间，本包没有gensim时反序列化不了。装一份可用的gensim后再跑，这批会自动恢复执行。

`pyproject.toml`里的`testpaths`只收`test`，`umap/tests`原样来自umap-learn，写的是`import umap`，默认不进入收集范围。

可视化的版式回归分三项：图注不越界不压图、导出图底部无残留文字、七个页签截图供人眼复核。多K回归用一份5942篇的语料现场训练五档模型再逐项检查，七页签乘五档全部通过。

## 踩过的坑

都是实际踩到才改的，记下来省得重犯。

- 变量遮蔽。气泡标签避让里同时用`m`表示放大倍数和循环下标，`var`提升让两者共用一个变量，第一个标签放完后行高按主题数算，主题一多标签就糊成一团。循环变量一律另起名
- 图注往上堆会顶进图里。折行后的文字必须从固定y往下画，并且让底部留白跟着行数走，写死常量迟早撞上
- 只缩放部分尺寸会造成错位。图例的圆点半径、文字起点、块宽、行高若只缩放其中几项，导出抬档后必然错位，要缩放就用同一个因子
- 半径与坐标要同源。缩放窗口时坐标走`view.unit`、半径现算，改宽度就只缩一半，把基准存成`rBase`才是对的
- 对象身份不能用`id()`判等。进程池里对象回收后`id`会被复用，绑定改用弱引用
- 进程池冷启动不能靠固定短超时猜，要让子进程回报就绪，父进程发现进程死亡立刻放弃
- `.gitignore`里有`*.js`，新增或改动前端源码要`git add -f`，否则改了不入库
- 页面内联JS，改完js必须重新生成HTML才生效，直接刷新旧页面看到的还是旧代码
- Windows多进程必须有`__main__`保护，临时脚本也不例外

## 已知限制

- `workers`大于1时训练结果不可逐位复现，这是上游多进程合并顺序决定的，要逐位一致请用`LdaModel`
- `pylda.umap`是精简移植，只保证`UMAP(n_neighbors=..., min_dist=..., random_state=...).fit_transform`这条路径可用，`transform`新样本、监督式降维、参数化UMAP未验证
- 星形、云朵、三角形在词少时轮廓不明显，词会填进凹口，需要明确轮廓时选圆形或方形
- 词云格子按`ceil(sqrt(K))`切，K很大时格子变小，按面积限词后每格只剩十来个词，要看细节请单独导出某主题
- 图例屏幕最多四行、导出最多五行，主题数多到排不下时尾部主题不显示在图例里，但画布上的气泡仍在
- 补充视图的框选与缩放只影响当前页签，切页签不复位

### 不包含

word2vec、fasttext、doc2vec、hdp、lsi、nmf、tfidf、bm25、atmodel、phrases、poincare、translation_matrix等非LDA模型；`parsing`、`similarities`、`downloads`；除`Dictionary`与`MmCorpus`之外的语料格式。

## 许可

LGPL-2.1-only，继承自gensim 4.4.0。各派生文件保留上游版权声明与许可证头，并按LGPL-2.1第5条加了修改说明。全文见`LICENSE`。

对使用者的实际含义：

- 作为库调用没有限制，闭源商用、SaaS、内部系统都可以直接用，不必公开自己的代码
- 分发本包本身或修改过的本包，需要以LGPL-2.1继续分发并提供对应源码
- 以静态链接或整体打包方式并入自己的程序时，要保证用户仍能替换本包部分的实现

派生的pyLDAvis、umap-learn、d3为BSD-3-Clause，与LGPL兼容，合并后整体按LGPL-2.1分发。`vis`下的页面骨架与查看器改写自pyLDAvis 3.4.x，`umap`目录改写自umap-learn 0.5.x并做了裁剪，`vis/js/d3.v5.min.js`为d3 v5的未修改副本。

## 发布

在包目录执行`python -m build --no-isolation`，两代numpy要分开构建：3.8用numpy 1.x，3.9到3.12用numpy 2.x，扩展的ABI只认编译它的那一代。上传前跑`twine check dist/*`，先发TestPyPI验证页面与安装，再发正式源，之后等各家镜像同步。发版前把`setup.py`的`version`与`__init__.py`的`__version__`改成同一个值，两处不一致会让安装后的版本报告对不上页面。PyPI上的项目名是`pylda-topic`，`pylda`被判与已有项目相似而注册不下来，导入名不受影响。
