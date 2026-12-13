<h1 align="center">pylda</h1>

<p align="center">自gensim 4.4.0原样提取的隐含狄利克雷分配实现，附一套不依赖pyLDAvis与d3的主题可视化组件。</p>

<p align="center">
  <a href="https://github.com/tao-lk/pylda"><img src="https://img.shields.io/badge/python-3.8%20%7C%203.9%20%7C%203.10%20%7C%203.11%20%7C%203.12-3776ab" alt="Python"></a>
  <a href="https://github.com/tao-lk/pylda/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-LGPL--2.1--only-4c1" alt="License"></a>
  <a href="https://pypi.org/project/pylda-topic/"><img src="https://img.shields.io/pypi/v/pylda-topic?label=pypi&amp;color=0073b7&amp;cacheSeconds=600" alt="PyPI"></a>
</p>

除包名外，模块路径、类名、方法签名、参数默认值、属性与数值行为均与gensim一致，既有代码仅需将`gensim`替换为`pylda`，其余部分无需改动。可视化部分独立为`pylda.vis`，`import pylda.vis`不再加载pyLDAvis。

包版本由`pylda.__version__`给出，与上游4.4.0解耦，按本包节奏递增，当前为0.2.10。`utils.gensim_version`为同值别名，名称沿用上游，不作改动。

![主题气泡图](https://raw.githubusercontent.com/tao-lk/pylda/main/images/bubble.png)

图1　5942篇文旅语料训练所得K=20主题气泡图。圆面积编码主题占比，右侧按词频排列全部主题的高频词，底部图例给出主题号与占比，λ滑杆控制词的两端偏好。

## 目录

- [功能范围](#功能范围)
- [包结构](#包结构)
- [安装](#安装)
- [使用示例](#使用示例)
- [可视化](#可视化)
- [地理分析](#地理分析)
- [评价与排序](#评价与排序)
- [构念映射](#构念映射)
- [模糊集比较](#模糊集比较)
- [模块覆盖范围](#模块覆盖范围)
- [与上游实现的差异](#与上游实现的差异)
- [性能优化与实测](#性能优化与实测)
- [M步更新粒度](#m步更新粒度)
- [实验验证](#实验验证)
- [典型失效模式与成因](#典型失效模式与成因)
- [已知限制](#已知限制)
- [许可](#许可)

## 功能范围

- 支持训练、推断、增量更新与多进程训练，接口与gensim保持一致
- 提供c_v、u_mass、c_uci、c_npmi四项主题一致性指标，小规模语料不再承担并行启动开销
- 连续扫描K值训练多个模型时，worker进程池跨模型复用，19个模型的合计耗时由133秒降至27.8秒
- 同一份语料可生成六张主题图：气泡图、主题相似度、层次聚类图、文档分布、关键词共现、主题词云；提供分段模型时另生成主题演变图
- 输出为单文件HTML，脚本与样式全部内联，可离线打开，无需网络与npm
- 支持2倍像素PNG导出、按主题批量导出词云、七张图各自导出自己的数据CSV
- 提供四套视觉风格、五套配色、中英双语与三档字号，可满足出版与汇报两类场景
- `assess`把主题分布与情感标签交叉成R、P、F三项指标，做加权排序、权重扰动与重要性绩效象限，并给出K值扫描曲线；情感层另有主题情感构成、卡方差异、极化度、时间演化与六张配套图
- `construct`用种子词典把主题映射到理论构念，输出文档级与案例级得分、覆盖率与映射质量诊断
- `qca`提供模糊集三锚点校准、必要性检验、真值表与复杂解、中间解、简约解三种布尔最小化，行为与R语言QCA包对齐

## 包结构

仓库根目录即包目录，`package_dir`将`pylda`映射至根，安装后`import pylda`命中的是根下的`__init__.py`。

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
├── geo/                     地理聚合、空间统计与出图，全部延迟导入
├── assess/                  主题评价、R/P/F加权、象限与权重扰动
├── construct/               主题到理论构念的映射与案例聚合
├── qca/                     模糊集校准、必要性、真值表与布尔最小化
├── _draw.py                 各包共用的绘图工具，按底色取墨色、逐格标数
├── paper/                   方法依据文献，不随wheel分发
├── umap/                    精简移植的umap-learn
├── skills/pylda/            随包分发的agent skill，import时同步到用户主目录
├── test/                    移植自gensim的测试
├── examples/                十二份端到端示例与配图，合成语料
├── images/                  README效果图
├── setup.py                 构建入口，扩展与打包元数据
├── pyproject.toml           构建后端与pytest配置
├── LICENSE                  LGPL-2.1全文
└── README.md
```

## 安装

支持Python 3.8至3.12，`python_requires`声明为`>=3.8`，classifiers按小版本逐个标注。安装完成后可用`python -c "import pylda; print(pylda.__version__)"`确认版本。

PyPI上的项目名为`pylda-topic`，导入名仍为`pylda`。`pylda`一名在PyPI被判与已有项目过于相似而无法注册，包内代码与`import`语句不受影响。

预编译包安装：

```bash
pip install pylda-topic
pip install "pylda-topic[vis]"                             # 可视化补充视图，另需pandas、scikit-learn、jinja2、numba等
pip install "pylda-topic[geo]"                             # 地理分析静态图，pandas、scikit-learn、shapely、matplotlib
pip install "pylda-topic[geo3d]"                           # 只补plotly，三维立方体用，须与geo同装
pip install "pylda-topic[geoall]"                          # geo与geo3d合并，一次装全
pip install "pylda-topic[analysis]"                        # 评价、构念映射与模糊集比较，pandas、scipy、matplotlib
pip install "pylda-topic[sentiment]"                       # 情感层词云，另含analysis档的全部依赖
uv add pylda-topic                                        # uv读取同一个index
```

地理分析按功能拆档，裸装`pylda`不会拉任何一个新依赖；`pylda.geo`的顶层不导入重依赖，缺包时在调用处给出带extras名的提示。`geo3d`只补plotly，单独安装不含geo那四项，要三维立方体就装`geoall`，或写成`"pylda-topic[geo,geo3d]"`。scipy在`install_requires`里，不属于任何extras，assess的秩相关检验、情感卡方与分布拟合、geo的Moran与Mann-Kendall都依赖它。`analysis`档另外装pandas与matplotlib，三个分析包的顶层只依赖pandas，matplotlib仅在出图时导入。`sentiment`档在`analysis`基础上多一个wordcloud，情感层的另外五张图不依赖它。

国内网络可更换索引，腾讯云在实测中速度最快，阿里云可作为备用：

```bash
pip install "pylda-topic[vis]" -i https://mirrors.cloud.tencent.com/pypi/simple
pip install "pylda-topic[vis]" -i https://mirrors.aliyun.com/pypi/simple
pip config set global.index-url https://mirrors.cloud.tencent.com/pypi/simple   # 长期换源
```

两个Cython扩展须先编译，否则`matutils`在导入阶段按上游逻辑抛出`NO_CYTHON`。源码安装命令为：

```bash
pip install --no-build-isolation .
```

在Windows上执行该命令需MSVC Build Tools，并须先将`cl.exe`所在环境注入当前进程：调用`vcvarsall.bat x64`，把`set`的输出逐行写回环境变量，再将`VCToolsInstallDir\bin\Hostx64\x64`置于PATH最前，并设置`DISTUTILS_USE_SDK=1`与`MSSdk=1`。

### 两代numpy的wheel分工

扩展与numpy的ABI为单向硬绑定：numpy 1.x编译的扩展在numpy 2.x下导入即报`numpy.core.multiarray failed to import`，反向亦然。因此单个wheel只能服务一代numpy。

| Python | 预编译wheel使用 | 运行期要求 | 依据 |
| --- | --- | --- | --- |
| 3.8 | numpy 1.24 | numpy 1.x | numpy 2不支持3.8，实际只有1.x可用 |
| 3.9至3.12 | numpy 2.x | numpy 2.x | numpy 2编译的扩展仅能在2.x上运行 |

`install_requires`按解释器写入环境标记，3.9以上安装时numpy被抬升至2.x。须保留numpy 1.x的环境应绕开依赖解析，由源码直接编译：

```bash
pip install pylda-topic --no-deps --no-build-isolation
```

`--no-deps`会连同scipy与smart_open的检查一并跳过，安装前应自行确认这两项已就位。源码树本身兼容两代numpy：

| 本机numpy | 编译源 | 是否需要Cython |
| --- | --- | --- |
| 2.x | `pylda/_matutils.pyx`、`pylda/corpora/_mmreader.pyx` | 需要，构建时现场生成C |
| 1.x | `pylda/_matutils_np1.c`、`pylda/corpora/_mmreader_np1.c` | 不需要，随包分支直接编译 |

原因在于Cython在numpy 2下生成的C会直接调用`PyDataType_ELSIZE`等仅numpy 2提供的接口，numpy 1.x头文件中并不存在，强行编译会报一系列隐式声明。包内另备一份按numpy 1.x生成的C，3.8、3.10、3.12等无法安装numpy 2的环境走该分支，无需再安装Cython。

该`_np1.c`由Cython 3.1.6生成，文件头限定`Python 3.8+`，故3.8亦可编译。Cython 3.3起生成物的下限抬升至3.9，以新版本重新生成将阻断3.8，如需重新生成应选用3.1.x。

Windows编译要求MSVC Build Tools，且`cl.exe`须位于PATH最前：调用`vcvarsall.bat x64`后将`set`的输出注入当前进程，再把`VCToolsInstallDir\bin\Hostx64\x64`提前，设置`DISTUTILS_USE_SDK=1`与`MSSdk=1`。`setuptools`在无法识别新版本VS时报`Microsoft Visual C++ 14.0 or greater is required`，所缺正是这套环境。MinGW亦可编译，但`--compiler=mingw32`在3.9上会因MSVC版本号识别失败抛出`Unknown MS Compiler version 1929`，如需使用须绕开setuptools直接调用gcc。

依赖分为两层。核心依赖为`numpy`、`scipy>=1.7.0`、`smart_open>=1.8.1`，numpy下界按解释器区分：3.8为`>=1.18.5,<2`，3.9以上为`>=2.0`，与wheel的编译方式对应。分布式模式另需`Pyro4`。`smart_open`为硬依赖，`pylda/utils.py`在模块顶层执行`from smart_open import open`，缺失时`import pylda`即失败。

生成七页签另需`pandas`、`scikit-learn`、`jinja2`、`numba`、`pynndescent`、`tqdm`、`threadpoolctl`，经`pylda.vis.gensim_models`调用时还需`funcy`。补充视图使用包内自带的`pylda.umap`，无需额外安装umap-learn，但其底层仍依赖`numba`与`pynndescent`：

```bash
pip install "pylda-topic[vis]" -i https://mirrors.cloud.tencent.com/pypi/simple
```

下表为实测矩阵，语料400篇，K=5，passes=2，`random_state=42`，五套解释器各自编译一次扩展：

| 解释器 | numpy | 训练 | c_v | 多核 | 七页签 |
| --- | --- | --- | --- | --- | --- |
| 3.8.10 | 1.24.4 | 通过 | 0.353996 | 通过 | 通过 |
| 3.9.13 | 2.0.2 | 通过 | 0.353996 | 通过 | 通过 |
| 3.10.11 | 1.26.4 | 通过 | 0.353996 | 通过 | 通过 |
| 3.11.9 | 2.2.6 | 通过 | 0.353996 | 通过 | 通过 |
| 3.12.3 | 1.26.0 | 通过 | 0.353996 | 通过 | 通过 |

c_v在numpy 1.24、1.26、2.0、2.2四代下逐位一致，跨版本未观察到数值漂移。七页签首次调用需等待numba编译，约80至100秒，此后同一进程内不再等待。

### 自带的agent skill

包内附带`skills/pylda/SKILL.md`，记录建模流程、七个视图的调用方式、演变双口径的选择依据与常见问题。`import pylda`时自动同步至用户主目录：

| 系统 | 落点 |
| --- | --- |
| Linux | `~/.agents/skills/pylda` |
| macOS | `~/.agents/skills/pylda` |
| Windows | `%USERPROFILE%\.agents\skills\pylda` |

同步以版本号为判据，目录中的`.pylda-version`与`pylda.__version__`一致则跳过，包升级后首次import自动覆盖。写盘失败、目录只读、磁盘写满等情况仅跳过同步，不影响建模。如需禁用，将环境变量`PYLDA_NO_SKILL`设为任意非空值。

覆盖采用逐文件复制，使用者在该目录内自行添加的附件不会被删除，但同名`SKILL.md`会被包内版本覆盖。

判据只有版本号，不看文件内容。改了`SKILL.md`却没有升版本时，已装过同版本号的机器不会覆盖，需要调`pylda._skill_install.install(pylda.__version__, force=True)`重写一次；维护本包时改文档与升版本要一起做。

## 使用示例

训练与一致性计算，写法与gensim一致：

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

可视化入口`prepare`接收五份分布，须先从模型与语料中提取。该接口与pyLDAvis的底层入口一致，将`gensim`替换为`pylda`即可：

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

`pylda.vis.gensim_models.prepare(model, corpus, dictionary)`为等价的薄封装，从模型与语料直接抽取上述五份分布后调用`prepare`。语料转CSC由包内`pylda.matutils`完成，不依赖gensim；`corpus`给词袋列表或CSC矩阵均可，`doc_topic_dist`给列表或稀疏矩阵时按行归一化后使用。

如需生成补充视图，将同一批分布交由`prepare_views`，语料与`id2word`供共现网络使用，分段模型供演变图使用：

```python
views = pylda.vis.prepare_views(ttd, dtd, vocab, tf, corpus=texts)
html = pylda.vis.prepared_data_to_html(data, lang="zh", views=views,
                                       title="文旅事件主题图谱", caption="语料与模型口径写在页脚")
```

`corpus`可以是分词后的词列表，也可以是BoW，后者须同时提供`id2word`。不传`views`时页面不出现页签栏，与旧版行为一致。

### 端到端示例

`examples/`下十二份notebook各自自带合成语料，按顺序执行即可复现全部结论与配图，图写在`examples/figs/`。

| 主题 | 文件 | 用到的模块 |
|---|---|---|
| 从切词到主题图谱 | `quickstart.ipynb` | `corpora`、`models`、`vis` |
| 城市功能区识别 | `01_城市功能区识别.ipynb` | `geo`聚类与格网填色 |
| 公众议题地域差异 | `02_公众议题地域差异.ipynb` | `geo`区县聚合与层次聚类 |
| 公众议题时空演化 | `03_公众议题时空演化.ipynb` | 分片重训、`geo`堆叠带与趋势检验 |
| 学术主题空间分布 | `04_学术主题空间分布.ipynb` | 分区建模、主题对齐、矩阵与气泡图 |
| 游客感知意象 | `05_游客感知意象.ipynb` | `geo`缓冲区、核密度与情感聚合 |
| 政策文本地理响应 | `06_政策文本地理响应.ipynb` | `geo`Moran与Gi*、多期面板 |
| 主题评价与改进优先级 | `07_主题评价与优先级.ipynb` | `assess`K扫描、R/P/F排序、象限 |
| 评论构念映射与案例画像 | `08_构念映射与案例画像.ipynb` | `construct`种子映射、案例聚合、雷达图 |
| 景区高绩效的组态路径 | `09_模糊集组态分析.ipynb` | `qca`校准、必要性、三种解 |
| 情感结构与主题演化 | `10_情感结构与演化.ipynb` | `assess`情感结构、卡方、演化与六图 |
| 指标融合稳健性 | `11_指标融合稳健性.ipynb` | `assess`归一化敏感性、融合基线、权重扰动、分布自动拟合 |
| BERTopic 结果接入 | `12_BERTopic结果接入.ipynb` | BERTopic 产物接`assess`、`qca`、`geo`四条链路 |

## 可视化

### 入口函数

`prepare`与pyLDAvis同名同义，多一个`n_jobs`参数，保留但不再生效。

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

`prepare_views`接收同一批分布，语料仅用于共现网络：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `topic_term_dists` | 必填 | 与`prepare`同一份 |
| `doc_topic_dists` | 必填 | 与`prepare`同一份 |
| `vocab` | 必填 | 词表 |
| `term_frequency` | None | 缺省时不绘制共现网络 |
| `corpus` | None | 分词后的词列表，或gensim的BoW |
| `id2word` | None | `corpus`为BoW时必填 |
| `flow_mode` | None | 缺省时按`stage_models`自动选择：提供分段模型走`aligned`，否则走`single` |
| `stage_models` | None | 按时间顺序排列的各段模型，`aligned`模式下必填 |
| `stage_corpora` | None | 与`stage_models`对应，用于估计各段主题占比 |
| `stage_shares` | None | 直接给出各段占比，与`stage_corpora`二选一 |
| `stage_labels` | None | 各段名称，默认`第 1 段` |
| `match_threshold` | 0.30 | 余弦相似度低于此值不连边，记为消亡或新生；同时要求不低于两侧最佳匹配的三成，滤掉顺手连上的噪声 |
| `time_slices` | None | `single`模式下每篇文档的时间标签，缺省时按顺序等分 |
| `n_slices` | 4 | `single`模式的等分段数 |
| `max_docs` | 4000 | 文档分布的最大绘制篇数，固定种子抽样 |
| `top_terms` | 40 | 共现网络的节点数 |
| `min_cooccur` | 6 | 共现次数低于此值的边不绘制 |
| `cloud_terms` | 60 | 每个主题的词云词数 |
| `docmap_theta` | `True` | 是否把抽样文档的主题矩阵写进页面，导出「文档×主题」那张表要用它；关掉页面更小，文档分布只能导坐标与主导主题 |
| `coherence` | None | 接`topic_coherence_scores`的返回值，给了就写进页面，气泡图导出的词表多一列该主题的一致性分数 |
| `random_state` | 42 | 抽样与布局的随机种子 |

`prepared_data_to_html`的参数：

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `viewer` | `"plus"` | `"plus"`输出自包含单文件，`"classic"`沿用原d3页面 |
| `title`、`subtitle`、`caption` | None | `title`只作浏览器标签标题，不覆盖图上标题；`subtitle`与`caption`是气泡图副标题与页脚图注的初始文案，页面上仍可修改 |
| `lang` | `"zh"` | 初始语言，取值`"zh"`或`"en"` |
| `style` | None | 初始风格，取值`bubble`、`report`、`academic`、`dark` |
| `theme` | None | 初始配色，取值`vivid`、`muted`、`okabe`、`cool`、`warm` |
| `views` | None | `prepare_views`的产物，提供后才出现页签 |
| `template_type` | `"general"` | 仅在`viewer="classic"`时生效 |
| `visid` | 随机 | 容器id，不可含空格 |

### 从模型直接出图

手工拼那五个矩阵容易出错，尤其是文档主题分布：`get_document_topics`在截断小概率时返回项不满主题数，按顺序取概率会把列错位。新增三个函数按主题编号回填，缺项补零，原有`prepare`与`prepared_data_to_html`的签名不变。

| 函数 | 返回 | 用途 |
| --- | --- | --- |
| `model_matrices(model, corpus, id2word=None)` | 五个矩阵的元组 | 只想拿数据，自己再调`prepare`或`prepare_views` |
| `prepare_model(model, corpus, id2word=None, R=30)` | `PreparedData` | 一步到位，其余参数透传给`prepare` |
| `render_model(model, corpus, id2word=None, R=30, viewer="plus", lang="zh", title=None, subtitle=None)` | HTML字符串 | 一步出单文件页面，其余参数透传给`prepared_data_to_html` |

```python
html = pylda.vis.render_model(model, corpus, R=30, lang="zh",
                              title="文旅事件主题图谱", subtitle="语料 5942 篇，K=3")
pylda.vis.save_html(pylda.vis.prepare_model(model, corpus), "topic_map.html")
```

`corpus`接受词袋列表或稀疏矩阵行，`id2word`缺省取`model.id2word`。空文档的文档主题整行为零，不会因为除零产生NaN。

### 页面结构

页面自上而下依次为标题区、工具栏、页签栏、主区与页脚。标题、副标题、页脚三处设置`contenteditable`，修改后切换语言不会覆盖用户输入。主区左侧为画布，右侧为词表；选中主题时词表切换为该主题的高频词，未选中时为跨主题的λ相关度排序。词云页签额外显示形状下拉框，其余页签下该控件隐藏。

页面为单文件，`<style>`与`<script>`全部内联，`d3.v5.min.js`仅在`viewer="classic"`时引用。20个主题的首帧渲染约130毫秒。

### 工具栏与快捷键

| 控件 | 作用 |
| --- | --- |
| ＋ / － | 以画布中心缩放，补充视图同样适用 |
| 复位 | 气泡页签回到适配视图并清除拖动偏移，补充视图仅清除当前页签的缩放与平移 |
| 框选 | 进入框选模式，拖出矩形后按[框选与缩放](#框选与缩放)的口径放大，操作一次即退出 |
| 导出PNG | 导出当前页签，词云页签按主题批量导出 |
| 导出CSV | 导出当前这张图自己的数据，七张表口径见[导出CSV](#导出csv) |
| A+ | 字号在标准1、放大1.28、紧凑0.8之间循环，默认1.45 |
| 风格 / 配色 | 即时切换，不改变数据，不触发重排 |
| 搜索词 | 过滤右栏词条，选中主题时仅在该主题内过滤 |
| 语言按钮 | 中英切换，页签内固定文案统一经同一处语言判定 |

鼠标操作：滚轮缩放，拖拽空白处平移，拖拽单个气泡移动点位，悬停显示占比与前五词，单击选中，双击聚焦，Esc取消选中并退出框选，按住Shift拖拽直接拉框。点击底部图例亦可切换主题。

### λ口径

λ仅改变排序，不改变气泡位置与面积。`logprob`存的是`ln φ`，`loglift`存的是`ln(φ/p(w))`。选中主题时按`λ*logprob + (1-λ)*loglift`打分，两项同处对数空间，λ=1得到主题内概率最高的一批词，λ=0得到独特性最高的一批词。未选主题时每个词取偏离最大的主题，按`λ*ln(语料频次) + (1-λ)*loglift`打分，右端按语料频次排序，左端按独特性排序。右栏标题固定为「全部主题的词」，选中主题时为「主题 N 的词」。滑杆贴底固定，词表较长时仍可随时调整。拖动λ时右栏词表与气泡下方短标签同步重排。

条形长度按relevance归一，与排序同源，不会出现上位短条压住下位长条；右侧数字另表该词在本主题内的概率，λ<1时数字小但条长是正常现象，表示这个词在主题内占比不高、相对其他主题更独特。全局视图给语料频次，取整显示，悬停可看两位小数，最多R词，跨主题去重后可能不足R。表格上方标注λ、取词上限与数值口径，参数变更后图形可自行复现。

### 框选与缩放

框选的目标即用户拖出的矩形。当矩形宽高比与画布不一致时，先在较短的一轴向两侧补齐至画布宽高比，补齐后两个方向的倍数相同，画布随之填满，选区不被裁切，圆不被拉成椭圆，代价是较宽松的一轴多显示少量周边内容。

圆心落在框内的气泡会连同半径一并计入目标，选中的球不会被边框切去半颗；框内无气泡时目标仍为矩形，同样按其内容放大。气泡半径、编号、短标签与色块按同一比例放大，效果等同于对选中区域执行一次resize。一次放大后自动退出框选，放大状态下滚轮继续在同一口径内推拉。

滚轮探索时气泡半径按`view.k`开方增长，主题密集时可将点位分开观察，气泡不至于重叠成片。半径基准在`fitView`中存为`rBase`，改变窗口宽度时半径与坐标按同一倍数变化，不会出现坐标已变而半径未变的形变。

补充视图的框选沿用同一口径，仅按`w / h`补齐比例，不涉及气泡半径。

### 视觉风格与配色

风格与配色自绘制代码中抽离至`js/ldavis.styles.js`，注册于`window.LDV_STYLE_PLUGINS`，绘制逻辑只读取该表。

- 风格：`bubble`渐变气泡、`report`扁平色块加标签底色、`academic`空心圈加衬线字、`dark`深底亮球
- 配色：`vivid`鲜明、`muted`柔和、`okabe`色弱友好、`cool`冷色、`warm`暖色

更换风格不影响配色，更换配色不影响版式，导出PNG随当前风格。新增风格只需在表中追加一条，无需改动绘制逻辑；整份替换该文件亦可使用，条件是仍暴露`window.LDV_STYLE_PLUGINS`。预置写法为`prepared_data_to_html(data, style="academic", theme="okabe")`，生成后仍可切换。

### 导出

PNG按2倍像素合成，导出的图形仅保留标题、副标题与图形本身。图注与数据来源等行只保留在页面上，不进入导出图，也不占其位置，画布底部留白由96像素收缩至26像素。补充视图内画布中的口径说明同样不进入导出，底部留白随之收紧。

- 气泡页签为左右双栏，左侧为带图例的气泡图，右侧为与侧栏同源、同排序、同λ条件的词条条形图，右栏宽度按导出字号放大至520像素
- 其余页签仅导出画布一栏，不拼接右侧词表
- 文件名取页面上当前这张图的标题，气泡图存成`主题气泡图.png`，聚类存成`层次聚类图.png`，七张图不再同名；标题含系统不允许的字符时替换为下划线
- 导出字号在屏幕档位基础上再放大1.5倍，标题与副标题均走`fontScale`；标题区高度按实际字号计算，副标题不会压覆图形
- 图例的色点半径、文字起点、块宽与行距共用一个缩放因子`Math.min(fontScale, 1.6)`，仅缩放部分项会导致色点溢出块宽、占比数字侵入下一个主题；屏幕最多四行，导出最多五行，K=20时二十个主题均不缺失
- 词云按主题各导出一张，命名`topic_<N>_wordcloud.png`，尺寸1400×980、2倍像素，正文区取正方形，图上标题写`主题 N 词云图`，副标是占比

### 导出CSV

导出CSV在每个页签都可用，点下去导的是当前这张图自己的数据，不再只导词表。文件名取页面上这张图的标题加视图名，如`主题气泡图_topic_terms.csv`、`层次聚类图_topic_cluster.csv`，标题含系统不允许的字符时替换为下划线。表头一律英文，值按RFC4180转义，含逗号、引号或换行的字段裹引号、引号翻倍。

| 页签 | 文件名后缀 | 列 | 口径 |
| --- | --- | --- | --- |
| 气泡图 | `topic_terms` | term, category, freq, total, prob, logprob, loglift | 只导各主题词表，不含全局占位行；`prob`是该词在主题内的概率，`logprob`是它的自然对数，`loglift`是提升度的自然对数；给了`coherence`时多一列`coherence_<度量>`，按主题取值 |
| 主题相似度 | `topic_similarity` | 首列主题号，其余K列同为1到K的主题号 | K行K列宽表，格值是1减JS散度，对角线恒为1；载荷里的距离是散度开方，可由`sqrt(1-sim)`还原。自然对数下散度上限为ln2，格值不低于约0.307 |
| 层次聚类图 | `topic_cluster` | step, left, right, distance, size, members | 一步一行的合并表，`distance`是原始平均连接距离不是归一化高度；叶子记`T<主题号>`，内部节点从主题数起编记`C<步数>`，可在scipy或R里重建同一棵树 |
| 文档分布 | `doc_topic` | doc_index, 每主题一列概率, dom_topic, confidence, x, y | 行数与图上的点一致，受`max_docs`抽样控制；`docmap_theta=False`时没有主题列，只导坐标与主导主题 |
| 主题演变 | `topic_flow` | slice_index, slice, topic_id, chain, share, top_terms | 长表，一行是某段的一个主题，透视即成「主题×时间段」；主题号跨段不通用，认同一条演化链看`chain` |
| 关键词共现 | `topic_cooccurrence` | subnet, source, target, npmi, cooccur, mix, cosine, cross_topic, source_freq, target_freq | 导下拉框当前选中的那一档，主题子网记`T<主题号>`，全局网记`global`；边里存的是节点下标，词名与频次已回填 |
| 主题词云 | `topic_words` | topic_id, rank, term, weight | 一行一个词，`weight`是该词在主题内的概率，`rank`从1起 |

气泡图那列一致性分数要在生成页面时算好，页面本身不跑Python：

```python
from pylda.vis import prepare_views, topic_coherence_scores

scores = topic_coherence_scores(model=lda, corpus=corpus, texts=texts,
                                dictionary=dictionary, coherence="c_v")
views = prepare_views(ttd, dtd, vocab, tf, corpus=texts, coherence=scores)
html = prepared_data_to_html(data, views=views)
```

分数只对同一语料、同一词典、同一`topn`可比，换语料或换K不要横向比。四个度量里`u_mass`最快但只吃corpus，`c_v`最常用但要分词文本。

### 图注与版式

图注统一采用先测量后绘制的方式。`capLines`按画布宽度折行，`capBox`给出整块高度，各视图将其计入底部留白后再确定绘图区，`drawCap`自给定y值向下逐行绘制。早期实现将折行后的文本向上堆叠，主题增多时图注即侵入图形区域；图例亦改为先排布全部色块、测量行数，再倒推绘图区高度。`drawCap`保留一道兜底：若某视图的留白计算不足，整块图注上提，不越出画布。

气泡图的短标签以与气泡、与已放置标签的碰撞为约束做四向避让，依次尝试下、上、右、左，四个方向均不可行则跳过，宁可减少标注也不允许重叠。当主题间距离过小、PCoA将坐标压缩至同一点时，查看器将主题按占比均分至一个小圆并在`__ldv.degenerate`标记，避免画面仅剩一个圆。

### 补充视图

页签栏位于工具栏下方，仅在`prepare_views`提供数据时出现。七张图共用同一块canvas，右栏切换为该图的读法说明，λ滑杆与词表在该页签下收起。

![层次聚类图](https://raw.githubusercontent.com/tao-lk/pylda/main/images/cluster.png)

图2　层次聚类图页。每个主题一行，标签为主题号加该主题前两词；横轴为归一化合并高度，轴起点按可见下界截断并在图注写明，越靠右并合越晚。

演变图存在两套口径，回答的问题不同，画的图型也不同，均予保留。`flow_mode`缺省时自动判定：提供`stage_models`走`aligned`，未提供走`single`；显式指定`aligned`而未提供分段模型时抛出`ValueError`。

![主题演变](https://raw.githubusercontent.com/tao-lk/pylda/main/images/flow.png)

图3　单模型口径的色带河流。一个模型在全语料上训练，再按顺序或时间标签切片。横轴为切片，色带宽度是该主题在该段的平均占比，各段宽度之和恒为1，因此一条色带变宽必然挤压其余。边界用单调三次插值平滑，累计边界单调不减，插值后不会交叉。主题身份由模型固定，只有强弱迁移，不产生消亡与新生。

**图型与口径的对应关系**：主题身份唯一时画河流，读者沿横轴读份额；主题身份跨段不唯一时画桑基，读者沿边读谱系。给单模型口径画桑基会退化为一束平行带，信息密度低；给分阶段口径画河流则须先强行对齐成统一编号，新生与消亡会被压平。

```python
views = prepare_views(ttd, dtd, vocab, tf, corpus=texts,
                      flow_mode="single", n_slices=4)
# 有真实时间标签时传time_slices=labels，无需等分
```

![分阶段对齐](https://raw.githubusercontent.com/tao-lk/pylda/main/images/flow_aligned.png)

图4　分阶段对齐的桑基图。每段各训练一个模型，主题号跨段不具备对应关系，按主题高频词的余弦相似度重新配对。节点是阶段与主题的组合，柱内标占比，柱外标该主题前两词；边是匹配关系，带宽按源节点归一，一个主题的出边合计等于它的占比，柱子由此被流带占满。无入边的主题为本段新生，无出边的到此消亡，两类以虚线框标出；一个主题连出两条为分裂，两条并入一条为合并。

```python
from pylda.models import LdaModel
from pylda.vis import prepare_views, topic_flow

# 每段各训一个，词表与超参保持一致，固定seed以保证可复现
models = [LdaModel(corpus=seg, num_topics=8, id2word=dct, random_state=42)
          for seg in stage_bows]
views = prepare_views(ttd, dtd, vocab, tf, corpus=texts,
                      stage_models=models, stage_corpora=stage_bows,
                      match_threshold=0.30)

# 仅需对齐结果时直接调用，返回节点、匹配边与生灭清单
flow = topic_flow(models, stage_corpora=stage_bows)
print(flow["born"], flow["died"])
```

两套口径的分工如下：前者稳定，分片训练的漂移不会转化为虚假生灭，适用于时段较短、主题结构稳定的语料；后者可反映结构变化，但K、阈值与随机种子均会影响生灭结论，样本量小时尤应谨慎，建议更换若干种子复核。同一份语料上，单模型可能无任何生灭，分阶段对齐却报告若干，属方法差异而非数据矛盾。

相似度矩阵与聚类用完整词表上的 Jensen-Shannon 散度。散度对概率分布定义、对称且有界在 0 到 1，长尾不会像余弦那样把两两差异抹平。跨阶段对齐是另一套口径：两个模型的词表不同，只能各取概率最高的 60 词映射到并集后再比余弦。

| 页签 | 数据 | 画法 |
| --- | --- | --- |
| 气泡图 | `prepare`原有产物 | 主视图，交互不变 |
| 主题相似度 | 主题词分布两两的Jensen-Shannon散度 | 方阵热力图，行配色区分主题，格内标`1`减散度，对角线恒为`1`，越深越相似 |
| 层次聚类图 | 同上的距离矩阵 | 平均连接层次聚类，`scipy.cluster.hierarchy`生成树，叶子为主题号 |
| 文档分布 | 文档主题向量 | 经`pylda.umap`降至二维后散点，颜色编码主题归属，透明度编码置信度 |
| 主题演变 | 单模型分片，或各段独立训练的模型 | `single`画连续色带河流；`aligned`画桑基，节点按阶段分列、匹配边连接，无匹配者标为消亡或新生 |
| 关键词共现 | 语料共现计数与PPMI词向量 | 全局档按频次与排他度混合选40词，同文档共现为边，边权融合NPMI与语义余弦，Fruchterman-Reingold布局，颜色编码主题偏向 |
| 主题词云 | 每个主题最多60个候选词，屏上再按面积与排版截断 | 一主题一格，字号按概率非线性映射，权重越大字越大且越靠中心，形状可下拉切换 |

若干口径说明：

- UMAP为包内的`pylda.umap`，邻域数按`max(2, min(15, 文档数 - 1))`收敛，`min_dist=0.12`，固定种子。文档极少时邻域上限随之下降，不会取到空邻居
- 文档分布默认最多绘制4000篇，随机抽样，抽样数与总数在图注中标明
- 演变图两种口径的带宽含义不同。`single`不画边，色带宽度直接取该主题在该片的平均占比，横轴连续，边界按单调三次插值平滑；`aligned`的带宽按源节点归一，一个主题的出边合计等于它的占比，柱子因此被流带占满，一个主题可分叉至多个，多个亦可汇入一个，因而出现交叉斜带。两者均先将每片占比归一化至和为1，空段不会压扁高度
- 共现网络在同一篇文档内为每对词记一次，单篇最多取400个命中词，边权是NPMI与词向量余弦的融合值，线宽取融合值而非共现次数，噪声偏多时应调高`min_cooccur`
- 布局由圆周起步而非随机撒点，纯随机初值在节点少、边稀疏时常使半数节点叠于中心；收尾按2%与98%分位裁剪后线性映射，避免个别离群点将其余节点压缩至局部
- 上述图形与气泡图共用工具栏中的风格、配色、字号档位与中英切换
- 缩放、平移与框选在各页签分别保存状态，`复位`仅清除当前页签

### 词云

词云落位由自实现的网格占位完成，不引入第三方词云库。形状仅决定词能否落在该处，词本身始终水平排列，中文竖排或斜排均不具可读性。

![主题词云](https://raw.githubusercontent.com/tao-lk/pylda/main/images/cloud.png)

图5　K=12时一屏12格，格头标注主题号与占比，字号按词在主题内的概率非线性映射，权重越大越靠中心。

- 七种形状：圆形、方形、圆角方、星形、心形、三角形、云朵，经工具栏下拉切换。判定函数记为`inShape(name, u, v)`，`u`、`v`按格子归一化至`[-1, 1]`，同一套逻辑在格子尺寸不同时均成立
- 字号按词在主题内的概率取对数后映射，公式为`minFs + (maxFs - minFs) * (1 - t) ** 1.25`。指数大于1用于拉开前几个词的差距，权重分布尾部较厚，线性映射会使最大词不够突出
- 字号由格子边长决定，不乘界面档位：词云字号本身在编码权重，随档位放大会溢出格子。`fnt`内部会乘`fontScale`，调用前须先除回
- 落位使用4像素占位网格，形状外的格子先标记占用，每放置一个词即标记其覆盖的格子，候选点自中心按半径步长`max(2.5, 词高 * 0.55)`向外扫描，角步长按周长计算，外圈自动加密。矩形两两比较在中文短词上已足够，词数增多时效率下降，网格可一次查询一片
- 每个主题一格，格头标注主题号与占比，格子按`ceil(sqrt(K))`切分。格子较小时按画布面积与最小字号共同限词，约每1600平方像素一个词、最少12个，字号下限同步抬高；实测按面积算出的上限常高于实际绘制数，碰撞占位与形状裁切会再压掉一批。否则60个词置于186像素见方的格子中，每个字仅八九像素，不可辨读

### 可视化自检

版式回归由一组Playwright脚本驱动，缺少Chromium时自动回落至`channel="msedge"`。这些脚本依赖本地语料与截图产物，不随仓库分发，需要时可参照下列用途自行搭建：

- `make_vis_demo.py`生成真实模型与合成分布两个演示页，`make_vis_ks.py 3 5 8 12 20`按不同K生成页面
- `verify_vis.py`采集控制台错误、渲染耗时与交互结果，`check_views.py`逐个打开七个页签并截图
- `check_caps.py`读回图注与绘图区坐标检查越界，`check_export_no_caption.py`检查六个页签导出图底部残留
- `check_cloud_*`覆盖词云截图与分主题导出，`check_style*`与`check_lambda_rows.py`覆盖风格切换与λ拖动后的重排

## 地理分析

`pylda.geo`把文档级的主题分布落到空间单元，再做空间统计与出图。它只消费已有对象：主题分布来自`LdaModel`或`vis`的中间结果，坐标与情感由调用方提供。本包不做分词、不做情感推断，也不改`models`与`vis`的任何接口。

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

`unit_table`的输出以`unit_id`为索引，主题列给均值，情感列给均值与正负占比，`n`为样本量。没有样本的单元保留空值而不是填0，因为后续的Moran与核密度会把0当成真实低值；剔除的无归属文档数量记在`attrs['dropped']`。

### 公开函数

| 组 | 函数 |
| --- | --- |
| 单元化 | `assign_units`、`grid_units`、`buffer_units`、`unit_centroids` |
| 聚合 | `unit_table`、`topic_shares` |
| 主题编号对齐 | `topic_vectors`、`align_topics`、`match_topics`、`similarity` |
| 空间统计 | `weights_knn`、`weights_radius`、`row_standardize`、`morans_i`、`getis_ord_gi`、`kde_grid` |
| 聚类 | `cluster_topics`、`cluster_spatiotemporal` |
| 时序 | `mann_kendall`、`emerging_hotspot` |
| 出图 | `plot_choropleth`、`plot_labels`、`plot_matrix`、`plot_stack`、`plot_kde`、`plot_hotspot`、`plot_panels`、`plot_series`、`plot_sankey`、`plot_cube`、`classify_hotspot`、`use_chinese_font` |
| 读写 | `read_units`、`fetch_units`、`cache_dir`、`unit_digest`、`to_geojson` |
| 与现有对象对接 | `topics_from_model`、`topics_from_prepared` |

`unit_table`给组内均值，主题列加起来不一定是一，适合空间统计；`topic_shares`给份额，每行归一到一，还接`mapping`把跨期主题列重排到同一套编号，适合堆叠带与构成对比。

### 数值口径

- 全局Moran's I按`I = n / S0 * z'Wz / z'z`计算，期望值`-1 / (n-1)`，方差含`S1`、`S2`两项，可给解析p值与置换p值。权重未行标准化时按原矩阵算，需要时显式调用`row_standardize`
- `getis_ord_gi`是Gi*，含当前单元自身，权重对角不足1时补到1。解析方差按Ord与Getis的形式，`permutations`大于0时另给经验p值
- `kde_grid`的`cell_size`与输入坐标同单位，经纬度即度，内部按111320米每度换算；`bandwidth_m`始终按米。返回的`density`单位为点每平方公里
- `emerging_hotspot`默认只比首末两期，`mode='all'`时要求全期显著才算持续热点，中途转出不显著即判为衰减
- `cluster_spatiotemporal`把坐标保持米制，主题向量标准化后按`topic_scale`折成米，所以`eps`是可解释的距离而非标准差单位

### 出图

静态图一律走matplotlib，返回`fig`与`ax`，可注入已有Axes；不调`show`，也不改全局`rcParams`。行政区带飞地或湖泊时按外环正向、内环反向拼Path，不会整块填死。

交互与三维走plotly的`choropleth`与`scatter_3d`，不碰mapbox底图，因此不需要token；巨大网格或需要旋转查看时用`plot_cube`，没有plotly则回退matplotlib的3D散点。

中文字体不在导入时改全局设置，需要时显式调用`geo.use_chinese_font()`，它只把可用中文字体放到`sans-serif`首位并关掉负号字形替换。

### 边界数据

边界文件不随包分发。包内只负责读取与校验，数据由使用者自备，来源、精度与许可见`geo/DATA_SOURCES.md`。原因有三：中国行政边界的公开使用涉及审图合规，商业数据源多数禁止再分发，PyPI单文件上限也放不下全国县级数据。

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

`theta`是文档主题分布，`polarity`是每文档的情感极性，取值1表示正向、-1表示负向、0表示中性。情感来源不设限，词典分、预训练概率、星级换算都可以，先用`polarity_from_score`把0到1的概率转成极性。

情感标签还能喂进连续分数，此时先拿`assess.sentiment_profile`把每主题的构成算出来，再叠检验与演化：

```python
prof = assess.sentiment_profile(theta, polarity, topic_names=names)
test = assess.sentiment_test(prof)
trend = assess.sentiment_trend(theta, polarity, dates, topic_names=names, freq='Q')

assess.plot_sentiment_cloud(texts_tokens, polarity)
assess.plot_topic_pie(prof)
assess.plot_sentiment_diff(prof, test=test)
assess.plot_sentiment_trend(trend)
```

### 公开函数

| 环节 | 函数 |
|---|---|
| K寻优 | `k_scan`、`pick_k` |
| 主题与情感交叉 | `sentiment_cross`、`polarity_from_score`、`polarity_profile` |
| 情感结构 | `polarization`、`sentiment_profile`、`sentiment_test`、`sentiment_trend` |
| 象限 | `quadrant`、`ipa` |
| 三维指标与排序 | `rf_table`、`weighted_score`、`weight_perturb`、`classify` |
| 融合诊断与基线 | `indicator_diagnostics`、`normalization_sensitivity`、`fusion_baseline`、`entropy_weights`、`critic_weights`、`fit_sentiment_dist` |
| 出图 | `plot_kscan`、`plot_quadrant`、`plot_priority` |
| 情感出图 | `plot_sentiment_cloud`、`plot_sentiment_hist`、`plot_topic_pie`、`plot_sentiment_diff`、`plot_sentiment_trend`、`plot_polarization` |
| 融合出图 | `plot_fusion`、`plot_perturb` |

### 数值口径

- 困惑度取`log_perplexity`的负指数。它衡量的是每词似然下界，换语料或换词典后绝对值不可比，只能在同一批语料内比较
- `R`为负面数比正面数，正负失衡的尖锐度。`P`为负面占比，`F`为主题文档占比。`R`是本库组合出来的指标，依据是负面偏差与服务失败研究，不是现成量表
- `weighted_score`的min-max只在参与排序的主题之间做，加进新主题后旧分数不可直接沿用
- `weight_perturb`在满足`w1 > w2 > w3`的权重网格上等距抽n组，网格是确定性的，同一输入必得同一组权重。Spearman只说明排序对权重不敏感，不说明指标有效
- 不提供KANO。标准KANO靠正反向两道题交叉判定，用单条评论的星级分箱测出来的是满意度分布，套上Better与Worse公式会被误读成属性分类

### 融合前提的诊断

加权把`R`、`P`、`F`合成一个综合分，隐含四个前提：指标方向一致、无量纲化不改变结论、指标之间可互相补偿、指标间冗余可控。这四条都要查，权重扰动只覆盖其中一部分。

- `indicator_diagnostics`给出Pearson与Spearman相关阵、VIF、条件数、综合分的标准差与变异系数。两指标相关系数超过0.9、VIF超过10、变异系数低于0.1这三条都在返回的`notes`里点名
- 条件数按列z标准化后算。不标准化时量纲主导结果，随便一组指标都能算出上万，那个数没有意义
- `normalization_sensitivity`逐种归一化重算排序。min-max、z-score、除以最大值、除以和都是逐指标的仿射变换，同一种方法用于全部指标时排序恒等，τ=1是恒等式而非稳健性证据；只有rank、向量归一与对数压缩这类非线性缩放会动排序
- `fusion_baseline`把等权、TOPSIS、几何平均、熵权、CRITIC与单指标各算一遍，两两比Kendall。熵权与CRITIC自带权重，也可单独调用`entropy_weights`、`critic_weights`
- `weight_perturb`的`scheme`可取`grid`、`dirichlet`、`interval`、`loo`、`all`。`loo`逐个删指标并把权重按份额分给其余，删掉之后`w1 > w2 > w3`本身失效，此时只查非负不查顺序约束
- 扰动结果里的`report`含Kendall均值与5分位、Top-k重合率均值与最低、对子反转率均值与最高、区分度最低比值。报告要分两句写：前提哪几条不满足，以及在满足的那部分上排序稳不稳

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
- 映射是仿射变换，不改变分布形状，拟合结果、KS检验与秩相关不受影响，受影响的是正负占比这类依赖中性点的统计量
- `geo.unit_table`的`sentiment_threshold`是正负分界，不是对称半宽。缺省按数据自动取：全为非负取0.5，出现负值取0，实际取值记在`attrs['sentiment_threshold']`
- `fit_sentiment_dist`的`bounds`跟着定义域走，-1到1的数据传`bounds=(-1.0, 1.0)`，beta这类有界族的loc与scale会被钉到该区间
- `plot_sentiment_hist`只收0到1，越界时报错并提示先调`normalize_sentiment`

### 情感分布拟合的口径

- `fit_sentiment_dist`默认在十二个候选里挑：beta、截断正态、Johnson SB、三角、反正弦、均匀六个有界族，对数正态、伽马、指数、韦布尔、偏态正态五个右偏族，再加正态作无界对照。`criterion`支持`aic`、`bic`、`ks`
- 候选按`pool`分四档：`core`是原先的五个，`bounded`补 Johnson SB 与三角，`default`是十二个，`extended`再加卡方、逆伽马、学生t、拉普拉斯与逻辑斯谛共十七个。反正弦与均匀是零参数基线，用来看有参数的分布是否真赢过无信息基线
- 有界族的 loc 与 scale 固定到定义域上，右偏族只固定左端到零，被固定的参数不计入自由度，否则 AIC 会把有界族系统性地判差。离散分布如泊松、二项不能拟合连续情感分，传进来直接报错说明原因
- `candidates`可以传任意`scipy.stats`里有`fit`的分布名，`lognorm`、`expon`直接用原名，`normal`、`gaussian`映射到`norm`
- 数据确实来自某个分布，不代表它一定被选中。四百条样本下 beta 生成的分数，韦布尔的 AIC 可能低一两个点，这是有限样本的正常波动，报告里写选中项与次优的 AIC 差即可
- 样本少于20条时`attrs['note']`标出拟合优度只作参考，拟合失败的候选也写在同一处，不会被静默丢掉
- `plot_sentiment_hist`的`fit`默认`auto`，传`None`不画曲线，传具体分布名只拟合该分布。`normal`、`gaussian`这类全称会映射到scipy的`norm`
- 双峰数据用单峰分布硬拟合时KS必然显著，p接近0不代表代码出错。按极性拆开分别拟合通常就能对上
- 参数估计把`loc`与`scale`固定在定义域上，避免beta把端点平移出界；似然计算前把样本裁到开区间，防止边界点拉出负无穷

### 情感结构的口径

- `polarization`是归一化熵乘2，分母固定取标签体系本身的类别数，不取样本里实际出现的类别数。否则某主题恰好没有中性样本时，二分类的熵会被错误地放大到1
- `sentiment_profile`的净情感为正负占比之差，取值范围仍是-1到1。软权重下主题内的极化度没有定义，此时该列返回NaN，不填一个看起来合理的数
- `sentiment_test`走卡方，同时给出Cramér's V与最小期望频数。期望频数小于5的格子超过两成时V会被高估，结论只当方向看
- `sentiment_trend`的时间列可以是日期也可以是数值。日期按`freq`分箱，数值按等宽分箱并把期标签压成`P1`到`Pn`，原边界留在`attrs['bins']`里
- 一维硬标签推断主题数时取`max+1`，时间切片里某期缺掉编号最大的主题会把主题数算少。分片调用时传`num_topics`显式定住

### 出图取舍

只做六张：正负词云对照、直方图叠概率拟合、主题内占比饼、堆叠条配标准化残差、净情感演化、净情感乘极化度散点。三维情感散点与二维散点重复且读不准，情感雷达与`construct`的雷达重叠，逐主题逐极性的十八宫格词云在小面板上看不清字，这三类不做。

融合层只做两张：`plot_fusion`画方法乘主题的名次热力图配Kendall矩阵，`plot_perturb`画各主题得分区间配τ分布。相关性热图与VIF条形图不做，诊断表已经在返回值里，画成图只是把数字换成色块。

词云单独挂在`sentiment`这一档extras上，其余五图只要matplotlib。缺`wordcloud`时`plot_sentiment_cloud`抛带安装指引的ImportError，不静默返回空图。

`plot_topic_pie`的`topics`按主题名或行位置挑要画的几个，`ncols`定列数、行数自适应，`min_docs`大于一时真正把样本太少的主题滤掉而不只是标注。饼图标题由`title_fontsize`控制，默认比库的默认标题大一档，排成三列时主题名仍读得清。

热力图的格子数字统一按底色取黑或白，换算方式在`_draw.matrix_text_color`：先按色阶把数值映射成真实底色，再按亮度选墨色。只用数值当亮度不行，YlGnBu这类色阶的浅端与深端对应的数值方向与亮度方向并不一致。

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

- 份额按主题词的概率质量算，不是词频计数。不同构念的种子词数量差别大，所以份额先跨主题做z值，再取最大值，避免种子多的构念变成兜底类
- 硬映射的矩阵是0与1，软映射用份额。`dim_scores`是`theta @ matrix`，`normalize=True`时每篇文档的构念得分归一到一
- `case_scores`一次给三套：`mean`是构念强度的均值，`share`是文档内归一后的均值，`cov`是构念得分达到阈值的文档比例。`scope='both'`时`full`与`valid`两套并存，列名带后缀
- 映射本质是内容效度的操作化，不是统计推断。`margin`小于阈值的主题必须人工判读，`mapping_quality`只负责把它们挑出来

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

### 公开函数

| 环节 | 函数 |
|---|---|
| 校准 | `calibrate`、`calibrate_frame` |
| 必要性 | `necessity` |
| 真值表 | `truthtable` |
| 布尔最小化 | `minimize`、`core_conditions`、`solution_membership` |
| 出图 | `plot_xy`、`plot_solution` |

### 数值口径

- 直接校准走Ragin 2008的三锚点法，在对数几率尺度上以交叉点为0.5分段线性接1与0，与R语言QCA包的`calibrate`默认行为一致。缺省锚点取样本的5、50、95分位数
- 必要条件一致性为`Σmin(X,Y)/ΣX`，覆盖度为`Σmin(X,Y)/ΣY`，`RoN`为`Σ(1-X)/Σ(1-min(X,Y))`。`RoN`低说明条件接近恒为1，一致性过得去但没有解释力
- 真值表的组态隶属度取该组案例各条件的最小值，不是把案例二分化之后再算
- 复杂解只用赋值为1的观察组态。简约解把全部未观察组态当作无关项。中间解只纳入与方向性期望兼容的余项
- 中间解不给`directional`时不会报错，行为与R包一致：照常输出，但内容等于复杂解。返回值里`actual_solution`为`complex`，`diagnostics.note`写明原因，同时发出`RuntimeWarning`。这是R包的静默陷阱，本实现把它变成可见提示，需要真正的中间解必须显式给方向性期望
- 核心条件指同时出现在简约解与中间解中的条件，只出现在中间解中的是边缘条件
- 条件数上限为10，超过直接拒绝。真值表行数与素蕴含项数量随条件数指数增长

## 模块覆盖范围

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
| `pylda.vis` | pyLDAvis 3.4.1的可视化内核，加自实现canvas查看器 |
| `pylda.vis.js` | 查看器前端源码，自实现四份`ldavis.plus.js`、`ldavis.views.js`、`ldavis.styles.js`、`ldavis.plus.css`，另有pyLDAvis原版样式与d3副本 |
| `pylda.umap` | umap-learn的精简移植，仅服务文档分布一图 |

## 与上游实现的差异

1. 包名，`import gensim`改为`import pylda`。
2. 21个源文件在还原包名后与gensim逐字节一致，实现零改动。
3. `topic_coherence/text_analysis.py`：将`Word2Vec`由模块顶层导入改为`WordVectorsAccumulator.accumulate`内的延迟导入。原因是pylda不携带word2vec，而LDA常用的c_v、u_mass、c_uci、c_npmi四条一致性路径均不经过该累加器。
4. `topic_coherence/probability_estimation.py`：新增内部函数，按语料规模下调进程数，见[性能优化与实测](#性能优化与实测)。这是与上游唯一的性能实现差异，公开接口与数值均不变。
5. `models/ldamulticore.py`：worker进程池跨模型复用，新增模块级名字均以下划线开头，`update`的对外行为与数值不变。
6. 分布式对象前缀改为`pylda.lda_worker`与`pylda.lda_dispatcher`，与gensim的`gensim.lda_worker`区分，两套包在同一机器上并行运行分布式时不会争用同名Pyro4对象。
7. `utils`中的版本别名保持上游名称`gensim_version`，不作改名，取值同`pylda.__version__`。
8. 根包`__version__`与上游版本解耦，按本包节奏递增。
9. 新增`pylda.vis`，将pyLDAvis 3.4.1的可视化模块整体纳入包内，导入路径改为相对导入，另加一个不依赖d3的canvas查看器与六张补充视图。`pylda.vis.__version__`仍为`3.4.1`，标示其所继承的内核版本。
10. 新增`pylda.umap`，源码取自umap-learn 0.5.7，10个模块的相对导入已改写，`_compat.py`以`inspect.signature`将sklearn 1.3无法识别的`ensure_all_finite`转为`force_all_finite`，因此不依赖已安装的umap-learn版本。
11. `models/coherencemodel.py`摘掉`c_w2v`这一支：它要词向量与`KeyedVectors`，本包只带LDA分支，留着也是调用即`ModuleNotFoundError`。`COHERENCE_MEASURES`、`SLIDING_WINDOW_BASED`、`SLIDING_WINDOW_SIZES`三张表各少一项，构造参数与其余四条路径不变；不支持的度量现在在入口处直接报`ValueError`，不再等到查窗口表时才抛`KeyError`。

## 性能优化与实测

### 一致性计算不再为小语料启动进程池

c_v的概率估计默认走`ParallelWordOccurrenceAccumulator`，为每个进程创建一个`multiprocessing.Process`。在Windows上每个子进程需重新导入numpy、scipy与pylda，实测约0.6秒，因此11个进程仅启动即耗6.7秒，而5942篇短文本的统计本身仅需0.2秒。

`probability_estimation._workers_worth_spawning`现按token总量下调进程数：单进程处理能力约17万token每秒，扣除每个进程0.6秒启动成本，阈值取每进程10万token，低于该值即走单进程串行累加。合并结果为整数计数相加，串行与并行逐位相同，故该项改动不影响任何数值。

同一份语料、同一个模型下的实测结果：

| 配置 | 改动前 | 改动后 |
| --- | --- | --- |
| `processes=1` | 0.20s | 0.19s |
| `processes=4` | 3.73s | 0.19s |
| `processes=11` | 6.91s | 0.20s |

三者的c_v完全相同，均为`0.39830723977457366`。完整执行K=2至K=20的扫描，总耗时由213秒降至149秒，其中一致性部分由71秒降至7秒。语料规模超过阈值后自动恢复并行，行为与上游一致。

### 训练进程池跨模型复用

`LdaMulticore.update`原实现每次调用均新建一个`Pool`，训练结束后`terminate`。Windows上一个worker需重新导入numpy、scipy与pylda，实测约1至3秒，与机器空闲程度相关，因此扫描K值时该成本对每个模型重复支付。

现改为worker进程在模块级缓存，按`workers`数量分组，进程首次创建后存活至解释器退出，由`atexit`回收。训练新模型时不再重建进程，仅通过队列投递一次重新绑定消息，worker替换持有的模型并回报进程号，父进程按不同进程号计数确认绑定完成。绑定以弱引用判等对象身份，不使用`id()`，因为对象回收后`id`会被复用。

三项保障：

1. 子进程就绪时主动回报`_READY`，父进程的等待时间按进程数放宽，一旦发现某进程已死亡即刻放弃，不以固定短超时推测。
2. 绑定失败或进程异常时回退至原有的私有`Pool`，行为与上游完全一致，仅额外输出一条warning。
3. 公开接口不变：`worker_e_step`的签名与投递格式保持原样，新增模块级名字均以下划线开头，`test_api_compat.py`的公开名字集合比对仍然通过。

同一份语料、K=3、passes=8、chunksize=1000下的逐模型计时结果，第一个模型包含冷启动：

| 配置 | 改动前每个模型 | 改动后第一个模型 | 改动后后续模型 |
| --- | --- | --- | --- |
| `workers=1` | 6.88至7.01s | 7.33s | 3.96至4.47s |
| `workers=11` | 7.52至8.55s | 7.44s | 1.54至1.94s |

单模型使用者不受影响，第一个模型的耗时与改动前持平。连续训练19个模型时，`workers=11`的合计耗时由约133秒降至27.8秒，平均每个模型1.46秒。K=2至K=20的端到端扫描由149秒降至48.2秒，其中训练30.7秒、困惑度10.4秒、c_v 7.2秒。

### 数值一致性

`workers=1`与改动前逐位相同，chunksize取1000、2000、10000三种，`expElogbeta`最大差均为0.0。

`workers`大于1时上游本身不可逐位复现：多进程结果按到达顺序合并，浮点求和顺序逐次不同。实测原版连续运行五次，两两最大差2.11e-03；新版五次内部最大差1.47e-03，新旧交叉最大差2.14e-03，均处于原版自身的波动范围之内，未引入额外偏差。

### prepare去掉进程池

pyLDAvis的`_find_relevance`使用joblib为每个lambda分片启动进程，101个分片投入11个进程，进程池启动即占用大部分时间。现改为`_top_terms`纯numpy实现：每个lambda以`np.argpartition`取前R个候选，再以`np.lexsort`按相关度降序、同值按词id升序排定，按主题拼接后经`np.unique`保留首次出现并去重。

| 数据 | 改动前 | 改动后 |
| --- | --- | --- |
| 真实模型，K=3、词表480、5942篇 | 2.27s | 0.02s |
| 合成分布，K=20、词表20000、3000篇 | 2.11s | 1.06s |

`topic_info`、`token_table`、`topic_coordinates`三个表与pyLDAvis 3.4.0逐值相等，逐一`DataFrame.equals`均为True。合成数据剩余的1.06秒主要来自`argpartition`本身，约0.37秒。

### 复现方式

训练与一致性两张表由本地两个基准脚本复现，每个配置重复三次取最小值，原因是机器在有其他进程抢占时波动可超过一倍，单次测量不足为据。两个脚本依赖本地语料，不随仓库分发。

进程池专项另有一组本地脚本：逐模型计时做新旧对照、以改动前保存的基准数组做逐位校验、采样多worker的浮点波动、单独诊断绑定与派发、扫描worker数与chunksize的组合；稀疏性与稠密化、collapsed Gibbs对照、M步对齐各有独立用例。

## M步更新粒度

`LdaModel`每`update_every * chunksize`篇执行一次M步，默认`update_every=1`；`LdaMulticore`固定为`chunksize * workers`。300篇、chunksize=50、workers=11时，前者执行30次，后者仅5次，收敛路径因此不同。

原因有两层，第二层常被忽略：

1. 窗口大小为workers倍之差。
2. worker执行E步时使用的是派发时刻的lambda。作业队列容量为`2 * workers`，父进程会提前派发，因此即使将窗口调整为与`LdaModel`一致，结果也不会相同。

`ldamulticore`中保留两个内部开关，默认均关闭，公开接口与上游数值不变：

- `_MSTEP_CHUNKS`，窗口以chunksize为单位，设为1即与`LdaModel`步数相同
- `_MSTEP_SYNC`，一个窗口派发完成后等待结果全部返回并完成M步再派发下一个，代价是打断流水线

2000篇、K=10、passes=10、chunksize=100，进程池预热后的计时结果：

| 配置 | 窗口 | M步 | 耗时 | expElogbeta差 | top10配对 | c_v |
| --- | --- | --- | --- | --- | --- | --- |
| LdaModel | 100 | 200 | 1.00s | - | - | 0.5452 |
| w=11上游 | 1100 | 20 | 0.35s | 3.01e-03 | 0.190 | 0.4957 |
| w=11只对齐窗口 | 100 | 200 | 0.31s | 2.91e-03 | 0.220 | 0.5205 |
| w=11对齐加同步 | 100 | 200 | 1.26s | 9.57e-04 | 0.670 | 0.5380 |
| w=1对齐加同步 | 100 | 200 | 1.24s | 1.01e-03 | 0.590 | 0.5246 |

在300篇、K=5、chunksize=50的小规模数据上，同步版本将概率空间差由1.38e-03压至1.21e-04，top10配对由0.380升至0.900。

结论：步数可以对齐，结果无法逐位对齐。仅调整窗口几乎无效，必须引入同步才能获得明显收敛，而同步会抵消并行收益，耗时与串行`LdaModel`持平。需要逐位一致时只能使用`LdaModel`本身。两个开关默认关闭，作为按需取舍的实验入口保留。

## 实验验证

`test`目录为移植自gensim的官方LDA测试，仅修改了导入路径：

- `test_ldamodel.py`，覆盖训练、推理、增量更新、序列化、多核、一致性、旧版本模型加载
- `test_ldaseqmodel.py`、`test_ensemblelda.py`、`test_lda_callback.py`

`test_api_compat.py`为接口比对测试，逐模块核对公开名字集合、每个名字的类型、函数与类的签名、类的成员与基类链条，并确认导入pylda全程不会加载gensim。

```bash
python -m pytest test -q
```

本机3.12加numpy 1.26的实测结果为60 passed、14 skipped。跳过用例分两类：一类为上游附带的多核与平台条件用例；另一类为9个加载gensim历史模型的对照用例，`test_data`中的`.state`与`ensemblelda`参考模型由gensim序列化，pickle携带gensim命名空间，在无gensim的环境中无法反序列化。安装可用的gensim后，这批用例会自动恢复执行。

`pyproject.toml`中的`testpaths`仅收集`test`，`umap/tests`原样来自umap-learn，其中写的是`import umap`，默认不进入收集范围。

可视化的版式回归包含三项：图注不越界、不压覆图形；导出图底部无残留文字；七个页签截图供人工复核。多K回归使用一份5942篇语料现场训练五档模型后逐项检查，七页签乘五档全部通过。

## 典型失效模式与成因

以下问题均在实际运行中出现并经修改，记录于此以便复用。

- 变量遮蔽。气泡标签避让中曾同时以`m`表示放大倍数与循环下标，变量提升使两者共用同一变量，第一个标签放置完成后行高按主题数计算，主题增多时标签重叠。循环变量应单独命名
- 图注向上堆叠会侵入图形区域。折行后的文本须自固定y值向下绘制，并使底部留白随行数变化，使用固定常量终将导致冲突
- 仅缩放部分尺寸会造成错位。图例的圆点半径、文字起点、块宽与行高若只缩放其中几项，导出提升档位后必然错位，应使用同一因子
- 半径与坐标须同源。改变窗口宽度时若坐标走`view.unit`而半径现算，将只缩放一半，正确做法是将基准保存为`rBase`
- 对象身份不可用`id()`判等。进程池中对象回收后`id`会被复用，绑定应改用弱引用
- 进程池冷启动不可依赖固定短超时，应由子进程回报就绪，父进程发现进程死亡后立即放弃
- `.gitignore`中包含`*.js`，新增或修改前端源码须执行`git add -f`，否则改动不会入库
- 页面内联JS，修改js后必须重新生成HTML方可生效，直接刷新旧页面仍为旧代码
- Windows多进程须有`__main__`保护，临时脚本亦不例外

## 已知限制

- `workers`大于1时训练结果不可逐位复现，由上游多进程合并顺序决定；需要逐位一致时应使用`LdaModel`
- `pylda.umap`为精简移植，仅保证`UMAP(n_neighbors=..., min_dist=..., random_state=...).fit_transform`路径可用，`transform`新样本、监督式降维与参数化UMAP未经验证
- 星形、云朵、三角形在词数较少时轮廓不明显，词会填入凹口，需要明确轮廓时应选用圆形或方形
- 词云格子按`ceil(sqrt(K))`切分，K较大时格子变小，按面积限制词数后每格仅十余个词，需要查看细节时应单独导出某主题
- 图例在屏幕上最多四行、导出最多五行，主题数超出时尾部主题不显示于图例，但画布上的气泡仍然存在
- 补充视图的框选与缩放仅影响当前页签，切换页签不会复位

### 不包含

word2vec、fasttext、doc2vec、hdp、lsi、nmf、tfidf、bm25、atmodel、phrases、poincare、translation_matrix等非LDA模型；`parsing`、`similarities`、`downloads`；除`Dictionary`与`MmCorpus`之外的语料格式。

## 许可

LGPL-2.1-only，继承自gensim 4.4.0。各派生文件保留上游版权声明与许可证头，并按LGPL-2.1第5条添加修改说明。全文见`LICENSE`。

对使用者的实际含义：

- 作为库调用不受限制，闭源商用、SaaS、内部系统均可直接使用，无需公开自有代码
- 分发本包本身或修改后的本包，须以LGPL-2.1继续分发并提供对应源码
- 以静态链接或整体打包方式并入自有程序时，须保证用户仍可替换本包部分的实现

派生的pyLDAvis、umap-learn、d3采用BSD-3-Clause，与LGPL兼容，合并后整体按LGPL-2.1分发。`vis`下的页面骨架与查看器改写自pyLDAvis 3.4.x，`umap`目录改写自umap-learn 0.5.x并作裁剪，`vis/js/d3.v5.min.js`为d3 v5的未修改副本。

