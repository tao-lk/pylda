# pylda

从Gensim 4.4.0原样提取的LDA包。除包名不同外，模块路径、类名、方法签名、参数默认值、属性、数值行为都与gensim一致，代码可以直接把`gensim`换成`pylda`继续用。

包自身版本为0.0.1，与上游4.4.0解耦，后续按本包自己的节奏发版。`pylda.__version__`返回`0.0.1`，`utils.gensim_version`为同值别名，名字沿用上游不做改动。

## 携带范围

| 模块 | 内容 |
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

## 与gensim的差异

1. 包名，`import gensim`改为`import pylda`。
2. 21个源文件在还原包名后与gensim逐字节一致，实现零改动。
3. `topic_coherence/text_analysis.py`：把`Word2Vec`从模块顶部导入改为`WordVectorsAccumulator.accumulate`内的延迟导入。原因是pylda不携带word2vec，而LDA常用的c_v、u_mass、c_uci、c_npmi四条一致性路径都不经过这个累加器。
4. `topic_coherence/probability_estimation.py`：新增内部函数按语料规模下调进程数，见下节。这是与上游唯一的性能实现差异，公开接口与数值都不变。
5. `models/ldamulticore.py`：worker进程池跨模型复用，新增的模块级名字全部以下划线开头，`update`的对外行为与数值不变，见性能优化一节。
6. 分布式对象前缀改为`pylda.lda_worker`与`pylda.lda_dispatcher`，与gensim的`gensim.lda_worker`区分开，同一台机器上两套包同时跑分布式时不会抢同名Pyro4对象。
7. `utils`里的版本别名保持上游名字`gensim_version`，不做改名，取值为本包版本0.0.1。
8. 根包`__version__`为`0.0.1`，声明与上游版本解耦。
9. `pylda.vis`是把pyLDAvis 3.4.1的可视化模块整体搬进包内，导入路径改成相对导入，`import pylda.vis`不会再加载pyLDAvis。内核计算与pyLDAvis逐值相同，另加了一个不依赖d3的canvas查看器，见可视化一节。

## 性能优化

### 一致性计算不再为小语料启动进程池

c_v 的概率估计默认走 `ParallelWordOccurrenceAccumulator`，它会为每个进程创建一个 `multiprocessing.Process`。在 Windows 上每个子进程都要重新导入 numpy、scipy 与 pylda，实测约 0.6 秒，因此 11 个进程光启动就要 6.7 秒，而 5942 篇短文本的统计本身只需 0.2 秒。

`probability_estimation._workers_worth_spawning` 现在按 token 总量下调进程数：一个进程约能处理 17 万 token 每秒，扣除每个进程 0.6 秒启动成本，阈值取 10 万 token 每进程，低于该值就走单进程串行累加。合并结果是整数计数相加，串行与并行逐位相同，所以这项改动不影响任何数值。

实测同一份语料、同一个模型：

| 配置 | 改动前 | 改动后 |
| --- | --- | --- |
| `processes=1` | 0.20s | 0.19s |
| `processes=4` | 3.73s | 0.19s |
| `processes=11` | 6.91s | 0.20s |

三者的 c_v 完全相同，都是 `0.39830723977457366`。完整跑一遍 K=2 到 K=20 的扫描，总耗时从 213 秒降到 149 秒，其中一致性部分从 71 秒降到 7 秒。

语料规模超过阈值后自动恢复并行，行为与上游一致。

### 训练进程池跨模型复用

`LdaMulticore.update` 原先每次调用都新建一个 `Pool`，训练结束就 `terminate`。Windows 上一个 worker 要重新导入 numpy、scipy 与 pylda，实测约 1 到 3 秒，跟机器空闲程度有关，所以扫 K 时这部分成本每个模型都要付一次。

现在 worker 进程在模块级缓存，按 `workers` 数量分组，进程首次创建后一直存活到解释器退出，`atexit` 负责回收。训练新模型时不再重建进程，只把新模型通过队列投递一次重新绑定消息，worker 换掉手里的模型并回报进程号，父进程按不同进程号计数确认绑定完成。绑定用弱引用判等身份，不用 `id()`，因为对象回收后 `id` 会被复用。

三个保障：

1. 子进程就绪时主动回报 `_READY`，父进程等待就绪的时间按进程数放宽，并且一旦发现某个进程已死亡就立刻放弃，不靠固定短超时猜。
2. 绑定失败或进程异常时回退到原来的私有 `Pool`，行为与上游完全一致，只多打一条 warning。
3. 公开接口不变：`worker_e_step` 的签名与投递格式保持原样，新增的模块级名字全部以下划线开头，`test_api_compat.py` 的公开名字集合比对仍然通过。

实测同一份语料、K=3、passes=8、chunksize=1000，逐个模型计时，第一个模型包含冷启动：

| 配置 | 改动前每个模型 | 改动后第一个模型 | 改动后后续模型 |
| --- | --- | --- | --- |
| `workers=1` | 6.88 至 7.01s | 7.33s | 3.96 至 4.47s |
| `workers=11` | 7.52 至 8.55s | 7.44s | 1.54 至 1.94s |

单个模型的用户不受影响，第一个模型的耗时与改动前持平。连续训练 19 个模型，`workers=11` 合计从约 133 秒降到 27.8 秒，平均每个模型 1.46 秒。完整扫描 K=2 到 K=20 的端到端耗时从 149 秒降到 48.2 秒，其中训练 30.7 秒、困惑度 10.4 秒、c_v 7.2 秒。

### 数值一致性

`workers=1` 与改动前逐位相同，chunksize 取 1000、2000、10000 三种，`expElogbeta` 最大差都是 0.0。

`workers` 大于 1 时上游本身就不可逐位复现：多进程结果按到达顺序合并，浮点求和顺序每次不同。实测原版连跑五次，两两最大差 2.11e-03；新版五次内部最大差 1.47e-03，新旧交叉最大差 2.14e-03，都落在原版自身的波动范围内，没有引入额外偏差。

### 重复测量方式

仓库根的 `bench_pylda_clean.py` 与 `bench_scan.py` 可复现上表。`bench_pylda_clean.py` 每项重复三次取最小值，因为本机在其它进程抢占时会漂移一倍以上，单次测量不足为据。

进程池专项的复现脚本：`bench_ab.py` 逐模型计时做新旧对照，`bench_verify_pool.py` 用改动前存下的基准数组做逐位校验，`bench_spread.py` 采样多 worker 的浮点波动，`bench_gen_base.py` 生成单个基准数组，`bench_debug.py` 单独诊断绑定与派发。


## 编译与安装

两个Cython扩展必须编译，否则`matutils`在导入时会按上游逻辑抛出`NO_CYTHON`。

```bash
python setup_pylda.py build_ext --inplace
python setup_pylda.py install
```

依赖`numpy`、`scipy`、`smart_open`，分布式模式另需`Pyro4`。

## 用法

与gensim写法一致：

```python
from pylda.corpora import Dictionary, MmCorpus
from pylda.models import LdaModel, LdaMulticore, CoherenceModel

texts = [['human', 'interface', 'computer'], ['survey', 'user', 'computer', 'system']]
dictionary = Dictionary(texts)
corpus = [dictionary.doc2bow(text) for text in texts]

model = LdaModel(corpus, num_topics=2, id2word=dictionary, passes=10, random_state=42)
print(model.print_topics(num_topics=2, num_words=5))
print(model[corpus[0]])
print(CoherenceModel(model=model, texts=texts, dictionary=dictionary, coherence='c_v').get_coherence())
```

## 可视化

`pylda.vis`可以单独使用，不必装pyLDAvis：

```python
import pylda.vis
from pylda.models import LdaModel

model = LdaModel.load("output_pylda/lda_model")
data = pylda.vis.prepare(model, corpus, dictionary, R=30)
pylda.vis.show(data)                     # 在浏览器里打开
html = pylda.vis.prepared_data_to_html(data, viewer="plus", lang="zh",
                                        title="文旅事件主题图谱")
open("主题气泡图.html", "w", encoding="utf-8").write(html)
```

`prepared_data_to_html`支持`viewer`、`title`、`subtitle`、`caption`、`lang`、`style`、`theme`、`views`这些可选参数，全部带默认值，不传参时的调用方式与pyLDAvis一致。`viewer="plus"`输出自包含单文件，脚本与样式内联，离线双击可开；`viewer="classic"`仍走原来那套d3页面。

补充视图另起一步算，参数与`prepare`对齐，只有语料和`id2word`是给共现网络用的：

```python
views = pylda.vis.prepare_views(model.get_topics(), doc_topic, id2word, term_freq,
                                corpus=tokenized_docs)   # 可选 time_slices=[...]
html = pylda.vis.prepared_data_to_html(data, lang="zh", views=views)
```

`corpus`可以是分词后的词列表，也可以是gensim的BoW，后者需要同时给`id2word`。不传`views`时页面上没有页签，与旧版完全一致。

### prepare 去掉进程池

pyLDAvis的`_find_relevance`用joblib给每个lambda分片起进程，101个分片扔进11个进程，光进程池启动就占了大半时间。现在改成`_top_terms`纯numpy实现：每个lambda用`np.argpartition`取前R个候选，再用`np.lexsort`按相关度降序、同值按词id升序排定，按主题拼接后`np.unique`保首次出现去重。`n_jobs`参数保留但不再生效。

| 数据 | 改动前 | 改动后 |
| --- | --- | --- |
| 真实模型，K=3、词表480、5942篇 | 2.27s | 0.02s |
| 合成分布，K=20、词表20000、3000篇 | 2.11s | 1.06s |

`topic_info`、`token_table`、`topic_coordinates`三个表与pyLDAvis 3.4.0逐值相等，逐一`DataFrame.equals`为True。合成数据剩下的1.06秒主要是`argpartition`本身，约0.37秒。

### canvas查看器

`viewer="plus"`的页面不用d3，气泡画在canvas上，20个主题首帧约130毫秒。

- 交互：滚轮缩放、拖空白平移、拖单个气泡改位置、悬停看占比与前五词、单击选中、双击聚焦、Esc取消、点底部图例切换主题
- 框选：点工具栏`框选`或按住Shift拖矩形，松开后把框里那块内容等比铺满画布。横竖共用一个倍数，圆不会被拉成椭圆；目标是拖出的矩形，宽高比与画布不一致时先把矩形在较短的一轴往两侧补到画布的宽高比，补完两个方向倍数相同，所以画布被填满、选区也不会被裁，代价只是较松那轴多看到一点周边。圆心落在框里的气泡会连半径一起算进目标，选中的球不会被边框切掉半颗；框里一个气泡都没有时目标仍是矩形，照样按其内容放大。气泡半径、编号、短标签、色块一起同比放大，效果等同于对选中区域做一次resize。一次放大后自动退出框选，放大后滚轮继续在同一口径下推拉，点`复位`退回适配视图
- 缩放口径：框选是1:1等比放大，滚轮探索时气泡半径按`view.k`开根号增长，主题挤在一起时能把点位分开看而气泡不糊成一片
- 字号：工具栏`A+`按标准1、放大1.28、紧凑0.8三档循环，页面文字走CSS变量`--ts`，画布里的编号、短标签、图例走`fontScale`，默认1.45
- 标签：气泡下方挂该主题相关度最高的三个词，相关度就是λ加权的那条式子，拖λ时标签与右栏一起换词；主题多时按与气泡和其它标签的碰撞自动取舍，放不下的直接跳过而不是叠在一起
- λ：决定排序口径，λ=1只看词频，λ=0只看独特性，中间按`λ*logprob + (1-λ)*loglift`加权。选中主题时用该主题的`logprob`与`loglift`；未选主题时右栏跨主题取每个词最偏的那个主题的提升度，左端用词频，标题与口径行会从`全部主题的高频词`切成`全部主题的词`，说明当前是按λ相关度排序。它只改排序不改气泡位置与面积，滑杆贴底固定，词表再长也能随手调。
- 风格与配色：视觉风格从绘制代码里抽到`js/ldavis.styles.js`，注册在`window.LDV_STYLE_PLUGINS`，绘制只读这张表。内置`bubble`渐变气泡、`report`扁平色块加标签底色、`academic`空心圈加衬线字、`dark`深底亮球四种，配色内置`vivid`、`muted`、`okabe`色弱友好、`cool`、`warm`五套，工具栏两个下拉框即时切换，换风格不动配色、换配色不动版式，导出PNG跟着当前风格走。要加一套风格就在表里补一条，不用碰绘制逻辑；整份替换掉这个文件也能用，只要仍然暴露`window.LDV_STYLE_PLUGINS`。
- 预置风格：`prepared_data_to_html(data, style="academic", theme="okabe")`可以直接把某套风格写进页面，生成后仍可切换。
- 文本：标题、副标题、图注都可以直接改，改过之后切语言不会覆盖用户内容
- 导出：PNG按两倍像素只合成标题、副标题和图形本身，图注与数据来源那几行只留在页面上不进图，图例画在画布内所以一起导出；CSV导出词表全量字段
- 其他：词表搜索、λ滑杆在词频与独特性之间连续调、气泡内直接标主题号与占比

条形长度与右侧数字同源，都按当前显示值归一化，不会出现数字更大而条形更短的矛盾。表格上方写明λ、每主题词数与数值口径，换参数后图本身就能复现。

图例画在画布底部而不是浮层，是为了让导出的PNG自带图例，也避免挡住左下角的气泡。

主题间距离过小、PCoA把坐标压成同一个点时，查看器会把主题按占比均分到一个小圆上并在`__ldv.degenerate`标记，避免画面上只剩一个圆。

导出PNG是左右双栏：左边气泡图带图例，右边是与侧栏同源、同排序、同λ条件的词条条形图，2倍像素输出。

导出图的字号跟随当前档位再放大1.5倍，标题、副标题全部走`fontScale`，否则点`A+`只有页面变而导出图字号永远不变。标题区高度按标题与副标题的实际字号算，副标题不会被气泡图的绘制起点压掉底部几像素。导出不画图注也不留图注的位置：`exportMode` 置位后各视图的页脚直接返回零高度，底部两行说明和画布里那行口径都不进图，画布高度比带图注时少一截。图例的色点半径、文字起点、块宽、行高共用一个缩放因子`Math.min(fontScale, 1.6)`，只缩放其中几项会让色点撑出块宽、占比数字骑到下一个主题上；导出允许图例排到五行，K=20 时二十个主题一个不少。右栏与浏览器侧栏同一版式，一栏到底不换列，宽度按导出字号同比放大到520像素，口径行才不会被折成两行；行放不下时压行高与字号，30个词都能完整显示且互不重叠。右栏字号设了2.2倍上限，再大就只剩两三个字加一条挤不下的短条，信息反而更少。

### 补充视图

页签栏在工具栏下方，`prepare_views`给了数据才出现。七张图共用同一块canvas，右栏换成这张图的读法说明，λ滑杆与词表在该页签下收起。

| 页签 | 数据 | 画法 |
| --- | --- | --- |
| 气泡图 | `prepare`原有产物 | 主视图，交互不变 |
| 主题相似度 | 主题词分布两两的Jensen-Shannon距离 | 方阵热力图，行配色区分主题，格内写距离，越深越相似 |
| 主题聚类 | 同上的距离矩阵 | 平均连接层次聚类，`scipy.cluster.hierarchy`出树，叶子是主题号 |
| 文档分布 | 文档主题向量 | `pylda.umap`降到二维后散点，颜色为主题归属，透明度为置信度 |
| 主题演变 | 各时间片的主题平均占比 | 竖柱分段加同主题带状连接；没有时间戳时按文档顺序等分，图注写清 |
| 关键词共现 | 语料共现计数 | 频次前40词做节点，同文档共现算边，Fruchterman-Reingold布局，颜色为主题偏向 |
| 主题词云 | 每个主题概率最高的60个词 | 一主题一格，字号按概率非线性映射，权重越大字越大越靠中心，形状可下拉切换 |

几处口径值得记下来：

- UMAP是内置的`pylda.umap`，源码就是umap-learn，只把`from umap.x import`改成相对导入，并用`_compat.py`把sklearn 1.3不认的`ensure_all_finite`翻成`force_all_finite`，不依赖已装的umap-learn版本
- 文档默认最多取4000篇，随机种子固定，抽样数会在图注里写明；主题数很少时UMAP的邻域上限跟着文档数收，不会取到空邻居
- 演化图的带状宽度取相邻两片同主题占比的较小值，只表示同主题的延续量，不做跨主题的流量分配，所以不带会交叉的斜带
- 共现网络在同一篇文档内每对词记一次，单篇最多取400个命中词，边数按最大权重归一化后作为线宽，噪声太多就调高`min_cooccur`
- 这些图与气泡共用工具栏里的风格、配色、字号档位与中英切换，页签内的固定文案统一走一处语言判定
- 缩放平移框选在各页签各存一份状态：滚轮绕指针缩放，拖空白平移，`框选`或Shift拉框放大，口径与气泡图一致，`复位`只清当前页签
- 导出PNG在补充视图下只出画布这一栏，不再拼右侧词表；词云例外，按主题各出一张
- 图注统一先量后画：`capLines`按画布宽度折行，`capBox`给出整块高度，各视图把它算进底部留白再定绘图区，`drawCap`从给定y往下逐行画。之前是把折好的行往上堆，主题一多图注就顶进图里；现在图例也改成先排完所有色块、量出行数，再倒推绘图区高度，K=20时三行图例与图注各占各的位置。`drawCap`还留了一道兜底：万一某个视图的留白算少了，整块图注上提，绝不越出画布

验证版式用`check_caps.py`：它把`drawCap`记下的`capRect`和`box()`记下的`boxRect`从页面读回来，逐页签打印图注的上下边界、距画布底、距绘图区的间距，越界或压进绘图区都会标出来。`make_vis_ks.py`用同一份语料按不同K训练出页面，`make_contact_sheet.py`把多K多页签的截图拼成一张总览。


### 词云

词云的落位是自写的网格占位，不引第三方词云库。形状只决定词能不能落在这里，词本身永远水平排，中文竖排或斜排都读不了。

- 七种形状：圆形、方形、圆角方、星形、心形、三角形、云朵，工具栏下拉切换。判定写成`inShape(name, u, v)`，`u`、`v`按格子归一化到`[-1,1]`，所以同一套形状逻辑在格子大小不同的情况下都成立
- 字号按词在主题内的概率取对数后映射，`minFs + (maxFs - minFs) * (1 - t)^1.25`，指数大于1是为了让头几个词拉开差距，权重分布尾巴很厚，线性映射会显得最大的词不够突出
- 字号按格子边长定，不再乘界面字号档位：词云的字号本身在编码权重，跟着档位放大会把格子挤爆。`fnt`内部会乘`fontScale`，调用前先除回去
- 落位用4像素占位网格：形状外的格子先标占用，每放一个词把它覆盖的格子标上，候选点从中心按半径步长`max(2.5, 词高*0.55)`往外扫，角步长按周长算，外圈自动变密。用矩形两两比较在中文短词上也能用，词一多就慢，网格一次能查一片
- 每个主题一格，格头写主题号与占比，格子按`ceil(sqrt(K))`切。格子小的时候按面积给词数封顶，约每1600平方像素放一个词、最少12个，字号下限同步抬高；否则60个词塞进186像素见方的格子里每个都只有八九像素，谁也读不出来。要看清某个主题就单独导出
- 导出按主题各出一张，`topic_<N>_wordcloud.png`，1400×980、2倍像素，正文区取正方形，图上只有标题与主题占比，不带任何页脚说明

## M 步粒度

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
| w=11 上游 | 1100 | 20 | 0.35s | 3.01e-03 | 0.190 | 0.4957 |
| w=11 只对齐窗口 | 100 | 200 | 0.31s | 2.91e-03 | 0.220 | 0.5205 |
| w=11 对齐加同步 | 100 | 200 | 1.26s | 9.57e-04 | 0.670 | 0.5380 |
| w=1 对齐加同步 | 100 | 200 | 1.24s | 1.01e-03 | 0.590 | 0.5246 |

300篇、K=5、chunksize=50的小数据上，同步版把概率空间差从1.38e-03压到1.21e-04，top10配对从0.380升到0.900。

结论：步数可以对上，结果不能逐位对上。只改窗口几乎没用，必须同步才有明显收敛，而同步把并行收益吃掉了，耗时与串行`LdaModel`持平。要逐位一致只能用`LdaModel`本身。因此这两个开关默认关闭，作为按需取舍的实验入口。

## 验证

`pylda/test`下是移植自gensim的官方LDA测试，只改了导入路径：

- `test_ldamodel.py`，覆盖训练、推理、增量更新、序列化、多核、一致性、旧版本模型加载
- `test_ldaseqmodel.py`、`test_ensemblelda.py`、`test_lda_callback.py`

`test_api_compat.py`是接口比对测试，逐模块核对公开名字集合、每个名字的类型、函数与类的签名、类的成员与基类链条，并确认导入pylda全程不会加载gensim。

```bash
python -m pytest pylda/test -q
```

## 不包含

word2vec、fasttext、doc2vec、hdp、lsi、nmf、tfidf、bm25、atmodel、phrases、poincare、translation_matrix等非LDA模型；`parsing`、`similarities`、`downloads`；除`Dictionary`与`MmCorpus`之外的语料格式。

## 许可

LGPL-2.1-only，继承自gensim。各文件保留上游版权声明与许可证头。
