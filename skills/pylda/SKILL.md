---
name: pylda
version: 0.2.40
display_name: 主题建模与分析
display_name_en: Topic Modeling and Analysis
description: LDA主题建模与主题分析全流程。做LDA建模、主题词表、文档主题分布、主题相似度、层次聚类、文档分布、主题演变、词云、共现网络、主题评价与排序、指标融合诊断、主题情感结构与演化、构念映射、模糊集组态分析、政策文本PMC指数与曲面、文本地理空间统计，或统一调整出图语言、字体、字号、配色与尺寸时用pylda。已装gensim的项目改import即可复用。凡是用户提到pylda、pylda-topic、主题模型出图、LDAvis、主题图谱、QCA组态、fsQCA、主题情感、构念效度、PMC指数、政策文本编码、空间自相关与热点分析，都先读本文件
description_zh: LDA主题建模与主题分析全流程。覆盖语料清洗、建模、主题词表、文档主题分布、气泡图与六个补充视图、词云、共现网络、主题评价与排序、指标融合诊断、情感结构、构念映射、模糊集组态、政策文本PMC指数与3×3曲面、地理空间统计，以及语言字体字号配色尺寸的统一主题层。用户提到pylda、pylda-topic、主题图谱、QCA组态、主题情感、构念效度、PMC指数或空间自相关时先读本文件
description_en: End-to-end LDA topic modeling and topic analysis. Covers corpus preparation, model fitting, topic-term tables, document-topic distributions, the bubble view and six extra views, word clouds, co-occurrence networks, topic prioritization, fusion diagnostics, sentiment structure, construct mapping, fuzzy-set QCA, policy PMC index with 3x3 surfaces, geospatial statistics, and a theme layer for language, font, size, palette and canvas. Read this file first when the user mentions pylda, pylda-topic, topic maps, QCA configurations, topic sentiment, construct validity, PMC index or spatial autocorrelation
---

# pylda 使用手册

`pylda`是从gensim 4.4.0切出的LDA包，导入名`pylda`，PyPI项目名`pylda-topic`。对外API与`gensim.models.ldamodel`一致，另带五个自研分析包`assess`、`construct`、`qca`、`geo`、`pmc`，一套统一的绘图主题层`_style`，以及一套自包含的交互式可视化`vis`。

三个名字必须分清：

| 名称 | 用途 |
|---|---|
| `pylda-topic` | pip 安装、PyPI 检索、wheel 文件名 |
| `pylda` | 代码里的 import 名、源码目录名 |
| `ldavis` | 可视化前端的历史名，不是 Python 包 |

本文件是入口，管选路、口径与最小可跑代码。细节分在四份参考里，按需再读：

| 文件 | 内容 |
|---|---|
| `references/pmc.md` | 政策文本 PMC 的变量表、三法编码、合并、指数、曲面与信度的完整口径 |
| `references/plots.md` | 全部出图函数的对照表、统一参数、读图口径 |
| `references/errors.md` | 报错与症状速查全表 |
| `references/pitfalls.md` | 已知坑的完整清单 |

## 一、先判断该走哪条路

拿到需求先看输入是什么、要的产物是什么，再选路径。不要一上来就训练模型。

| 手上有什么 | 要什么 | 走哪条 |
|---|---|---|
| 原始文本 | 主题词、文档主题分布 | 第四节到第六节 |
| 已训好的 pylda 模型 | 交互页面、导出图 | 第六节 |
| BERTopic、Top2Vec、大模型聚类结果 | 评价、情感、地理、QCA | 第七节，先整理成矩阵 |
| 文档主题矩阵 + 情感标签 | 排序、融合诊断、情感结构 | 第八节 |
| 主题词 + 理论量表 | 构念得分、案例画像 | 第九节 |
| 原始文本 + fsQCA变量体系 | 原始量表编码、信度、复核 | 第十一节 |
| 条件变量 + 结果变量 | 必要性、真值表、三种解 | 第十一节 |
| 政策文本全文 + 自建维度表 | 二值编码、指数、九维曲面 | 第十二节 |
| 经纬度 + 主题或情感 | 空间自相关、热点、核密度 | 第十三节 |
| 要改中英文、字体、字号、配色、画布尺寸 | 统一主题设置 | 第三节 |
| 只想知道某个函数怎么传参 | 参数与返回结构 | 按函数名搜本文，或读 `references/plots.md` |

四条硬边界，越界就换工具：

- 本包不做情感推断。情感分与极性标签必须由外部给出，本包只做归并与统计
- 本包不做地理编码。经纬度必须由外部给出，`geo` 只负责落单元与统计
- 本包不做深度学习主题模型。BERTopic 那类结果只能接进来做后续分析
- `pmc` 不做维度自动发现、不做加权、不内置网络调用。维度是理论选择，等权是原模型口径，LLM 只接受调用者给的可调用对象
- `qca` 的编码层只输出原始量表整数，不输出模糊隶属度，也不把词典、人工、LLM 三种结果加权合成。包内不发网络请求，`llm_code` 只接受调用者给的 `backend`

## 二、安装与版本核对

```bash
pip install pylda-topic
pip install "pylda-topic[vis]"        # 出交互图，含 pandas scikit-learn numba pynndescent
pip install "pylda-topic[analysis]"   # assess construct qca pmc 出图，含 pandas scipy matplotlib
pip install "pylda-topic[sentiment]"  # 情感词云，含 analysis 与 wordcloud
pip install "pylda-topic[geo]"        # 地理统计与底图，含 shapely matplotlib
pip install "pylda-topic[geoall]"     # 再加 plotly，三维立方体用
pip install "pylda-topic[distributed]"# Pyro4 分布式
```

支持 Python 3.8 到 3.12。3.8 用 numpy 1.x，3.9 到 3.12 用 numpy 2.x，靠环境标记分派，源码另备 `_np1.c` 给 1.x 编译。装之前看 pip 解析结果，不要按 Python 版本号猜 numpy 版本。

`geo3d` 只装 plotly，单独装它不会有 shapely 与 matplotlib。要三维图请用 `geoall`。

### 版本核对

```bash
python -c "import pylda,sys;print(pylda.__version__, pylda.__file__, sys.executable)"
```

`pylda.__file__` 比版本号更有用：

- 路径在 `site-packages` 下，说明用的是已装版本
- 路径在某个源码目录下，说明 `PYTHONPATH` 命中了源码树
- 两者混用会出现“明明改了代码却不生效”

再取 PyPI 当前版本，`info.version` 已排除预发布与 yanked：

```bash
python -c "import json,urllib.request;d=json.load(urllib.request.urlopen('https://pypi.org/pypi/pylda-topic/json'));print(d['info']['version'])"
```

低于该版本才升级。升级后必须开新进程复验，同进程的 `import` 命中模块缓存，重导还是旧对象。

```bash
pip install -U "pylda-topic[vis]"
python -c "import pylda;print(pylda.__version__, pylda.__file__)"
```

拉源码树调试时把父目录放进 `PYTHONPATH`，不要放包目录本身：

```powershell
$env:PYTHONPATH='E:\pytorch深度学习\b自然语言处理'
& 'D:\Python38\python.exe' -c "import pylda;print(pylda.__file__)"
```

```bash
PYTHONPATH=/path/to/parent python -c "import pylda;print(pylda.__file__)"
```

## 三、主题层：语言、字体、字号、配色、尺寸

所有出图函数共用一层主题设置，中英文案、字体、字号倍率、配色、画布分辨率、网格与透明底都在这里定，不必逐图改 `rcParams`。

```python
import pylda

pylda.set_theme(lang='en', style='paper', scale=1.1, dpi=300)
with pylda.theme(lang='zh', fontsize=None):     # 临时覆盖，退出即还原
    fig, ax = pmc.plot_surface(scores, doc='S1')
pylda.reset_theme()                             # 回到模块默认
```

八个可设键：

| 键 | 默认 | 说明 |
|---|---|---|
| `lang` | `'zh'` | 出图文案语言，只认 `zh` 与 `en`，`中文`/`english` 这类写法会被归一 |
| `font` | None | 字体名，找不到时退回候选表与 matplotlib 默认字体 |
| `font_path` | None | 直接给 ttf 文件路径，绕过字体名查找，容器里只有字体文件时用 |
| `scale` | 1.0 | 整体字号倍率，调一档全图跟着变 |
| `style` | `'default'` | 配色与线宽，见下表 |
| `dpi` | 150 | 画布分辨率，存图时按它出像素 |
| `grid` | False | 是否铺浅网格，个别图有自己的 `grid` 参数，函数参数优先 |
| `transparent` | False | 存图时是否透明底 |

四套配色：

| 名称 | 用途 |
|---|---|
| `default` | 屏幕阅读与网页，分类色为 Okabe-Ito 色觉友好序列，连续量默认 viridis |
| `paper` | 黑白印刷与投稿，弱对比、细线宽 |
| `muted` | 低饱和，适合多图并排不抢视觉 |
| `dark` | 深色底，演示文稿用 |

优先级是函数参数 > `theme` 上下文 > `set_theme` 全局 > 模块默认。函数的主题参数默认都写 `None`，`None` 视为未指定，不会把全局设置覆盖成空值。

单个函数怎么接管全局：

```python
pmc.plot_pmc(index, lang='en', style='paper', fontsize=8, dpi=300,
             figsize=(6.2, 3.4), title='PMC index by policy')
```

常用底层工具，自写图时直接用，保证与包内图同一套观感：

| 函数 | 用途 |
|---|---|
| `pylda._style.font(size, weight, family, path, lang)` | 造 `FontProperties`，中文字体优先，字号乘 `scale` |
| `pylda._style.t(key, lang, *args)` | 取文案，缺键先试中文再退回键名，不因缺一条文案让整图失败 |
| `pylda._style.colors(style)` | 取某套配色的字典，13 个键含 `categorical`、`seq`、`div`、`ink`、`muted`、`faint`、`grid`、`panel`、`spine`、`line_w`、`grid_lw`、`radar`、`surface` |
| `pylda._style.decorate(ax, style, grid, spines)` | 统一收边，去上右框、刻度改零长、可选浅网格 |
| `pylda._style.colorbar(fig, mappable, ax, label, size, fraction, pad)` | 细长色条，标签可选中英 |
| `pylda._style.cfg(**kw)` | 合并本次调用的有效配置，调试时打印看当前生效值 |
| `pylda._style.has(key)` | 某文案键是否中英文都有 |

主题层不长期改 `rcParams`。图是函数返回后由调用方 `savefig` 的，`rcParams` 那时已经失效，所以字体一律逐文本挂 `FontProperties`，负号单独用 `ensure_minus` 临时处理。

## 四、语料准备

```python
import re
from pylda import corpora

texts = []                       # 每篇一个词列表
for doc in raw_docs:
    text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', ' ', doc)
    toks = [w for w in jieba.lcut(text) if len(w) > 1 and w not in STOP]
    if toks:
        texts.append(toks)

dct = corpora.Dictionary(texts)
dct.filter_extremes(no_below=5, no_above=0.5, keep_n=100000)
corpus = [dct.doc2bow(t) for t in texts]
```

口径要点：

- `no_below` 按文档频次，不是总词频。语料少于 200 篇时把 5 降到 2 或 3
- `no_above=0.5` 去掉超过一半文档都出现的词，这类词没有区分力
- 先用原始文本建词典再 `filter_extremes`，不要先截断再建，否则 id 会漂
- 词典与语料必须来自同一份 `texts`。中途补文档要重建或 `add_documents` 后重新 `doc2bow`
- 英文保留小写化与词形还原；中文不要去掉单字，除非已确认单字全是噪声
- 语料里混入空文档会让 `doc_lengths` 出现 0，气泡图的占比与共现统计都会被拉偏

## 五、建模

```python
from pylda.models import LdaModel

model = LdaModel(
    corpus=corpus,
    id2word=dct,
    num_topics=10,
    passes=30,
    iterations=100,
    chunksize=2000,
    alpha='auto',
    eta='auto',
    random_state=42,
    minimum_probability=0.0,
)
```

参数口径：

| 参数 | 建议 | 说明 |
|---|---|---|
| `num_topics` | 先按可解释性定候选集 | 不要只按困惑度选，LDA 困惑度随 K 单调变好 |
| `passes` | 正式跑 30 以上 | 低于 20 结果不稳，两次跑主题词差异明显 |
| `iterations` | 50 到 100 | 每轮 EM 的内部迭代，与 `passes` 不同 |
| `chunksize` | 2000 到 10000 | 影响内存与收敛速度，不影响最终分布的量级 |
| `alpha` | `'auto'` | 每主题一个先验，主题不均衡时比对称值好 |
| `eta` | `'auto'` 或 0.01 | 词先验，词表很大时用小值 |
| `random_state` | 固定 | 不固定则主题编号在两次运行间漂，图与表全部错位 |
| `minimum_probability` | `0.0` | 默认 0.01 会把小概率截断，文档分布行和不到 1 |

`minimum_probability=0.0` 必须显式给。可视化取矩阵时内部也用它，手工算文档分布时若用默认值，列会对不齐。

查看结果：

```python
for t in range(model.num_topics):
    print(t, [w for w, p in model.show_topic(t, topn=12)])
print(model.log_perplexity(corpus))       # 每词对数似然下界，不是困惑度
print(pylda.perplexity(model, corpus))   # 困惑度，等于 exp(-log_perplexity)
```

主题编号没有语义，只是训练顺序。写报告前用 `vis.prepare` 的 `topic.order` 或自行按占比重排，不要假设 T1 就是最重要的主题。

多核：

```python
from pylda.models import LdaMulticore

if __name__ == '__main__':                 # Windows 必需
    model = LdaMulticore(corpus=corpus, id2word=dct, num_topics=10,
                         passes=30, workers=3, random_state=42)
```

Windows 用 spawn 起 worker，会重新 import 主模块。入口不放在 `if __name__ == '__main__':` 下面，每个 worker 会重跑整套流程并再拉新 worker，进程数指数增长，几秒内打满所有核。worker 在父进程退出后也不一定回收，跑完先看进程表。

## 六、可视化：从模型到页面

### 6.1 一步出图

```python
import pylda.vis

html = pylda.vis.render_model(
    model, corpus, R=30, lang='zh',
    title='主题图谱', subtitle='语料 5942 篇，K=10',
)
open('主题图.html', 'w', encoding='utf-8').write(html)
```

`render_model` 只出气泡图，没有页签。要六个补充视图，必须显式取 `prepare_views` 的字典再传入：

```python
ttd, dtd, lengths, vocab, tf = pylda.vis.model_matrices(model, corpus)
data = pylda.vis.prepare(ttd, dtd, lengths, vocab, tf, R=30)
views = pylda.vis.prepare_views(ttd, dtd, vocab, tf, corpus=texts)
html = pylda.vis.prepared_data_to_html(
    data, viewer='plus', lang='zh', views=views,
    title='主题图谱', subtitle='语料 5942 篇',
)
```

高频错误：`views=True` 或 `views={}` 不会生成页签。`prepared_data_to_html` 只判断 `if views:`，真值会被原样塞进 `payload['extraViews']`，前端读到布尔值直接不渲染。必须传 `prepare_views` 返回的字典。

### 6.2 `prepare_views` 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `corpus` | None | 分词列表，共现网必需。传 BoW 时同时给 `id2word` |
| `max_docs` | None | 文档分布最多画多少篇，缺省不设限、全量绘制；显式给数才抽样，抽样数写进图注 |
| `top_terms` | 40 | 旧参数，保留兼容；未显式传 `global_terms` 时作为全局共现网节点上限 |
| `global_terms` | None | 全局共现网节点上限，缺省回落到 `top_terms`，默认 40；如 `global_terms=80` 可放大全局网 |
| `min_cooccur` | 6 | 边的最小文档共现次数 |
| `cloud_terms` | 60 | 每主题词云的词数 |
| `topic_terms` | 15 | 主题档共现网的每主题词数 |
| `npmi_min` | 0.05 | NPMI 下限 |
| `docmap_theta` | True | 是否把文档主题矩阵写进页面，导出文档×主题表要用 |
| `coherence` | None | 传 `topic_coherence_scores` 的结果，气泡图页签会显示一致性 |
| `time_slices` | None | 单模型分片演变的分段标签 |
| `n_slices` | None | 单模型分片演变的等分段数，开演变时缺省 4 段 |
| `stage_models` | None | 分阶段对齐演变的模型列表 |
| `flow_mode` | None | 给了就开演变；不给时按 `stage_models` 判 aligned 或 single |
| `with_flow` | None | 演变图默认不算，这项或 `flow_mode`、`stage_models`、`time_slices`、`n_slices` 任一项才出 |

一致性分数要先算：

```python
coh = pylda.vis.topic_coherence_scores(
    model=model, corpus=corpus, texts=texts,
    dictionary=dct, coherence='c_v', topn=20,
)
views = pylda.vis.prepare_views(ttd, dtd, vocab, tf, corpus=texts, coherence=coh)
```

`c_v`、`c_uci`、`c_npmi` 必须给 `texts`，`u_mass` 只吃 `corpus`。四种口径的数值不可比。

### 6.3 主题演变两套口径

单模型分片，主题身份固定，看强弱变化，画色带河流：

```python
views = pylda.vis.prepare_views(ttd, dtd, vocab, tf, corpus=texts,
                               flow_mode='single', time_slices=labels)
```

`time_slices` 是逐篇标签，不是时间轴刻度：长度必须等于文档数，按标签值分组，段序取标签首次出现的顺序。文档要先按时间排好，时间戳要归到年、季、月这类桶里再传，直接传精确时间戳会让每个唯一时间点各成一段。不给标签时按 `n_slices` 顺序切等篇数的块，同样以文档按时间排序为前提。

分阶段独立训练，看新生、消亡、分裂、合并，画桑基：

```python
models = [LdaModel(corpus=seg, id2word=dct, num_topics=8, random_state=42)
          for seg in stage_bows]
flow = pylda.vis.topic_flow(models, stage_corpora=stage_bows, labels=stage_labels)
views = pylda.vis.prepare_views(ttd, dtd, vocab, tf, corpus=texts,
                               stage_models=models, stage_corpora=stage_bows,
                               stage_labels=stage_labels)
print(flow['born'], flow['died'])
```

- 演变图默认不算，没给任何分片或分阶段参数时页面没有演变页签，`views['flow']` 是空骨架，列表长度为零、`mode` 为 None
- `with_flow` 或分片参数一给就照常出图，旧代码里读 `views['flow']['slices']` 的写法不会因为升级而报错
- 页签按数据出：没算演变就没有演变页签，没给 `corpus` 与 `term_frequency` 就没有共现页签
- 显式写 `flow_mode='aligned'` 却没给 `stage_models` 会抛 `ValueError`
- 匹配用主题前 60 个高频词的余弦，阈值默认 0.3
- 分阶段训练本身有漂移，K、阈值、种子都会改变生灭结论。换三个种子复核，只报三次都稳定的生灭
- 页面上这两张图固定按导出图区的 3:2 居中绘制，宽窗口两侧留白并描一圈细边框，窄窗口上下留白。导出的 PNG 本来就是 3:2，屏幕比例与导出比例因此一致，截图放进文档前不必再裁
- 单模型分片的各段占比之和恒为 1，分阶段对齐的各阶段独立归一，两者不能直接比数值

### 6.4 页面交互与导出

页面是单文件，JS 已内联，不联网也能开。气泡图之外还有六个补充视图，页签按实际算出的数据出现，全部齐备时是七个。除气泡图与词云图外，补充视图均支持悬停显示详情与高亮；共现网点击节点后聚焦该节点及其邻居，其余节点和边变灰；全局共现网底部带主题颜色图例。主题子网的悬停第一行写当前选中主题，词在全模型的最强主题不同时另列一行；全局网络悬停与图例按词的最强主题。

导出尺寸在当前版本是固定图区，不随浏览器窗口变：

| 页签 | 像素 | 说明 |
|---|---|---|
| 气泡图 | 3600×1902 | 左图区加右词表，右栏 520 逻辑像素 |
| 其余六页签 | 2512×1902 | 只导画布，2 倍像素 |
| 词云 | 每主题 2000×2000 | 画布 1000×1000，正文方格 848 见方 |

旧版本照抄容器尺寸，窗口一竖就导出 1500×2428 的竖长条，词云是 2800×1960 横画布里套 844 见方的方格，左右各 278 像素空白。0.2.12 起改为固定尺寸，遇到竖长图先查版本。

导出细节：

- 文件名取当前页签标题，非法字符替换为下划线，同名时系统加序号
- 词云页签一次点导出会按主题连续出 N 张，命名 `topic_<N>_wordcloud.png`，间隔 100 毫秒左右，浏览器可能要求允许多文件下载
- PNG 只保留标题、副标题与图形，图注与数据来源不进图
- 导出字号在屏幕档位基础上再放大 1.5 倍，图例最多五行，超出的主题不进图例但气泡仍在画布上
- CSV 跟页签走：气泡图是主题词表，相似度是 K×K 宽表，聚类是合并表，文档分布是文档×主题，演变是段×主题长表，共现是边表，词云是词频表
- 每张 CSV 在数据行后空一行，按当前界面语言附字段说明区，首列为字段名，次列为含义；程序读取时读到第一个空行为止，尾注不影响原数据区
- 界面中英切换覆盖工具栏按钮与悬停提示、静态文案、Canvas 图例与刻度、补充视图页签与说明、悬停提示框、导出 PNG 标题、CSV 字段说明；语料词条与用户自定义标签保持原样
- 演变图未传时间段标签时，载荷用 `autoSlices` 标记自动占位名，英文界面显示 `Stage N`，中文界面显示 `第 N 段`；传入 `stage_labels` 或 `time_slices` 后不改写用户标签

改了 `vis/js/` 下的 JS 或 CSS，必须重新生成 HTML 才生效。页面内联的是生成时的快照，直接刷新旧页面还是旧代码。验证改动要重跑生成脚本，不要只刷浏览器。

### 6.5 相似度、聚类、共现的口径

- `similarity.dist` 是 JS 距离，越小越近，聚类与气泡降维用它
- `similarity.sim` 是 1 减 JS 散度，越大越像，对角恒为 1，热力图读它
- 两者不可混用。也不要按本图最大距离再归一化，那会把极差很小的多主题全挤到 0 附近
- 主题相似度最低只到 `1 - ln2 ≈ 0.307`，因为完全不相交的分布距离是 `sqrt(ln2)`。图上没有 0 是定义决定的，不是数据缺失
- 层次聚类是平均连接，横轴为归一化合并高度。`cluster.merges` 能自下而上还原整棵树，步数恒为 K 减 1
- 文档分布用 UMAP 降到二维，颜色是主导主题，透明度是归属置信度。UMAP 需要 numba，首次调用编译较慢属正常
- 共现网分两档：主题档每主题一张子网，全局档一张网。全局档选词是七成频次加排他度、三成纯频次，避免全选专属词导致跨主题边归零
- 全局档选词只依据语料内部频次与主题区分度，不含外部标准词表或领域权威性评价，只能称为高频词或主题区分度加权词，不宜直接称为标准关键性指标
- 边权先算文档级 NPMI，全局档再叠 PPMI-SVD 余弦，按共现 0.55、语义 0.45 融合。余弦门限取固定下限与够共现词对余弦 30 分位的较大者
- 几十篇的小语料全局网天然稀疏，二十来词十几条边是正常结果，不要用参数硬撑密度
- 坐标由分组布局给出：组内成团，组间圆盘打包，再按像素半径做相切消解。全局档按词的最强主题分组，主题档按连通分量分组。只有跨组边的桥接词会挪到本组朝向邻居的一侧
- 布局不取随机数，同一输入坐标完全一致；节点半径为 `5 + 16 * sqrt(频次占比)`，与前端同一口径。判读坐标是否合理，看最近两圆的间距应约等于 `PAD_PX`，为负数就是压住了

## 七、接外部主题模型

`assess`、`construct`、`qca`、`geo`、`pmc` 都只吃矩阵与表，不吃模型对象。外部结果整理成矩阵即可接入。

```python
import numpy as np
from pylda import assess
import pylda.geo as geo

theta = model.probabilities_                    # n 行 k 列，行和未必为 1
if theta is None:
    theta = np.eye(k)[model.topics_]            # 退化补 one-hot

# 逐行核对软分配与硬编号是否一致，不一致就按 argmax 重排
hit = (theta.argmax(axis=1) == model.topics_).mean()
assert hit > 0.9, hit

names = ['T%d %s' % (t, model.get_topic(t)[0][0]) for t in model.topics_]
prof = assess.sentiment_profile(theta, polarity, topic_names=names)
rf = assess.rf_table(theta, polarity, topic_names=names, min_docs=10)
ut = geo.unit_table(theta, unit_ids, sentiment=polarity, topic_names=names)
```

接入检查清单：

- `probabilities_` 的列序与 `topics_` 编号不保证一致，必须逐行核对 argmax，命中率不过关就重排，不要猜
- 成员概率只在 `calculate_probabilities=True` 且 HDBSCAN 开了 `prediction_data` 时存在。为 None 时补 one-hot，保证行和为正
- 先剔除离群主题，不要编成“其它”混进分析。要保留就设 `keep_outlier=True` 并在报告里写明这部分文档是什么
- 主题名是 c-TF-IDF 代表词，不代表极性。名字叫“毛巾蓬松”的主题照样可能两成负面，极性一律看标签
- 主题不能当 QCA 案例。案例要换成人、地区或时段，否则条件变成“这个主题的负面率”，得到的是排序不是组态
- 条件与结果不能同源。结果取负面占比而条件里又有负面强度时，两者线性相关，解必然一致，等于自证
- 主题模型的文档主题矩阵可以直接当 PMC 的编码线索，但 `pmc` 的二级变量仍是二值，不要拿连续分布在中间截一刀当编码值

## 八、评价、排序与融合

### 8.1 选 K

```python
from pylda import assess

scan = assess.k_scan(corpus, dct, texts=texts, ks=range(3, 11),
                     passes=20, coherence='c_v', random_state=42,
                     holdout_ratio=0.2)
print(scan[['K', 'coherence', 'perplexity']])
k = assess.pick_k(scan, rule='tradeoff')
assess.plot_kscan(scan, pick=k)
print(assess.predictive_perplexity(model, holdout_corpus))
```

- 困惑度有两套口径。`assess.perplexity(model, corpus)` 或 `pylda.perplexity(model, corpus)` 是 `exp(-log_perplexity)`，`log_perplexity` 返回每词对数似然下界，含随 K×V 增长的 β 先验与变分熵项，只适合描述单个模型，不要横向比较不同 K；子集评估传 `total_docs`。`assess.predictive_perplexity(model, corpus)` 或 `pylda.predictive_perplexity(model, corpus)` 是保留集预测困惑度 `exp(-Σ n_dw log Σ θ_dk β_kw / 总词次)`，`k_scan` 的 `perplexity` 列走这个函数，`coherence` 在训练集上算；`holdout_ratio=0` 时在训练语料上算，只作诊断
- K 网格上每格重训一个模型，`passes` 是每格轮数。K 取 3 到 10、passes 取 20 合计十几秒，语料上千篇先压低 passes 试跑
- `pick_k`默认`rule='tradeoff'`，以一致性为主并纳入预测困惑度。记一致性最大值为\(C_{\max}\)、最小值为\(C_{\min}\)、困惑度最低值为\(P_{\min}\)，对候选K定义
\[
\ell_{C,K}=\frac{C_{\max}-C_K}{\max\left\{|C_{\max}|,\ C_{\max}-C_{\min},\ 10^{-12}\right\}},\qquad
\ell_{P,K}=\frac{P_K-P_{\min}}{P_{\min}},\qquad
L_K=\ell_{C,K}+w\ell_{P,K}
\]
取\(L_K\)最小的K，同损取较小K。`perplexity_weight`即\(w\)，缺省0.25，表示1%的相对一致性损失需要4%的相对困惑度改善抵消，一致性权重是困惑度的四倍。规则没有硬阈值；\(w=0\)退化为一致性最大，\(w\)越大越偏向困惑度最低；次优K一致性低1%而困惑度低20%时，0.01小于0.25×0.25，选次优K。两项损失相对各自最优值计算，Pareto被支配的K不会胜出。调偏好只调w，不要另设截断阈值
- `rule='coherence'`仍取一致性最大，`rule='elbow'`仍按收益递减拐点取K，两条旧规则行为不变。一致性峰值常落在语义重复的大K，elbow是形态假设下的启发式，三条规则给出不同K很正常。最终K要结合主题词可读性定
- elbow规则先按K排序再取最佳已见包络抹平局部回升，再做距离判定。预测困惑度不保证单调，局部回升可能来自抽样波动或欠收敛，不能一律判成未收敛；全程不降或整体上升时拐点不可辨认，函数给`RuntimeWarning`并退回一致性峰值
- 报告K时要同时给一致性、保留集预测困惑度与主题词样例，只给一个数没法复核
- `pick_k`的`tradeoff`会忽略一致性或困惑度非有限的行，困惑度还必须为正；没有共同有效行时抛`ValueError`。`perplexity_weight`须为非负有限数

#### 预测困惑度口径与边界

`assess.predictive_perplexity(model, corpus)` 与根包同名函数计算固定训练模型的保留集预测困惑度：

\[
\mathrm{PPL}=\exp\left[-\frac{\sum_d\sum_w n_{dw}\log\sum_k\theta_{dk}\beta_{kw}}{\sum_d\sum_w n_{dw}}\right]
\]

其中 `β = model.get_topics()` 按行归一化，`θ` 由 `model.inference` 在评估文档上推断并归一化，不含 `log_perplexity` 中的 β 先验熵项与 θ 变分 KL 项。

- **新旧口径不要混用**：`perplexity`、`k_scan` 旧文的 ELBO 变分困惑度、`PerplexityMetric` 与训练日志里的困惑度都含 β 复杂度项，只适合监控同一模型收敛；比较不同 K、不同训练轮数或不同超参时用 `predictive_perplexity`。`perplexity` 的返回值保持兼容，不改变上游 gensim 口径。
- **数据划分**：函数只评估，不拆分数据，不更新模型，也不重新训练 β。选 K 时把训练集与验证集分开，最终报告在未参与选择的测试集上再评估一次；不要把测试集反复用于调参。`k_scan` 默认按 `random_state` 划分 20% 保留集，`holdout_ratio=0` 时不划分，只在训练语料上算，数值偏乐观。
- **词典与 OOV**：保留集必须用训练词典编码，且不能更新词典。OOV 词在编码前按统一规则丢弃或映射，并报告保留集词覆盖率；不同模型必须使用同一 OOV 规则。函数只接收整数词编号，无法识别用错词典造成的编号错位，越界编号直接抛 `ValueError`。
- **可比性**：预测困惑度只有在同一保留集词袋、同一词典、同一分词、同一大小写与停用词处理、同一文档权重与同一 OOV 策略下才可跨 K 比较。换词典、换语料、换预处理或换词频口径后，绝对值不可比。
- **模型与表示**：支持 `LdaModel`、`LdaMulticore` 与已生成经典表示的 `EnsembleLda`。模型需实现 `get_topics`，并实现 `inference` 或 `get_document_topics`。`EnsembleLda` 未调用 `generate_gensim_representation`、主题数 K 与 β 行数不一致、γ 形状不对时直接抛错，不静默修补。
- **主题分布推断**：优先调用 `model.inference` 批量得到 γ 并归一化为 θ；没有 `inference` 时退回 `get_document_topics` 并显式传 `minimum_probability=0.0`，补齐未返回主题后归一化。`iterations`、`gamma_threshold` 与推断收敛程度会影响 θ，被比较模型应使用一致的推断设置并确保充分收敛。
- **数值与精度**：β 与 θ 统一提升到 float64，词似然用对数空间的 logsumexp 累加，避免概率下溢。模型训练为 float32 时，底数精度仍只有 float32，小于训练精度的差异不能当稳定结论。
- **β 归一化与零概率**：`get_topics()` 必须返回有限的非负 K×V 矩阵且每行和为正，函数会再按行归一化。允许行内出现零，不加平滑；正权重词在全部主题上的 β 都为零时返回 `inf`，不伪造一个下限。β 含 NaN、无穷、负值、全零行或退化维度时抛 `ValueError`。
- **空文档与零权重**：空文档跳过，不进入 θ 推断也不进入词数分母；零权重词项跳过，重复词编号先合并权重。语料为空、所有文档为空或全部词权重为零时抛 `ValueError`，避免 0 除与 NaN 静默传播。
- **非法词袋**：词编号必须是整数，支持 `int` 与 `np.integer`，拒绝 bool、浮点、负编号和越界编号；权重必须是有限非负实数，负权重、NaN、Inf 抛 `ValueError`。词袋项不是二元组时也抛 `ValueError`。
- **随机状态**：pylda 模型的 `inference` 会用 `random_state` 生成 γ 初值。函数在开始前保存 `RandomState` 状态并在结束或异常时恢复，不推进调用方随机序列，同样输入重复调用应得到同样结果；外部自定义模型若用别的随机源，要自行固定种子。
- **单主题与多主题**：K=1 时 θ 恒为 1，结果退化为词的预测概率倒数；K 较大时仍按主题求和再取对数，不先对主题概率做截断。`minimum_probability` 默认截断不会进入主路径，避免把小数主题概率丢掉后重新归一造成的偏差。
- **只看预测能力**：预测困惑度只衡量词预测概率，不衡量主题可解释性、主题区分度或业务含义。选 K 要同时看一致性、主题词可读性与人工判断，不能只取困惑度最低的一格。
- **随机训练波动**：固定种子重训时，同一 K 的模型仍可能在保留集上有波动。报告不同 K 或不同配置时给出多次重训在固定保留集上的均值与波动，不要用单次差值下结论。
- **口径变更**：新增函数与参数不改变 `perplexity`、`log_perplexity` 及 `PerplexityMetric` 的既有返回值；但 `k_scan` 的 `perplexity` 列默认改为保留集预测困惑度，不再是 `exp(-log_perplexity)`，`holdout_ratio=0` 时虽不划分数据，该列仍按预测口径计算。需要旧的变分下界困惑度时直接对模型调用 `assess.perplexity(model, corpus)`。

### 8.2 三指标排序

```python
polarity = assess.polarity_from_score(score, neutral_band=0.1)
rf = assess.rf_table(dtd, polarity, topic_names=names, weight='soft', min_docs=5)
scored = assess.weighted_score(rf, weights=(0.5, 0.3, 0.2))
stable = assess.weight_perturb(rf, n=23, topk=4, scheme='all')
assess.plot_priority(scored, topn=10)
```

三指标定义：

- R 是负面数比正面数，正面为零时靠 `eps` 保护，会得到很大的数而不是无穷
- P 是负面占该主题文档数
- F 是该主题文档占全语料

口径要点：

- `rf_table` 的 theta 给二维分布时按 argmax 硬分配，给一维整数标签时直接当硬分配。`weight='soft'` 按分布加权，概率接近时不会因 argmax 翻转归属
- `weighted_score` 的 min-max 只在传入的主题之间做。`min_docs` 过滤掉的主题会改变分母，新旧分数不可比
- 默认权重约束是 w1 大于 w2 大于 w3 且和为 1，不满足抛 `ValueError`。要试不合约束的权重把 `constraint` 设为 `None`
- `weight_perturb` 返回 dict，重点看 `report` 里的 `kendall_mean`、`kendall_p05`、`topk_min`、`reversal_max`，单组 spearman 说明力弱
- `scheme` 可取 `grid`、`dirichlet`、`interval`、`loo`、`all`。`loo` 逐个删指标并把权重按份额分给其余，删后顺序约束失效，此时只查非负不查大小
- `classify` 的分位阈值只是相对位置，不是管理标准，输出要连同切分点一起写

### 8.3 融合前提诊断

把 R、P、F 加权成一个综合分之前，先查四个前提。

```python
diag = assess.indicator_diagnostics(rf, weights=(0.5, 0.3, 0.2))
norm = assess.normalization_sensitivity(rf, weights=(0.5, 0.3, 0.2))
base = assess.fusion_baseline(rf, weights=(0.5, 0.3, 0.2))
assess.plot_fusion(base)
assess.plot_perturb(stable)
```

- `indicator_diagnostics` 返回 `corr_pearson`、`corr_spearman`、`vif`、`condition_number`、`dispersion`、`table`、`notes`。相关系数超 0.9、VIF 超 10、变异系数低于 0.1 都会在 notes 里点名
- 条件数按列 z 标准化后算。不标准化时量纲主导，随便一组指标都能上万，那个数没有意义
- `normalization_sensitivity` 逐种归一化重算排序。min-max、z-score、除以最大值、除以和都是逐指标仿射变换，同一方法用于全部指标时排序恒等，τ 为 1 是恒等式而非稳健证据。只有 rank、vector、log 会动排序
- `fusion_baseline` 把 weighted、equal、topsis、geomean、entropy、critic、single 各算一遍，两两比 Kendall。要单独取权重用 `entropy_weights`、`critic_weights`
- 报告分两句写：前提哪几条不满足，在满足的那部分上排序稳不稳。扰动稳但指标强相关、区分度低时，稳定只说明那个复合方向没变

### 8.4 象限与优先级

```python
grid = assess.ipa(importance, performance, labels=names)
assess.plot_quadrant(scored, label=True)
```

- `ipa` 与 `quadrant` 的第二轴默认越大越好。绩效用负面率时要传 `higher_y_is_better=False`，否则象限语义全部反过来
- 重要性常取 F 或综合分，绩效常取 P 的补。两者量纲不同，象限切分用均值或中位数，不要混用绝对阈值
- 不提供 KANO。标准 KANO 要正反向两道题交叉判定，单条评论的星级只能给满意度分布

## 九、情感结构

### 9.1 先把外部分数映射到统一尺度

本包连续情感分统一到 0 到 1、中性 0.5，标签统一成 1、0、-1。

```python
from pylda import assess

unit = assess.normalize_sentiment(score, source='auto', target='01')
back = assess.normalize_sentiment(unit, source='01', target='neg11')
scale = assess.detect_sentiment_scale(score)
```

- `detect_sentiment_scale` 按最小与最大值判区间：有负值为 neg11，不超过 1 为 01，再往上是 1_5、0_10、0_100。同时有负值又超过 1、或低于 -1 时不猜，报错要求显式给 `source`
- `normalize_sentiment` 是仿射变换，不改变分布形状，拟合、KS 与秩相关不受影响。受影响的是正负占比这类依赖中性点的量
- `geo.unit_table` 的 `sentiment_threshold` 是正负分界而非对称半宽，缺省自动取：全非负取 0.5，有负值取 0，实际值在 `attrs['sentiment_threshold']`。给 0 到 1 的分数又传 0.5 以下的阈值，负向占比会被算成零
- `fit_sentiment_dist` 的 `bounds` 跟定义域走，-1 到 1 的数据传 `bounds=(-1.0, 1.0)`
- `plot_sentiment_hist` 只收 0 到 1，越界时报错并提示先映射

### 9.2 主题情感画像

```python
prof = assess.sentiment_profile(dtd, polarity, topic_names=names, weight='soft')
test = assess.sentiment_test(prof)
trend = assess.sentiment_trend(dtd, polarity, dates, topic_names=names, freq='Q')

assess.plot_sentiment_cloud(texts, polarity, panels=('neg', 'pos'))
assess.plot_sentiment_hist(score, fit='auto', neutral_band=0.1)
assess.plot_topic_pie(prof)
assess.plot_sentiment_diff(prof, test=test)
assess.plot_sentiment_trend(trend, rolling=3)
assess.plot_polarization(prof)
```

`sentiment_profile` 返回列：`topic`、`name`、`n`、`pos`、`neg`、`neu`、`pos_rate`、`neg_rate`、`neu_rate`、`net`、`polar`、`mean_score`、`enough`。

- 净情感是正负占比之差，`weight='soft'` 按分布加权
- 软权重下主题内极化度没有定义，`polar` 列直接是 NaN。要读极化度就转硬分配，不要拿 NaN 当归零
- `polarization` 的分母按标签体系取，`neutral` 为 None 时二类、否则三类，不看样本里是否出现中性。要二类口径就传 `neutral=None`，两种口径的数值不要混着比
- 净情感接近零不等于口碑平稳，可能正负各半。这类主题要看 `polar`，散点右上角才是口碑差且分裂
- `sentiment_test` 可吃 profile，也可吃 `sentiment_cross` 的结果。看 `cramers_v` 与 `small_cell_share`，后者超 0.2 时 V 偏高，只当方向看
- `sentiment_trend` 的时间列可以是日期字符串也可以是数值。日期按 `freq` 分箱，数值走等宽分箱，期标签压成 P1 到 Pn，原边界在 `attrs['bins']`
- 一维硬标签按 max 加一推断主题数。分片重跑或多期切片时，某期缺掉最后一个主题编号会算少，此时传 `num_topics` 定住
- `plot_sentiment_diff` 返回两个轴，左边百分比堆叠条、右边标准化残差热力图。残差才说明差异落在哪一格，卡方只说明整体相关
- `plot_sentiment_trend` 的 `rolling` 为奇数时平滑对称，`min_periods` 固定为 2，首末两期用两期均值补，端点不会断线
- `plot_topic_pie` 的 `topics` 按主题名或行位置挑主题，`ncols` 定列数，`min_docs` 大于一时真正滤掉样本不足的主题，不只是标注
- `plot_sentiment_cloud` 依赖 wordcloud，属 `sentiment` 档 extras。缺库时抛 `ImportError` 并给安装命令，不返回空图

### 9.3 分布拟合

```python
table = assess.fit_sentiment_dist(score, criterion='aic', pool='default')
print(table[['dist', 'k', 'aic', 'bic', 'ks', 'p']])
```

- `plot_sentiment_hist` 的 `fit` 默认 auto，按 criterion 在候选池里选优。传 None 不画曲线，传具体分布名只拟合该分布，`normal` 与 `gaussian` 会映射到 scipy 的 `norm`
- 候选按 `pool` 分四档：`core` 五个 beta、截断正态、反正弦、均匀、正态；`bounded` 六个加 Johnson SB、三角；`default` 十二个加对数正态、伽马、指数、韦布尔、偏态正态；`extended` 十七个再加卡方、逆伽马、t、拉普拉斯、逻辑
- 有界族的 loc 与 scale 钉在定义域上，右偏族只钉左端到零，被固定的参数不计自由度
- 泊松与二项这类离散分布传进来直接报错，不会混进拟合表
- 数据来自某个分布不等于它被选中。四百条 beta 分数上韦布尔的 AIC 低一两个点属正常波动，报告写选中项与次优的差值，不要硬说数据服从某分布
- 双峰数据用单峰分布硬拟合时 KS 必然显著，p 接近 0 是模型选错不是代码出错。按极性拆开分别拟合通常就能对上
- 样本少于 20 条时 `attrs['note']` 会标出拟合优度只作参考

## 十、构念映射

把主题按理论量表归到构念，再聚合到案例。

```python
from pylda import construct

topics = [model.show_topic(t, topn=30) for t in range(model.num_topics)]
mapped = construct.seed_mapping(topics, lexicon, topn=30, min_share=0.3, soft=True)
names = construct.label_topics(topics, lexicon)
prob = construct.dim_scores(dtd, mapped['matrix'], dims=mapped['dims'], normalize=True)
scores = construct.case_scores(prob, case_keys, valid=mask, scope='both', threshold=0.4)
quality = construct.mapping_quality(mapped['table'], topics, lexicon, mapped['matrix'])
construct.plot_mapping(mapped['table'], mapped['matrix'], mapped['dims'])
construct.plot_radar(scores, dims=mapped['dims'], labels=cases)
```

标准流程：

1. 定量表。每个构念写出 8 到 20 个代表词，词要来自语料实际出现的词
2. `seed_mapping` 算种子映射。`soft=True` 填份额，`False` 每行至多一个 1
3. 人工判读 `mapping_quality` 的 `low_margin`，这些主题的归属没有明显优势，必须逐个看主题词再定
4. `dim_scores` 用 `theta @ matrix` 得到文档级构念强度。`normalize=True` 时行归一到一，得到份额
5. `case_scores` 按案例聚合，`scope` 取 `full`、`valid`、`both`，`both` 时列名带 `_full` 与 `_valid`
6. 出热力图与雷达图，检查构念区分度

口径要点：

- `topics` 每个元素是 `[(词, 概率)]`。给纯词列表时权重按 1 计，份额退化成命中比例
- `matrix` 行是主题、列是构念，行数必须等于 `dtd` 列数，列数必须等于 `dims` 长度
- 硬映射每行至多一个 1，其余为 0。软映射填份额，行和可能小于 1，未命中的概率质量不分配
- `dim_scores` 的 mean 与 share 不能混用。`case_scores` 的 `scope='full'` 与 `'valid'` 列名不带后缀，`'both'` 带后缀，取列前先看 `attrs['scope']`
- `coverage` 是案例层覆盖率，与 `case_scores` 的均值不是同一件事
- `plot_mapping` 的 y 轴标签取 `table['topic']`，行序必须与 matrix 一致。零格也要写 0.00 并上色，留白只说明未命中，看不出是零还是漏画
- `plot_radar` 传 `case_scores` 的 mean 列，值域是原始强度不是份额，跨案例比较前先确认口径。构念名可用 `label_width` 折行、`rpad` 放大半径上限
- 构念效度不能只靠映射份额。要做区分效度就另外算构念间的相关，本包不提供验证性因子分析

## 十一、模糊集组态

```python
from pylda import qca

cond = qca.calibrate_frame(raw, anchors={'资源': (1, 3, 5), '交通': (1, 3, 5)})
out = qca.calibrate(raw['绩效'], anchors=(1, 3, 5))
nec = qca.necessity(cond, out)
tt = qca.truthtable(cond, out, freq=1, incl=0.85, complete=True)
cx = qca.minimize(cond, out, freq=1, incl=0.85, solution='complex')
inter = qca.minimize(cond, out, freq=1, incl=0.85, solution='intermediate',
                     directional={'资源': 1, '交通': 1})
pars = qca.minimize(cond, out, freq=1, incl=0.85, solution='parsimonious')
core = qca.core_conditions(pars, inter)
```

### 11.1 内容分析编码层

fsQCA 的编码与校准分两层。`codebook` 定义原始量表，词典法、人工编码、LLM 编码只往长表写原始整数与证据，校准另由 `calibrate_coded` 完成。

```python
import pandas as pd
from pylda import qca

book = qca.codebook({
    'digital': {
        'role': 'condition', 'kind': 'ordinal', 'max_value': 2,
        'definition': '数字化建设推进程度',
        'rubric': {0: '未涉及', 1: '单点应用', 2: '系统部署'},
        'terms': ['数字化', '数字平台'], 'excludes': ['仅提信息化规划'],
        'example_high': '建设统一数字平台', 'example_low': '未涉及数字化',
        'lexicon_cutpoints': (1, 2), 'anchors': (0, 1, 2),
    },
    'performance': {
        'role': 'outcome', 'kind': 'ordinal', 'max_value': 2,
        'definition': '绩效目标明确程度',
        'rubric': {0: '未提绩效', 1: '有要求无量化', 2: '有量化指标'},
        'terms': ['绩效'], 'example_high': '满意度提升至95%',
        'example_low': '未提绩效', 'lexicon_cutpoints': (1, 2),
        'anchors': (0, 1, 2),
    },
})
lex = qca.lexicon_code(texts, book)
man = qca.manual_sheet(book, list(texts), coders=('h1', 'h2'))
# 人工填完 raw_value 与 evidence 后
chk = qca.manual_check(man, book, texts=texts)
llm = qca.llm_code(texts, book, backend, runs=2, verify=True)
long = pd.concat([lex['long'], man, llm['long']], ignore_index=True)
review = qca.coding_review(long, book, reference='manual')
raw = qca.to_raw_matrix(long, book, method='manual')
cal = qca.calibrate_coded(raw, book, avoid_half='lower')
cond = cal[book.attrs['condition_ids']]
out = cal[book.attrs['outcome']]
```

口径要点：

- codebook 必须恰好一个 `outcome`，至少一个 `condition`，条件不超过 10 个；`kind` 只接受 `binary`、`ordinal`、`count`。有序变量必须有 `max_value` 与覆盖全部等级的 `rubric`，`anchors` 严格递增，`lexicon_cutpoints` 长度等于量程跨度且为严格递增正整数
- 结构性错误抛 `ValueError`；缺词表、排除项、正反例、锚点写进 `book.attrs['issues']`，只用人工编码时不必强填词典。`book.attrs['schema_hash']` 绑定变量定义与量表，跨批次比较前先核对
- 长表列为 `qca.CODING_COLUMNS`，`method` 取 `lexicon`、`manual`、`llm`，`raw_value` 是原始量表上的可空整数，没有模糊隶属度列
- 词典法做 NFKC 归一、空白折叠、长词优先、占用区间不复用、英文数字边界检查；二值记命中，计数记非重叠次数，有序按切点映射。不处理否定、反讽与隐含语义
- `manual_sheet` 按编码者分开生成空白骨架，`manual_check` 检查重复、缺行、未填、正等级缺证据、证据回原文与编码者数。`final`、`adjudicated`、`adjudicator`、`referee`、`裁决`、`终审` 是裁决者，收矩阵时优先
- `llm_code` 调 `build_coding_prompt` 让模型只输出原始整数与逐字证据；`parse_coding_output` 解析代码围栏与裸数组，`validate_coding_items` 查未知编号、重复、非整数、越界、正等级缺证据、置信度。`strict=True` 时不合格或缺失变量直接抛错
- 证据逐条回原文校验，找不到的标 `verified=False` 并写进 `note`，记录保留在长表并进复核队列。零值证据可空，若给了原文否定表述也回验；编造的证据会被标出
- `llm_coding_stability` 只在同一格多轮采样时算稳定率，单轮整体稳定率是 NaN，不是 1.0
- `coding_review` 只对独立人工编码者算内部 alpha，二值与有序用 ordinal 距离，计数用 interval 距离，默认排除裁决者；机器对参照报精确一致率、相差不超过 1 比例、MAE、偏差、一致性 alpha，二值另报精确率、召回率、F1。复核队列汇总缺失、人工不一致、机器分歧、模型多轮不稳、证据未校验、置信度低与平票
- `to_raw_matrix` 对多编码者或多轮取多数决，平票留缺失并记入 `attrs['ties']`；`fill` 缺省不补，显式补值记 `attrs['filled']`
- `calibrate_coded` 按 codebook 锚点校准：有界量表按理论量程归一，不按样本极值归一；计数变量用锚点与观察极值的并集。缺失保持 NaN，进真值表前先处理。`avoid_half` 默认 None 保持旧行为，取 `lower`/`upper` 或 0 到 1 之间具体值时只替换恰好 0.5 的格

标准流程：

1. 定条件与结果。结果不能由条件线性合成，案例数至少是条件数的四倍
2. 三锚点校准，完全隶属、交叉点、完全不隶属，必须严格递增
3. 必要性检验，同时看正向与否定，一致性不低于 0.9 且 RoN 不低于 0.5
4. 真值表，看组态一致性与 PRI，PRI 低的组态即使一致性过线也不能算结果成立
5. 求三种解：复杂解、中间解、简约解。中间解必须给方向性期望
6. 核心条件取简约解与中间解的交集，报告要同时给三种解与核心条件

口径要点：

- 锚点顺序是完全不隶属、交叉点、完全隶属。写反直接报错
- 原始值越出 0 到 1 会先做 min-max，锚点含义随之改变，`attrs['scaled']` 为 True。这时锚点是在缩放后的尺度上取的，报告里要说明
- `calibrate_frame` 的 anchors 可以是共用三元组，也可以是 `{列名: 三元组}`。结果表的 `attrs['calibration']` 记下每列实际锚点，必须随结果一起报
- 缺省锚点走各列 5、50、95 分位。条件离散或大量取零时三个分位会撞在一起，锚点不严格递增，`calibrate` 抛 `ValueError`。先把列线性缩放到 0 到 1 再传固定锚点 `(0.05, 0.5, 0.95)` 可以绕开，代价是锚点变成相对位置，论文里要换回量表刻度
- `necessity` 默认同时检验条件的否定，标签前加 `~`。只看正向会漏掉缺席才必要的情形
- `truthtable` 的组态一致性用模糊隶属度算，不是先二分再算。`complete=True` 补齐未观察组态，便于看余项总量
- `minimize` 的 `solution='intermediate'` 不给 directional 时不报错，`actual_solution` 记为 complex，`diagnostics.note` 写明原因并发出 `RuntimeWarning`。要真中间解必须显式给方向性期望
- 简约解把全部未观察组态当无关项，结果最简但最容易过拟合。核心条件取简约解与中间解的交集，两者都要先算出来
- 条件数上限为 10，超过抛 `ValueError`。4 到 6 个是常见规模
- 三种解的 `terms` 里 pattern 由 0、1、- 组成，顺序与条件表列序一致。条件列改了顺序，pattern 的解读跟着变
- `solution_membership` 用模糊并交算每条解的隶属度，可用来画解的散点
- 0.2.11 修过一个最小覆盖的支配消解缺陷：两个素蕴含项覆盖同一组正目标时互相支配、双双被删，`cover` 清空后抛 `ValueError: max() arg is an empty sequence`。0.2.11 起等价项按字典序保留一个。遇到这个报错先升版本，不要改数据绕过
- `plot_xy` 把一致性、覆盖度、一致区例数与条件高且结果高的例数写在小图标题里，x 接近 0 那一列的点不会被遮。多面板传 `quadrants=False` 关掉四角注记
- `plot_solution` 按解隶属度 0.5 分实心与空心，图例置于坐标区右下方，解项清单列在图下方左侧，`terms_max` 控制列几项。两张图按扁比例出图，方形画布会留出大片空三角

## 十二、政策文本 PMC

PMC 指数模型把政策文本拆成两级变量：一级变量是评价维度，二级变量取 0 或 1，一级得分是该维下二级变量的算术平均，指数是各一级得分之和。九个一级变量按列填入 3×3 方阵，就是常见的二维与三维曲面图。

`pmc` 只固化五条规则，其余留给研究设计：维度自建、二级变量可多可少、等权、按列填充、缺失照实记录。原文献的十维测的是政策建模类论文的质量，直接搬来会把“有没有用某个模型”当成“政策有没有某性质”，不要照抄。

### 12.1 三种编码法的分工

三种方法共用一个长表结构，以文档乘二级变量为格，`method` 列区分来源，`measure` 列区分“有没有提到”与“支持还是反对”。合并、比较、复核、信度全部只认这张长表，换方法不必换下游代码。

| 方法 | 能做什么 | 失效在哪 | 定位 |
|---|---|---|---|
| 词典法 | 可复现、可审计、成本近零、能给出命中位置 | 反讽、条件句、省略，同一表述在不同语境下含义相反 | 打底、全量初筛、敏感性分析 |
| 人工编码 | 唯一能判语境，能给出效度证据 | 成本高、编码者漂移、无法全量 | 建金标准、校准词表、复核机器分歧 |
| LLM 编码 | 读得懂语境且能全量跑 | 不可复现与幻觉，尤其会编出像原文的句子 | 扩样本、预标注，前提是证据回原文校验 |

互补机制有四条：

1. 词典给 LLM 做边界。词表全样本零命中的变量，往往说明判据写得太抽象，先改判据再看模型输出
2. LLM 给词典做扩词。模型命中的表述而词表没有，是人扩充词表的候选，不必全量人读
3. 人工只裁分歧。词典与 LLM 相反的格、LLM 多轮不稳的格、证据回原文找不到的格，这三类进复核队列，其余由机器定案并留痕
4. 分层报信度。人工内部用 Krippendorff alpha，机器对人工用精确率、召回率与 F1，两套数字分开写

### 12.2 三层解耦：缺哪一种方法都能往下走

编码层缺哪一种方法，只影响那张表缺一种来源。合并、指数与曲面只认矩阵，所以：

| 手上有什么 | 能不能出指数与曲面 | 怎么做 |
|---|---|---|
| 三法都有 | 能 | `consensus` 三法合并，`review_queue` 抽分歧复核 |
| 只有词典 | 能 | `to_matrix(long, method='lexicon')` 直接进 `score_table` |
| 只有人工 | 能 | `to_matrix(long, method='manual', coder='c1')` 或先 `manual_check` |
| 只有 LLM | 能 | `to_matrix(long, method='llm')`，建议同时报 `llm_stability` |
| 词典加人工 | 能 | `compare` 报机器对人工，矩阵取 `method='consensus'` 或人工 |
| 词典加 LLM | 能 | `review_queue` 挑分歧，矩阵取 `method='consensus'` 且 `tie_break='nan'` 留缺失 |
| 人工加 LLM | 能 | `compare` 报一致性，人工为参照 |

缺方法不是错误，是这批数据没做那一步。`to_matrix` 的 `fill` 缺省保留缺失，不静默补零，补零会把“没判”写成“没提及”，指数随之下移且无法追溯。缺失会一路带到 `score_table` 的 `complete` 列与 `imputed` 计数。

只有一级变量表也能先跑通全流程：变量表校验只看结构与边界，不看有没有词表，先用空词表占位、靠人工或 LLM 出值即可。

### 12.3 最小可跑链路

```python
import pandas as pd
from pylda import pmc

schema = pmc.variable_table(SPEC, min_sub=3, strict=True)   # SPEC 是 {维度: {二级变量: {字段: 值}}}
lex = pmc.lexicon_encode(texts, schema, doc_ids=doc_ids)     # 词典法，返回 long、hits、coverage
sheet = pmc.manual_sheet(schema, doc_ids, coders=('c1', 'c2'))
sheet = pmc.manual_check(sheet, schema)                      # 填完再查，值为1必须有证据句
llm = pmc.llm_encode(texts, schema, backend, runs=2, verify=True)

pooled = pd.concat([lex['long'], sheet, llm['long']], ignore_index=True)
matrix = pmc.consensus(pooled, rule='majority', tie_break='manual', schema=schema)['matrix']
scores = pmc.score_table(matrix, schema, missing='zero')
index = pmc.pmc_index(scores)
graded = pmc.grade(index, scale='0-1')
grid = pmc.surface(scores, order=schema.attrs['var_order_dims'] if 'var_order_dims' in schema.attrs else None)
```

出图七张，各管一件事：

```python
pmc.plot_scores(scores)                       # 文档乘维度热力图，一次看全样本
pmc.plot_pmc(graded)                          # 指数条形，条按分级着色
pmc.plot_surface(scores, doc='S1')            # 单份文档的 3×3 二维曲面
pmc.plot_surface3d(scores, doc='S1')          # 同一份文档的三维曲面，左栏带九维分表
pmc.plot_radar(scores, doc='S1', values=True) # 九维雷达，看形状
pmc.plot_radar_compare(scores, docs=['S1', 'S2'])  # 多份政策叠在一张雷达图上对比维度
pmc.plot_compare(cmp['table'])                # 机器对参照的精确率召回率F1
```

口径要点：

- `surface` 与 `plot_surface3d` 必须恰好九维。维度不是九个时先用 `compare_dimensions` 看形状，不要硬塞；十维体系可把九个可视化维度传给 `order`、全部十个维度传给 `total_order`，隐藏的第十维不进入曲面与分表，但仍计入副标题与分表里的指数等级
- `plot_surface3d` 默认形态自带九维分表、指数等级副标题与面板编号，九个格点始终挂维度编号；`labels` 缺省跟随拼版，单图不写分值、拼版写明；`table=False` 关分表嵌子图，`faceted=True` 出多文档拼版并返回轴列表；维度行可用 `footer_size`、`footer_color` 直接控制，带分表时排在左栏分表下方，否则放图底，窄画布自动折行居中
- 多份政策比较维度差异用 `plot_radar_compare`，一份政策一条曲线，自动分配分类颜色、实线虚线点划线点线与顶点标记，自建画布时图例在圆下方横排居中列出政策；`docs` 缺省取全部，传未知编号报错，`fill` 缺省关闭避免叠色遮线
- `plot_scores` 轴下 `X1` 到 `X9` 对照行默认接近基准字号、取主文字色并按轴宽折行居中，不需要外部按 `X1 ` 查找文本后处理；字号与颜色用 `footnote_size`、`footnote_color` 指定，旧调用仍兼容
- 九维顺序按列填充，`order` 跨批次必须显式给，缺省用得分表里的出现次序只适合同一批数据
- `grade` 一律先换成比值再比阈值，因为九维得 4.5 与十二维得 6 都是“一半维度提到”，按绝对分分级会把维度多的政策系统性抬高
- `surface_gap`、`polarity`、`concavity` 分别回答判别力度、方向、中心是否塌陷，`surface_summary` 把三项与指数并成一张表
- `compare` 是单向的，truth 是参照，machine 是待评。单看一致率会被正例稀少掩盖，必须同时给精确率与召回率
- `llm_encode` 的 backend 是普通可调用对象，签名 `backend(messages, temperature=..., json_mode=...)`，返回回复字符串或已解析字典。凭据从环境变量或 `.env` 读，不进代码

完整参数、字段与读法见 `references/pmc.md`，可跑示例见 `examples/15_PMC人工编码.ipynb`、`examples/16_PMC大模型编码.ipynb`、`examples/17_主题模型接PMC.ipynb`。

## 十三、地理分析

```python
import pylda.geo as geo

units = geo.fetch_units(510100, full=True, as_frame=True)   # 成都，含区县边界
coords = np.asarray(df[['lon', 'lat']].values, dtype=float)
hit = geo.assign_units(coords, units)
topic = geo.topics_from_model(model, corpus)[0]
table = geo.unit_table(topic, hit['unit_id'].values,
                       sentiment=score, all_units=units['unit_id'].tolist())

cent = geo.unit_centroids(units)
w = geo.weights_knn(cent[['x', 'y']].values, k=6)
mi = geo.morans_i(table['topic_0'].values, w, permutations=999)
gi = geo.getis_ord_gi(table['topic_0'].values, w)
table['z'] = gi['z']
fig, ax = geo.plot_choropleth(table, units, 'topic_0', annotate=True)
```

标准流程：

1. 取边界。`fetch_units` 按行政区划代码拉 GeoJSON 并缓存，或 `read_units` 读本地文件
2. 点位落单元。`assign_units` 的 coords 是 n 行 2 列，经度在前，默认 `intersects`、取第一个命中
3. 聚合到单元。`unit_table` 给主题强度、情感均值、文档数。没有样本的单元是空值不是 0
4. 建空间权重。`weights_knn` 或 `weights_radius` 都按球面距离，`row_standardize` 行标准化
5. 全局与局部统计。Moran's I 是一个数，Gi* 是每单元一个数
6. 核密度。`kde_grid` 返回米制与经纬度两套坐标
7. 出图。染色图、热点图、面板、核密度、矩阵、堆叠、桑基

口径要点：

- 空间统计的对象是单元，不是原始点位。先 `unit_centroids` 取代表点再建权重，拿文档坐标直接建权重会和单元表行数对不上
- `unit_table` 里没有样本的单元是空值。Moran 与核密度会把 0 当真实低值，送进统计前自行决定剔除还是插补
- `morans_i` 的 I 与 `getis_ord_gi` 的 z 口径不同，前者全局一个数，后者每单元一个数。热点图用后者，别拿 I 画分级
- `getis_ord_gi` 是 Gi*，含自身，权重对角补到 1。k 不要接近样本量，否则局部统计量退化成全局平均
- `classify_hotspot` 按 z 与显著性切成热、冷、不显著。`emerging_hotspot` 只比首末两期，中间波动不看
- `kde_grid` 的 `cell_size` 与坐标同单位，经纬度就给度，`bandwidth_m` 始终按米
- `kde_grid` 同时返回米制 `x`、`y` 与经纬度 `lon`、`lat`。`plot_kde` 的 `coords` 默认 `lonlat`，叠行政底图必须保持默认；传 `xy` 会与底图差三个数量级，底图被压成原点附近一点，图变成一整块纯色
- `plot_choropleth` 遇到表里有多期会直接报错，用 `time` 指定一期；多期对比改用 `plot_panels`，色标跨面板统一
- `plot_choropleth` 的 `annotate=True` 才标数值，`annotate_min_area` 过滤小面，避免小区县的字叠在一起
- `plot_choropleth` 的 `aspect='equal'` 保持地理比例，改 `'auto'` 会把地图拉伸变形
- 出图中文字体走主题层，`pylda.set_theme(lang='zh')` 即可，`geo.use_chinese_font()` 仍保留作为兼容入口
- `text_ink` 按背景亮度自动选黑或白字，热力图与染色图标注都用它
- 边界文件不随包分发。中国行政边界对外发布涉及审图合规，用标准地图服务的基础底图并标注审图号，来源与许可见 `geo/DATA_SOURCES.md`
- `align_topics` 与 `match_topics` 用于跨模型主题对齐，前者按向量余弦，后者按词表重叠。对齐阈值要写进报告

## 十四、报错与症状速查

最常见的一批，全表见 `references/errors.md`：

| 症状或报错 | 原因 | 处理 |
|---|---|---|
| `ModuleNotFoundError: No module named 'umap'` | 缺 vis 依赖 | `pip install "pylda-topic[vis]"` |
| `ImportError: wordcloud` | 缺情感词云依赖 | `pip install "pylda-topic[sentiment]"` |
| 中文显示成方块 | 字体没落到文本对象上 | `pylda.set_theme(lang='zh')`，或自传 `_style.font()` |
| `TypeError` 提示未知的主题参数 | `set_theme` 拼错键名 | 键只有 lang、font、font_path、scale、style、dpi、grid、transparent |
| `LdaMulticore` 卡死、进程暴涨 | Windows spawn 重跑主模块 | 入口放进 `if __name__ == '__main__':` |
| `import pylda` 拿到旧版本 | 同进程模块缓存，或 `PYTHONPATH` 指错 | 开新进程，打印 `pylda.__file__` 核对路径 |
| PMC 曲面报维度数不是九 | `surface` 只收九个一级变量 | 用 `plot_scores` 看全维度，或重设维度表 |

## 十五、交付前检查清单

出图类任务：

- 主题编号与主题名的对应表单独存一份，图里用编号，报告里用名字
- 每张图的口径写进图注：样本量、K、阈值、归一化方式、时间范围
- 导出图检查分辨率与留白，别把竖长图直接塞进文档。主题层已统一 `dpi=150`，投稿改 `pylda.set_theme(dpi=300, style='paper')`
- 词云按主题单出，不要把 20 个主题拼成一张 5×4 的大图，字号会小到不可读
- 中文图检查字体，缺字会显示成方块且不会报错
- 中英双语报告要出两套图而不是在图内混排，混排会碰到拉丁字形与中文字形不一致

分析类任务：

- 排序报告要给三指标原值、权重、归一化方法与扰动区间
- 融合结论要分两句：前提是否满足，满足的部分排序是否稳
- 情感报告要写明极性来源与中性带，软硬权重不能混
- QCA 报告要给三种解、核心条件、每组态的一致性与 PRI、频次阈值；用了编码层时另报 codebook 哈希、三法覆盖率、人工内部 alpha、证据未校验格数与复核队列处理结果
- PMC 报告要给变量表全文、三种方法各自覆盖率、合并规则、缺失格数与处理方式、分级阈值与维度数
- 地理报告要写单元数、权重构造、是否行标准化、置换次数、边界来源与审图号

## 十六、坑

高频的几条，全表见 `references/pitfalls.md`：

- `LdaMulticore` 在 Windows 上用 spawn 起 worker，会把主模块重新 import 一遍。自写脚本必须把入口放进 `if __name__ == '__main__':`
- `vis.__version__` 仍是 3.4.1，那是上游 LDAvis 的版本号，不是 pylda 的版本。判断包版本用 `pylda.__version__`
- import 时会把本 skill 同步到 `~/.agents/skills/pylda`，设环境变量 `PYLDA_NO_SKILL=1` 可关闭。同步判据只有版本号，改了 SKILL.md 但没升版本时，已装同版本的机器不会覆盖，需要 `pylda._skill_install.install(pylda.__version__, force=True)` 重写
- 主题层只改自己的状态，不动 `rcParams`。想让第三方库的图也跟着变字体，要自己设 `rcParams`，不要指望 `set_theme`
- `pmc` 的缺失一路保留到指数层。看到 `complete=False` 先查是哪些格没编码，不要直接拿指数排序
- `qca` 编码层不要把 LLM 输出的原始等级直接当模糊隶属度，也不要把 `verified=False` 的证据格静默用于定稿。先复核，再用 `to_raw_matrix` 冻结原始值，最后 `calibrate_coded`
- `calibrate_coded` 不能用样本最小最大值代替 codebook 理论量程，否则样本只观察到部分等级时交叉点会错位；`avoid_half` 默认不改旧行为，需要避开 0.5 时显式传

## 十七、端到端最小示例

一份可复制的完整流程，从文本到页面与排序表：

```python
import re
import numpy as np
import jieba
import pylda
import pylda.vis
from pylda import corpora, assess
from pylda.models import LdaModel

pylda.set_theme(lang='zh', style='default', dpi=150)

STOP = set('的 了 是 在 和 也 就 都 而 及 与 着 或 把 被'.split())

def tokenize(text):
    text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9]', ' ', text)
    return [w for w in jieba.lcut(text) if len(w) > 1 and w not in STOP]

texts = [tokenize(d) for d in raw_docs]
texts = [t for t in texts if t]

dct = corpora.Dictionary(texts)
dct.filter_extremes(no_below=3, no_above=0.6, keep_n=50000)
corpus = [dct.doc2bow(t) for t in texts]

model = LdaModel(corpus=corpus, id2word=dct, num_topics=8, passes=30,
                 iterations=100, alpha='auto', eta='auto',
                 random_state=42, minimum_probability=0.0)

ttd, dtd, lengths, vocab, tf = pylda.vis.model_matrices(model, corpus)
coh = pylda.vis.topic_coherence_scores(model=model, corpus=corpus, texts=texts,
                                      dictionary=dct, coherence='c_v')
data = pylda.vis.prepare(ttd, dtd, lengths, vocab, tf, R=30)
views = pylda.vis.prepare_views(ttd, dtd, vocab, tf, corpus=texts, coherence=coh)
html = pylda.vis.prepared_data_to_html(
    data, viewer='plus', lang='zh', views=views,
    title='主题图谱', subtitle='语料 %d 篇，K=%d' % (len(texts), model.num_topics))
open('主题图谱.html', 'w', encoding='utf-8').write(html)

names = ['T%d %s' % (t, model.show_topic(t, topn=1)[0][0]) for t in range(model.num_topics)]
polarity = assess.polarity_from_score(score, neutral_band=0.1)
rf = assess.rf_table(dtd, polarity, topic_names=names, weight='soft', min_docs=5)
scored = assess.weighted_score(rf, weights=(0.5, 0.3, 0.2))
stable = assess.weight_perturb(rf, scheme='all')
prof = assess.sentiment_profile(dtd, polarity, topic_names=names, weight='hard')
assess.plot_priority(scored, topn=8)
assess.plot_sentiment_diff(prof)
scored.to_csv('主题排序.csv', index=False, encoding='utf-8-sig')
```

跑通判据：

- 页面七个页签都有内容，没有页签说明 `views` 没传对
- 导出的气泡图是 3600×1902，其余页签 2512×1902，词云 2000×2000
- `scored` 的主题数与 `model.num_topics` 一致，被 `min_docs` 过滤的要在报告里说明
- `stable['report']['kendall_mean']` 接近 1 且 `reversal_max` 小时，排序才算稳

## 十八、页面与文件的保存方式

三种保存方式用途不同，别混：

```python
import pylda.vis

# 1 直接拿 HTML 字符串，自己写文件，最常用
html = pylda.vis.render_model(model, corpus)
open('主题图.html', 'w', encoding='utf-8').write(html)

# 2 只接受 PreparedData，参数名是 fileobj，可以给路径也可以给文件对象
data = pylda.vis.prepare(ttd, dtd, lengths, vocab, tf, R=30)
pylda.vis.save_html(data, '主题图.html', viewer='plus', lang='zh')

# 3 只存数据，不存页面，便于后面前端复用
pylda.vis.save_json(data, '主题图.json')

# 4 起本地服务，自动开浏览器
pylda.vis.show(data, port=8888)

# 5 Jupyter 内直接渲染
pylda.vis.enable_notebook()
pylda.vis.display(data)
```

关键差异：

- `save_html` 不收模型，也不收 HTML 字符串。给字符串它会把字符串当 PreparedData 处理，报属性错误
- `save_json` 存的是 PreparedData 的序列化结果，不含 JS。要独立页面必须用 `save_html` 或自己写 `render_model` 的返回值
- `show` 起的是本地 HTTP 服务，`open_browser=False` 时不弹窗。端口被占会自动往后试，试满 `n_retries` 仍失败才报错
- `display` 只在 notebook 里有意义，脚本里调用没有输出

图存盘统一走 matplotlib，主题层的 `dpi` 已被画布持有：

```python
fig, ax = pmc.plot_surface3d(scores, doc='S1')
fig.savefig('曲面_S1.png', bbox_inches='tight', facecolor='white')
```

## 十九、出图函数对照

按要表达的东西选图，不要同一件事画两张。按模块分组的全量对照、统一参数与读法见 `references/plots.md`。

| 模块 | 有哪些图 |
|---|---|
| `vis` | 气泡图与六个补充页签：相似度、层次聚类、文档分布、主题演变、共现网、词云 |
| `assess` | `plot_kscan`、`plot_priority`、`plot_quadrant`、`plot_fusion`、`plot_perturb` 与六张情感图 |
| `construct` | `plot_mapping`、`plot_radar` |
| `qca` | `plot_xy`、`plot_solution` |
| `pmc` | `plot_scores`、`plot_pmc`、`plot_surface`、`plot_surface3d`、`plot_radar`、`plot_compare` |
| `geo` | 染色图、面板、热点、核密度、轮廓、标签、矩阵、桑基、序列、堆叠、三维立方 |

全部三十个 `plot_*` 函数都接受 `lang`、`style`、`fontsize`，除个别只吃全局值的以外都接受 `figsize` 与 `dpi`。统一参数的含义见第三节。

## 二十、与 gensim 的差异

能直接替换的部分：

```python
# 原来
from gensim import corpora
from gensim.models import LdaModel, CoherenceModel
# 换成
from pylda import corpora
from pylda.models import LdaModel, CoherenceModel
```

类名、主要参数、`show_topic`、`get_document_topics`、`log_perplexity`、`save`、`load` 的用法一致。

差异与缺失：

- 只保留 LDA 分支。`LdaSeqModel`、`DtmModel`、`LdaMallet`、`wrap` 这些要么没有，要么需要外部依赖
- `CoherenceModel` 不支持 `c_w2v`，因为包内没有 Word2Vec。传这个值在入口就抛 `ValueError`，不会深层 import 崩
- 没有 `gensim.similarities`、`gensim.downloader`、`gensim.scripts`。需要词向量或相似度索引请另装
- `pylda.corpora` 保留 `Dictionary`、`TextCorpus`、`MmCorpus`、`BleiCorpus`、`SvmLightCorpus`、`UciCorpus`、`WikiCorpus` 等常用读写
- 老版本 gensim 的 `LdaModel` 保存格式能读。`lda_3_0_1_model` 这类测试模型可以直接 `LdaModel.load`
- 包内 `vis` 是从 pyLDAvis 提取并重写的，API 名称是 `prepare`、`display`、`save_html`，与 `pyLDAvis` 基本对应，但多了 `viewer`、`lang`、`style`、`theme`、`views`

迁移检查：

1. 全局搜 `import gensim` 与 `from gensim`
2. 换成 `pylda` 后先跑一遍建模与 `show_topic`
3. 再跑可视化，重点看 `prepare` 的 `R` 与主题排序是否与原来一致
4. 有 `c_w2v`、`similarities`、`downloader` 的调用点要单独处理

## 二十一、性能与内存

语料规模决定瓶颈，先估再跑。

| 规模 | 建模 | 可视化 |
|---|---|---|
| 小于 1000 篇 | `LdaModel` 单进程，passes 30 约几十秒 | 全量画，`max_docs` 留空 |
| 1000 到 1 万篇 | 单进程 passes 20 到 30，或 `LdaMulticore` workers 3 | 缺省也是全量，嫌慢再显式 `max_docs=4000` 抽样，UMAP 首次编译慢 |
| 1 万到 10 万篇 | `LdaMulticore`，`chunksize` 5000 到 10000 | 只画抽样，词云 `cloud_terms` 降到 30 |
| 超过 10 万篇 | 分片训练再合并，或换在线变分 | 文档分布只画 2000 篇，共现 `top_terms` 降到 20 |

经验值：

- `k_scan` 是 K 乘以 passes 次训练，成本是单模型的 K 倍。10 个候选 K 就是 10 次训练，别在大语料上直接全跑
- 一致性 `c_v` 要遍历 `texts`，比 `u_mass` 慢一个量级。选 K 时可以先 `u_mass` 粗筛再 `c_v` 复核，但两者数值不可比
- 共现网的成本在词对数，`top_terms` 从 40 降到 25 能省一半时间，图也更干净
- UMAP 的 numba 编译在首次调用时发生，同一进程后续调用快得多。批量出图放在同一进程里
- 导出 PNG 是 2 倍像素，3600×1902 的图约几 MB，一次导七张加八张词云会占几百 MB 内存，浏览器里连续导出要留间隔
- matplotlib 出图后要 `fig.savefig(..., bbox_inches='tight')` 才适合投稿，主题层默认 150 dpi，印刷改 300
- 大批量重出图时先关掉交互后端，用 `matplotlib.use('Agg')`，否则每个 figure 都留句柄，几十张后内存涨上去
- PMC 的词典法成本在文本长度乘词表规模，全量几千篇也是秒级。人工法的成本是格数，一格一句证据
- PMC 的 LLM 法成本是篇数乘轮数，九个维度三十来个二级变量一篇一次调用。几千篇乘两轮先算额度再跑，`sleep` 用来压速率

## 二十二、目录与产物组织

一个分析任务建议这样落盘，便于复现：

```text
项目/
  数据/
    raw.csv                 原始文本与坐标
    tokens.jsonl            分词结果，一行一篇
  模型/
    lda_k8.model            LdaModel 保存
    dictionary.dict
    corpus.mm
  图表/
    主题图谱.html
    主题图谱_气泡图.png
    主题图谱_层次聚类图.png
    topic_1_wordcloud.png
    pmc_曲面_S1.png
  表格/
    主题词表.csv
    文档主题.csv
    主题排序.csv
    变量表.csv
    pmc_编码长表.csv
    pmc_得分.csv
    qca_真值表.csv
  脚本/
    run_pipeline.py
```

约定：

- 模型与词典分开存，重新出图时不必重训
- 分词结果落盘，调 K 或换可视化时不用每次重新分词
- 图与表分开目录，报告里引用表，图放正文
- 每张图旁边留一个同名 `.md` 写口径，半年后还能说清是怎么算的
- PMC 的编码长表必须与得分表一起存，长表是唯一能复算指数与曲面的原始记录
- 随机种子、版本号、样本量、变量表哈希写进一个 `run_meta.json`，与产物同目录
