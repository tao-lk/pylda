---
name: pylda
version: 0.2.15
display_name: 主题建模与分析
display_name_en: Topic Modeling and Analysis
description: LDA主题建模与主题分析全流程。做LDA建模、主题词表、文档主题分布、主题相似度、层次聚类、文档分布、主题演变、词云、共现网络、主题评价与排序、指标融合诊断、主题情感结构与演化、构念映射、模糊集组态分析、文本地理空间统计时用pylda。已装gensim的项目改import即可复用。凡是用户提到pylda、pylda-topic、主题模型出图、LDAvis、主题图谱、QCA组态、fsQCA、主题情感、构念效度、空间自相关与热点分析，都先读本文件
description_zh: LDA主题建模与主题分析全流程。覆盖语料清洗、建模、主题词表、文档主题分布、气泡图与六个补充视图、词云、共现网络、主题评价与排序、指标融合诊断、情感结构、构念映射、模糊集组态分析与地理空间统计。用户提到pylda、pylda-topic、主题图谱、QCA组态、主题情感、构念效度或空间自相关时先读本文件
description_en: End-to-end LDA topic modeling and topic analysis. Covers corpus preparation, model fitting, topic-term tables, document-topic distributions, the bubble view and six extra views, word clouds, co-occurrence networks, topic prioritization, fusion diagnostics, sentiment structure, construct mapping, fuzzy-set QCA and geospatial statistics. Read this file first when the user mentions pylda, pylda-topic, topic maps, QCA configurations, topic sentiment, construct validity or spatial autocorrelation
---

# pylda 使用手册

`pylda`是从gensim 4.4.0切出的LDA包，导入名`pylda`，PyPI项目名`pylda-topic`。对外API与`gensim.models.ldamodel`一致，另带五个自研分析包`assess`、`construct`、`qca`、`geo`、`pmc`，以及一套自包含的交互式可视化`vis`。

三个名字必须分清：

| 名称 | 用途 |
|---|---|
| `pylda-topic` | pip 安装、PyPI 检索、wheel 文件名 |
| `pylda` | 代码里的 import 名、源码目录名 |
| `ldavis` | 可视化前端的历史名，不是 Python 包 |

## 一、先判断该走哪条路

拿到需求先看输入是什么、要的产物是什么，再选路径。不要一上来就训练模型。

| 手上有什么 | 要什么 | 走哪条 |
|---|---|---|
| 原始文本 | 主题词、文档主题分布 | 第二节到第四节 |
| 已训好的 pylda 模型 | 交互页面、导出图 | 第五节 |
| BERTopic、Top2Vec、大模型聚类结果 | 评价、情感、地理、QCA | 第六节，先整理成矩阵 |
| 文档主题矩阵 + 情感标签 | 排序、融合诊断、情感结构 | 第七节 |
| 主题词 + 理论量表 | 构念得分、案例画像 | 第八节 |
| 条件变量 + 结果变量 | 必要性、真值表、三种解 | 第九节 |
| 经纬度 + 主题或情感 | 空间自相关、热点、核密度 | 第十节 |
| 只想知道某个函数怎么传参 | 参数与返回结构 | 按函数名搜本文，末尾有速查与报错表 |

三条硬边界，越界就换工具：

- 本包不做情感推断。情感分与极性标签必须由外部给出，本包只做归并与统计
- 本包不做地理编码。经纬度必须由外部给出，`geo` 只负责落单元与统计
- 本包不做深度学习主题模型。BERTopic 那类结果只能接进来做后续分析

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

## 三、语料准备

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

## 四、建模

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
print(model.log_perplexity(corpus))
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

## 五、可视化：从模型到页面

### 5.1 一步出图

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

### 5.2 `prepare_views` 参数

| 参数 | 默认 | 说明 |
|---|---|---|
| `corpus` | None | 分词列表，共现网必需。传 BoW 时同时给 `id2word` |
| `max_docs` | 4000 | 文档分布最多画多少篇，超出随机抽样，抽样数写进图注 |
| `top_terms` | 40 | 全局共现网的候选词数 |
| `min_cooccur` | 6 | 边的最小文档共现次数 |
| `cloud_terms` | 60 | 每主题词云的词数 |
| `topic_terms` | 15 | 主题档共现网的每主题词数 |
| `npmi_min` | 0.05 | NPMI 下限 |
| `docmap_theta` | True | 是否把文档主题矩阵写进页面，导出文档×主题表要用 |
| `coherence` | None | 传 `topic_coherence_scores` 的结果，气泡图页签会显示一致性 |
| `time_slices` | None | 单模型分片演变的分段标签 |
| `stage_models` | None | 分阶段对齐演变的模型列表 |
| `flow_mode` | None | 不给时自动判：有 `stage_models` 走 aligned，否则 single |

一致性分数要先算：

```python
coh = pylda.vis.topic_coherence_scores(
    model=model, corpus=corpus, texts=texts,
    dictionary=dct, coherence='c_v', topn=20,
)
views = pylda.vis.prepare_views(ttd, dtd, vocab, tf, corpus=texts, coherence=coh)
```

`c_v`、`c_uci`、`c_npmi` 必须给 `texts`，`u_mass` 只吃 `corpus`。四种口径的数值不可比。

### 5.3 主题演变两套口径

单模型分片，主题身份固定，看强弱变化，画色带河流：

```python
views = pylda.vis.prepare_views(ttd, dtd, vocab, tf, corpus=texts,
                               flow_mode='single', time_slices=labels)
```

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

- 显式写 `flow_mode='aligned'` 却没给 `stage_models` 会抛 `ValueError`
- 匹配用主题前 60 个高频词的余弦，阈值默认 0.3
- 分阶段训练本身有漂移，K、阈值、种子都会改变生灭结论。换三个种子复核，只报三次都稳定的生灭
- 单模型分片的各段占比之和恒为 1，分阶段对齐的各阶段独立归一，两者不能直接比数值

### 5.4 页面交互与导出

页面是单文件，JS 已内联，不联网也能开。六个补充视图加气泡图共七个页签，每个页签都能导 PNG 与 CSV。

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

改了 `vis/js/` 下的 JS 或 CSS，必须重新生成 HTML 才生效。页面内联的是生成时的快照，直接刷新旧页面还是旧代码。验证改动要重跑生成脚本，不要只刷浏览器。

### 5.5 相似度、聚类、共现的口径

- `similarity.dist` 是 JS 距离，越小越近，聚类与气泡降维用它
- `similarity.sim` 是 1 减 JS 散度，越大越像，对角恒为 1，热力图读它
- 两者不可混用。也不要按本图最大距离再归一化，那会把极差很小的多主题全挤到 0 附近
- 主题相似度最低只到 `1 - ln2 ≈ 0.307`，因为完全不相交的分布距离是 `sqrt(ln2)`。图上没有 0 是定义决定的，不是数据缺失
- 层次聚类是平均连接，横轴为归一化合并高度。`cluster.merges` 能自下而上还原整棵树，步数恒为 K 减 1
- 文档分布用 UMAP 降到二维，颜色是主导主题，透明度是归属置信度。UMAP 需要 numba，首次调用编译较慢属正常
- 共现网分两档：主题档每主题一张子网，全局档一张网。全局档选词是七成频次加排他度、三成纯频次，避免全选专属词导致跨主题边归零
- 边权先算文档级 NPMI，全局档再叠 PPMI-SVD 余弦，按共现 0.55、语义 0.45 融合。余弦门限取固定下限与够共现词对余弦 30 分位的较大者
- 几十篇的小语料全局网天然稀疏，二十来词十几条边是正常结果，不要用参数硬撑密度

## 六、接外部主题模型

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

## 七、评价、排序与融合

### 7.1 选 K

```python
from pylda import assess

scan = assess.k_scan(corpus, dct, texts=texts, ks=range(3, 11),
                     passes=20, coherence='c_v', random_state=42)
print(scan[['k', 'coherence', 'perplexity']])
k = assess.pick_k(scan, rule='coherence')
assess.plot_kscan(scan, pick=k)
```

- K 网格上每格重训一个模型，`passes` 是每格轮数。K 取 3 到 10、passes 取 20 合计十几秒，语料上千篇先压低 passes 试跑
- `pick_k` 只是机械规则。一致性峰值常落在语义重复的大 K，elbow 常落在小 K，两者不同很正常。最终 K 要结合主题词可读性定
- 报告 K 时要同时给一致性、困惑度与主题词样例，只给一个数没法复核

### 7.2 三指标排序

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

### 7.3 融合前提诊断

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

### 7.4 象限与优先级

```python
grid = assess.ipa(importance, performance, labels=names)
assess.plot_quadrant(scored, label=True)
```

- `ipa` 与 `quadrant` 的第二轴默认越大越好。绩效用负面率时要传 `higher_y_is_better=False`，否则象限语义全部反过来
- 重要性常取 F 或综合分，绩效常取 P 的补。两者量纲不同，象限切分用均值或中位数，不要混用绝对阈值
- 不提供 KANO。标准 KANO 要正反向两道题交叉判定，单条评论的星级只能给满意度分布

## 八、情感结构

### 8.1 先把外部分数映射到统一尺度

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

### 8.2 主题情感画像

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

### 8.3 分布拟合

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

## 九、构念映射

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

## 十、模糊集组态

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
- `plot_solution` 按解隶属度 0.5 分实心与空心，右下角列解项清单，`terms_max` 控制列几项。两张图按扁比例出图，方形画布会留出大片空三角

## 十一、地理分析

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
- 出图中文字体要显式 `geo.use_chinese_font()`，包不在导入时改全局字体
- `text_ink` 按背景亮度自动选黑或白字，热力图与染色图标注都用它
- 边界文件不随包分发。中国行政边界对外发布涉及审图合规，用标准地图服务的基础底图并标注审图号，来源与许可见 `geo/DATA_SOURCES.md`
- `align_topics` 与 `match_topics` 用于跨模型主题对齐，前者按向量余弦，后者按词表重叠。对齐阈值要写进报告

## 十二、报错与症状速查

| 症状或报错 | 原因 | 处理 |
|---|---|---|
| `ModuleNotFoundError: No module named 'umap'` 或 numba 报错 | 缺 vis 依赖 | `pip install "pylda-topic[vis]"`，或 `prepare_views` 不传 corpus 跳过 UMAP |
| `ImportError: wordcloud` | 缺情感词云依赖 | `pip install "pylda-topic[sentiment]"` |
| `ValueError: max() arg is an empty sequence` | 0.2.10 及更早的 QCA 支配消解缺陷 | 升到 0.2.11 以上 |
| `ValueError` 提示锚点不严格递增 | 分位锚点撞在一起，或写反 | 先把列缩放到 0 到 1 再传固定锚点，或显式给 `anchors=` |
| `ValueError` 提示权重不满足 w1 大于 w2 大于 w3 | 默认约束生效 | 传 `constraint=None`，或在报告里说明顺序依据 |
| `ValueError` 提示整张表有多期 | `plot_choropleth` 收到长表 | 用 `time=` 取一期，或多期用 `plot_panels` |
| `ValueError` 提示情感分越界 | `plot_sentiment_hist` 只收 0 到 1 | 先 `normalize_sentiment(..., target='01')` |
| 页面没有页签栏 | `views` 传了 True 或空字典 | 传 `prepare_views` 返回的字典 |
| 改了 JS 不生效 | 页面内联的是生成时快照 | 重新生成 HTML，刷新旧页面无效 |
| 导出图是竖长条 | 0.2.11 及更早照抄容器尺寸 | 升到 0.2.12 以上，或临时把浏览器窗口拉宽再导 |
| 词云左右大片空白 | 0.2.11 及更早是 1400×980 横画布 | 升到 0.2.12 以上，画布已改正方形 |
| 中文显示成方块 | matplotlib 没换字体 | `geo.use_chinese_font()` 或自建 `FontProperties` |
| `LdaMulticore` 卡死、进程暴涨 | Windows spawn 重跑主模块 | 入口放进 `if __name__ == '__main__':` |
| `import pylda` 拿到旧版本 | 同进程模块缓存，或 `PYTHONPATH` 指错 | 开新进程，打印 `pylda.__file__` 核对路径 |
| pip 说没有匹配版本 | 解释器不在 3.8 到 3.12，或平台不是 win_amd64 | 换解释器；源码安装需 C 编译器 |
| `PermissionError` 写 HTML | 目标文件被占用 | `save_html` 换路径，或先关闭占用的预览器 |
| 热力图与底图错位 | `plot_kde` 传了 `coords='xy'` | 改回 `lonlat` |
| 主题编号两次不一致 | 没固定 `random_state`，或每次重训 | 固定种子，复用同一个模型对象 |

## 十三、交付前检查清单

出图类任务：

- 主题编号与主题名的对应表单独存一份，图里用编号，报告里用名字
- 每张图的口径写进图注：样本量、K、阈值、归一化方式、时间范围
- 导出图检查分辨率与留白，别把 1500×2428 的竖长图直接塞进文档
- 词云按主题单出，不要把 20 个主题拼成一张 5×4 的大图，字号会小到不可读
- 中文图检查字体，缺字会显示成方块且不会报错

分析类任务：

- 排序报告要给三指标原值、权重、归一化方法与扰动区间
- 融合结论要分两句：前提是否满足，满足的部分排序是否稳
- 情感报告要写明极性来源与中性带，软硬权重不能混
- QCA 报告要给三种解、核心条件、每组态的一致性与 PRI、频次阈值
- 地理报告要写单元数、权重构造、是否行标准化、置换次数、边界来源与审图号

## 十四、坑

- `LdaMulticore` 在 Windows 上用 spawn 起 worker，会把主模块重新 import 一遍。自写脚本必须把入口放进 `if __name__ == '__main__':`，否则进程数指数增长
- 多核 worker 在父进程退出后不一定回收，Windows 上常见孤儿挂着，占内存与句柄。跑完先看进程表
- 自测用 `workers=2` 并只跑单个测试类。全量套件的 `TestLdaMulticore` 每建一个模型都跑 `passes=100`，一次全量等于上千轮多核训练
- `pylda.vis.gensim_models.prepare` 是薄封装，从模型、语料、词典直接抽五份分布，内部用包内 `matutils`，不依赖 gensim。语料给词袋列表或 CSC 矩阵都行
- `prepare` 的 `R` 是主题排序的邻域数，默认 30，语料少于 200 篇时可调小
- 文档分布默认最多画 4000 篇，超出随机抽样，抽样数写在图注里
- 气泡图页签要显示一致性，必须先用 `topic_coherence_scores` 算好再传给 `prepare_views`，不传就没有这一列
- 导出 CSV 的文档×主题表要 `prepare_views` 的 `docmap_theta=True`，默认就开着
- `vis.__version__` 仍是 3.4.1，这是上游 LDAvis 的版本号，不是 pylda 的版本。判断包版本用 `pylda.__version__`
- import 时会把本 skill 同步到 `~/.agents/skills/pylda`，设环境变量 `PYLDA_NO_SKILL=1` 可关闭。同步判据只有版本号，改了 SKILL.md 但没升版本时，已装同版本的机器不会覆盖，需要 `pylda._skill_install.install(pylda.__version__, force=True)` 重写
- skill 目录本身随包分发，路径是 `pylda/skills/pylda/SKILL.md`，打包时要确认它进了 wheel 与 sdist

## 十五、端到端最小示例

一份可复制的完整流程，从文本到页面与排序表：

```python
import re
import numpy as np
import jieba
import pylda.vis
from pylda import corpora, assess
from pylda.models import LdaModel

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

## 十六、页面与文件的保存方式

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

## 十七、出图函数对照

按要表达的东西选图，不要同一件事画两张。

### 评价与情感

| 问题 | 函数 | 读法 |
|---|---|---|
| K 选多少 | `plot_kscan` | 一致性曲线与拐点，峰与拐点常不一致 |
| 哪个主题最该改 | `plot_priority` | 横条按综合分降序 |
| 重要性绩效落在哪个象限 | `plot_quadrant` | 右上高重要低绩效优先改 |
| 融合方法之间排序是否一致 | `plot_fusion` | 左名次热力图，右 Kendall 矩阵 |
| 权重扰动稳不稳 | `plot_perturb` | 左得分区间，右 τ 分布 |
| 情感分布像哪种分布 | `plot_sentiment_hist` | 直方图叠拟合曲线，看 KS |
| 每个主题的情绪构成 | `plot_topic_pie` | 百分比饼，可按主题挑、按 N×M 排 |
| 主题之间差异落在哪格 | `plot_sentiment_diff` | 左堆叠条，右标准化残差 |
| 情绪随时间怎么动 | `plot_sentiment_trend` | 折线加滚动平滑，注意每期样本量 |
| 极化度 | `plot_polarization` | 净情感与极化度的散点或条 |
| 正负评论各说什么 | `plot_sentiment_cloud` | 双面板词云，需 wordcloud |

### 构念与 QCA

| 问题 | 函数 | 读法 |
|---|---|---|
| 主题到构念的映射是否清楚 | `plot_mapping` | 主题×构念热力图，零格也标数 |
| 案例在六个构念上的形状 | `plot_radar` | 多案例叠画，值域是强度不是份额 |
| 条件与结果的散点 | `plot_xy` | 对角线两侧是充分与必要方向 |
| 每条解覆盖哪些案例 | `plot_solution` | 实心为隶属度过 0.5 |

### 地理

| 问题 | 函数 | 读法 |
|---|---|---|
| 单期空间分布 | `plot_choropleth` | 染色图，`aspect='equal'` 不能改 |
| 多期对比 | `plot_panels` | 色标跨面板统一 |
| 冷热点 | `plot_hotspot` | 按 z 与显著性分色 |
| 密度面 | `plot_kde` | 等密度线，`coords` 保持 `lonlat` |
| 只有边界没有值 | `plot_outline` | 底图轮廓，做叠图底 |
| 单元标签 | `plot_labels` | 叠在染色图上，配 `annotate_min_area` |
| 时间×单元矩阵 | `plot_matrix` | 行列热力图，可标数 |
| 阶段之间的流向 | `plot_sankey` | 节点是阶段与类别 |
| 多序列趋势 | `plot_series` | 同一坐标系多线 |
| 份额构成 | `plot_stack` | 百分比堆叠，`annotate_min` 过滤小段 |
| 三维时间立方 | `plot_cube` | 需 plotly，属 geoall |

## 十八、与 gensim 的差异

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

## 十九、性能与内存

语料规模决定瓶颈，先估再跑。

| 规模 | 建模 | 可视化 |
|---|---|---|
| 小于 1000 篇 | `LdaModel` 单进程，passes 30 约几十秒 | 全量画，`max_docs` 不用改 |
| 1000 到 1 万篇 | 单进程 passes 20 到 30，或 `LdaMulticore` workers 3 | `max_docs=4000` 抽样，UMAP 首次编译慢 |
| 1 万到 10 万篇 | `LdaMulticore`，`chunksize` 5000 到 10000 | 只画抽样，词云 `cloud_terms` 降到 30 |
| 超过 10 万篇 | 分片训练再合并，或换在线变分 | 文档分布只画 2000 篇，共现 `top_terms` 降到 20 |

经验值：

- `k_scan` 是 K 乘以 passes 次训练，成本是单模型的 K 倍。10 个候选 K 就是 10 次训练，别在大语料上直接全跑
- 一致性 `c_v` 要遍历 `texts`，比 `u_mass` 慢一个量级。选 K 时可以先 `u_mass` 粗筛再 `c_v` 复核，但两者数值不可比
- 共现网的成本在词对数，`top_terms` 从 40 降到 25 能省一半时间，图也更干净
- UMAP 的 numba 编译在首次调用时发生，同一进程后续调用快得多。批量出图放在同一进程里
- 导出 PNG 是 2 倍像素，3600×1902 的图约几 MB，一次导七张加八张词云会占几百 MB 内存，浏览器里连续导出要留间隔
- matplotlib 出图后要 `fig.savefig(..., bbox_inches='tight', dpi=300)` 才适合投稿，默认 100 dpi 印出来会糊
- 大批量重出图时先关掉交互后端，用 `matplotlib.use('Agg')`，否则每个 figure 都留句柄，几十张后内存涨上去

## 二十、目录与产物组织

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
  表格/
    主题词表.csv
    文档主题.csv
    主题排序.csv
    qca_真值表.csv
  脚本/
    run_pipeline.py
```

约定：

- 模型与词典分开存，重新出图时不必重训
- 分词结果落盘，调 K 或换可视化时不用每次重新分词
- 图与表分开目录，报告里引用表，图放正文
- 每张图旁边留一个同名 `.md` 写口径，半年后还能说清是怎么算的
- 随机种子、版本号、样本量写进一个 `run_meta.json`，与产物同目录
