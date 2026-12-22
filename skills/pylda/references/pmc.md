# 政策文本 PMC 使用细则

`pylda.pmc` 实现 PMC 指数模型：九个一级变量各带若干二级变量，二级变量取 0 或 1，一级得分是算术平均，指数是各一级得分之和，九维按列填入 3×3 方阵出曲面。

本文件是 `SKILL.md` 第十二节的展开。骨架先读那里，这里给字段、口径与读法。

## 一、模型本体只固化五条

1. 一级变量若干，通常六到十，曲面要求恰好九
2. 每个一级变量下至少三个二级变量
3. 二级变量取 0 或 1，不给中间值
4. 一级得分是该维二级变量的算术平均，各维等权
5. 九个一级变量按列填入 3×3 方阵，指数是九个得分之和

不固化的部分留给研究设计：维度内容、二级变量数量、判据写法、编码分工。原文献的十维测的是政策建模类论文自身的质量，直接搬来会把“有没有用某个模型”当成“政策有没有某性质”。

## 二、变量表

```python
import pandas as pd
from pylda import pmc

SPEC = {
    'X1 政策性质': {
        '预测性': dict(definition='对趋势或前景作出判断',
                    terms=['将重塑', '展望', '判断', '未来十年'],
                    excludes=['回顾', '总结'],
                    example_yes='文件判断未来十年人工智能将重塑制造业竞争格局',
                    example_no='文件总结上一年度已建成智能工厂三十家'),
        '规划性': dict(...),
        '建议性': dict(...),
    },
    'X2 政策工具': {...},
}

schema = pmc.variable_table(SPEC, min_sub=3, strict=True)
```

`variable_table(spec, min_sub=3, fields=None, strict=True)` 返回每个二级变量一行的长表：

| 列 | 含义 |
|---|---|
| `dim_id` | 一级变量编号，如 `X1` |
| `dim_name` | 一级变量名，如 `政策性质` |
| `var_id` | 二级变量编号，如 `X1:1` |
| `var_name` | 二级变量名 |
| `definition` | 判据，一句话说清什么算命中 |
| `terms` | 词典法候选词表 |
| `excludes` | 明确不算的情形，反例边界 |
| `example_yes` | 命中例句 |
| `example_no` | 不命中例句 |
| `no_sub` | 在本维中的序号 |

`attrs` 另记 `dims`、`dim_names`、`var_order`、`n_dims`、`n_vars`、`schema_hash`、`issues`。

键的写法：维度可写 `'X1'` 或 `'X1 政策性质'`，二级变量可写 `'预测性'` 或 `'X1:1 预测性'`。也可以直接把已规范化的长表喂回去。

校验要点：

- 五个字段缺一个就抛错，因为 LLM 提示与人工表都要用到它们。`fields` 可以缩小校验子集，`strict=False` 时把问题写进 `attrs['issues']` 照常返回
- `min_sub=3` 是下限而非建议值，两个二级变量的一级得分只有 0、0.5、1 三档，曲面与分级都会失真
- `schema_hash` 用来核对两批数据是否用了同一套维度，跨批次合并前先比它
- 维度数不是九个时 `surface` 会拒收，但 `score_table`、`pmc_index`、`plot_scores` 照常可用

建完表先看判别力：

```python
scr = pmc.screen_dimensions(matrix, schema, min_coverage=0.2, max_coverage=0.98,
                           min_variance=0.01)
print(scr['table'])
print('建议剔除', scr['drop_zero'], '近似常量', scr['near_constant'])
```

覆盖率按文档级算：某维度至少命中一个二级变量，该文档算覆盖。格级覆盖率随该维变量个数波动，跨维不可比。零命中维度直接建议剔除，接近全命中且几乎无波动只提示，删不删由研究设计定。

## 三、三种编码法

三种方法共用一张编码长表，`method` 列区分来源，`measure` 列区分判定口径。合并、比较、复核、信度都只认这张表。

### 3.1 词典法

```python
lex = pmc.lexicon_encode(texts, schema, doc_ids=doc_ids)
matrix = pmc.lexicon_matrix(texts, schema, doc_ids=doc_ids)   # 只要矩阵
audit = pmc.lexicon_audit(lex['long'], schema)                # 逐格命中明细
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `texts` | 必填 | 文本序列，或 `{doc_id: 文本}` |
| `schema` | 必填 | 变量表，词表默认取每行 `terms` |
| `terms` | None | `{var_id: [词, ...]}`，按 var_id 整体覆盖而非追加，用于换词表做敏感性分析 |
| `doc_ids` | None | 与 texts 对齐的编号，缺省 t1、t2 顺序编号 |
| `measure` | `'mention'` | `stance` 时否定词会把 1 改判为 0 |
| `negate` | False | 是否启用否定窗口。`stance` 下默认应当开，但仍要显式传 True，避免调用者不知道发生了改判 |
| `require_context` | False | 带空格的词组是否要求整体出现。缺省整串匹配，拆词不命中 |

返回 `long`、`hits`、`coverage`、`notes`。`coverage` 按变量汇总，列 `var_id`、`n_terms`、`terms_hit`、`coverage`、`dead_terms`。`dead_terms` 是全样本零命中的词，是改判据或换表述的第一批线索。

文本先做 NFKC 归一与空白折叠，全角括号、全角数字与不间断空格在这一层抹平。不做繁简转换与同义替换，因为那会改字面，命中位置就不可复核。

词典法可复现、可审计、成本近零，失效在反讽、条件句、省略，以及同一表述在不同语境下含义相反。定位是打底与全量初筛，不是终点。

### 3.2 人工编码

```python
sheet = pmc.manual_sheet(schema, doc_ids, coders=('c1', 'c2'))
# 人工按 var_id 填 value 与 evidence，1 必须给证据句
report = pmc.manual_check(sheet, schema, expected_coders=2)
```

`manual_sheet` 出骨架不填值，共用同一套 `doc_id` 乘 `var_id` 格，强制带 `evidence` 列。先出骨架再让人填，比自由建表少一类错误：格子数固定，漏格当场能查出来。

`manual_check` 查四件事：值域是否只有 0 与 1、值为 1 是否有证据句、同一编码者同一格是否重复、编码者与格子的覆盖是否齐全。允许 0 留空证据，因为“没提及”本来没有句子可引。

人工编码是唯一能判语境、能给出效度证据的方法，失效在成本、编码者漂移与无法全量。定位是建金标准、校准词表、复核机器分歧，以及方法节里的信度报告。

### 3.3 LLM 编码

```python
def backend(messages, temperature=0.0, json_mode=True):
    # 把 messages 发给任意兼容接口，返回回复字符串或已解析字典
    ...

res = pmc.llm_encode(texts, schema, backend, doc_ids=doc_ids,
                     runs=2, temperature=0.0, verify=True, sleep=0.2)
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `backend` | 必填 | 可调用对象，签名 `backend(messages, temperature, json_mode)`。只接受函数，不接受模型名 |
| `runs` | 1 | 同一文本重复采样轮数，大于 1 才能算稳定性 |
| `temperature` | 0.0 | 稳定性检验时可调高，看结论是否漂移 |
| `max_chars` | 6000 | 单篇送模型字符上限，截断位置写进提示 |
| `json_mode` | True | 透传给 backend，支持 `response_format` 的接口应置 True |
| `strict` | False | 输出不合格时抛错。默认记进 `invalid` 继续跑，批量任务不因一篇报废中断 |
| `verify` | True | 证据句是否回原文校验 |
| `sleep` | 0.0 | 每次调用间隔，压速率用 |

返回 `long`、`invalid`、`missing`、`summary`、`raw`。`invalid` 是格式或值域不合格的条目，`missing` 是模型没返回的格子，`summary` 逐篇统计，`raw` 留原始回复便于事后复查。

稳定性：

```python
stab = pmc.llm_stability(res['long'])
print(stab['overall'], stab['n_unstable'])
print(stab['table'][stab['table']['unstable']])
```

一致率取多数值占比，不是两两一致对数。三及三轮以上时两两一致的定义有歧义，占比没有。只有一轮时全部记 1.0，那不代表稳定，代表没测。

提示与解析可单独用：

```python
msgs = pmc.build_prompt(text, schema, measure='mention', max_chars=6000)
items = pmc.parse_llm_output(content)                 # 容忍代码围栏、裸数组与前后废话
ok = pmc.validate_items(items, schema, strict=False)  # 编号在表内、值只能是 0 或 1、证据字段存在
```

`build_prompt` 四段固定：任务、判据、例子、输出格式。缺任何一段，同一份文本换一次调用就会给出不同结论。`parse_llm_output` 只抠条目，不清洗类型，清洗交给 `validate_items`。

LLM 处在中间：读得懂语境且能全量跑，失效在不可复现与幻觉，尤其会编出听起来像原文的句子。定位是扩样本与预标注，前提是证据必须回原文校验、多轮采样必须报稳定性。

## 四、合并与矩阵

```python
pooled = pd.concat([lex['long'], sheet, llm['long']], ignore_index=True)
out = pmc.consensus(pooled, rule='majority', tie_break='manual', schema=schema)
matrix = out['matrix']
queue = pmc.review_queue(pooled, schema=schema, include_missing_manual=False)
```

`consensus` 的四种规则：

| 规则 | 含义 |
|---|---|
| `majority` | 按方法投票，平票看 `tie_break` |
| `manual_first` | 有人工就用人工，没有人工再看机器 |
| `any_one` | 任一方法记 1 即 1，宽松口径 |
| `strict` | 全 1 才 1、全 0 才 0，其余留缺失 |

`tie_break` 取 `manual` 或 `nan`。没有人工时只能留缺失进 `pending`，不要平票随机取一个。同一方法内多位编码者或多轮采样先按多数决收成一个值。

返回 `matrix`、`provenance`、`pending`。`provenance` 逐格记来源，是后面画不一致图与写方法节的材料。

`review_queue` 把需要人读原文的格子排成工作表，三类触发：

1. 词典与 LLM 结论相反
2. LLM 多轮采样不稳，稳定率低于 `stability_floor`，默认 0.8
3. LLM 给的证据句回原文找不到

排序先按触发条件个数，再按不稳定程度。`include_missing_manual=True` 把还没有人工结论的格子一并列入，只跑机器加抽样复核时用。

长表转宽表：

```python
m = pmc.to_matrix(pooled, method='consensus', schema=schema)
m0 = pmc.to_matrix(pooled, method='lexicon')
```

`method` 取 `consensus`、`manual`、`lexicon`、`llm`，`coder` 可只看某一位编码者。`fill` 缺省保留缺失，`fill=0` 补零并把补的格数记在 `attrs['filled']`。补零会把“没判”写成“没提及”，指数随之下移且无法追溯，确实要补时在报告里写明补了多少格。

自建来源也能进：

```python
long = pmc.make_long(records, schema=schema)   # records 至少带 doc_id、var_id、method、value
```

列序固定在 `pmc.LONG_COLUMNS`，`method` 取值见 `pmc.METHODS`。

## 五、指数

```python
scores = pmc.score_table(matrix, schema, missing='zero')
index = pmc.pmc_index(scores)
graded = pmc.grade(index, scale='0-1')
```

`score_table` 的 `missing`：

| 取值 | 缺失处理 | 后果 |
|---|---|---|
| `'zero'` | 记 0 且分母不变 | 最保守，指数偏低 |
| `'nan'` | 该维得分记为缺失 | 指数不可比，需另行处理 |
| `'partial'` | 分母改为实际有值个数 | 得分偏高，只在缺失确有原因时用 |

返回列 `doc_id`、`dim_id`、`score`、`n_vars`、`n_ones`、`n_missing`、`imputed`、`complete`。`imputed` 是被补的格数，`complete` 是全维都编满。提示在 `attrs['notes']`。

`pmc_index` 给每文档一行：各维得分、`pmc`、`n_dims`、`n_missing`、`complete`。

`grade` 一律先换成比值再比阈值。原模型十维阈值是 10 到 9 为 perfect、8.99 到 7 为 good、6.99 到 5 为 acceptable、4.99 到 0 为 low，换成比值即 0.9、0.7、0.5。九维得 4.5 与十二维得 6 都是“一半维度提到”，按绝对分分级会把维度多的政策系统性抬高。返回列 `doc_id`、`pmc`、`ratio`、`grade`、`label`、`note`。

自定义阈值：

```python
graded = pmc.grade(index, scale='0-10', thresholds={'优': 8.0, '良': 6.0, '可': 4.0})
```

## 六、曲面

```python
grid = pmc.surface(scores, order=order)
gap = pmc.surface_gap(scores, order=order)
pol = pmc.polarity(scores, order=order)
con = pmc.concavity(scores, order=order)
summary = pmc.surface_summary(scores, order=order)
```

`surface` 必须恰好九维，返回 `grid`、`doc_ids`、`order`、`flat`。`grid` 形状为文档数乘 3 乘 3，按列填充：`dims[j*3+i]` 落在 `grid[i][j]`。行自上而下是 X1 到 X3、X4 到 X6、X7 到 X9，列自左而右以 X1、X4、X7 起头。这一点与原文矩阵写法一致，画图与读图都按它。

`order` 跨批次必须显式给。缺省用得分表里维度出现的次序，那只适合同一批数据。

三项形状指标：

| 函数 | 回答什么 | 读法 |
|---|---|---|
| `surface_gap` | 判别力度 | 九维与 0.5 的平均绝对距离。接近 0 说明多数维度停在中间，往往意味着二级变量太少或词表过宽，回去看变量表 |
| `polarity` | 方向 | 偏高一侧与偏低一侧的净数量，归一到负一到一。正值偏“有”，它不回答强度 |
| `concavity` | 中心位置 | 中心相对八邻域均值，正为塌陷、负为凸起。四邻域拉普拉斯在整张九宫格上取平均恒等于零，所以只比中心与八个邻居 |

`surface_summary` 把指数、`gap`、`balance`、`side`、`concavity`、`shape` 并成一张表，一起读才有意义：极性 0 而指数高是弥散型，极性大而指数中等是偏科。

横向比较用 `compare_dimensions(scores, group={'S1': '国家', 'S2': '省级'})`，返回组名、维度、均值、标准差与文档数。

## 七、信度

```python
cmp = pmc.compare(pooled, truth='manual', machine=('lexicon', 'llm'), schema=schema)
print(cmp['table'])
print(cmp['mismatch'].head(12))
print(cmp['pairwise'])

kill = pmc.alpha(manual_wide, level='nominal')     # 人工内部一致性
by_dim = pmc.agreement_table(pooled, schema, by='dim_id')
```

`compare` 是单向的：`truth` 是参照，`machine` 是待评。返回 `table`、`mismatch`、`pairwise`、`notes`，`table` 列 `method`、`n_cells`、`agree`、`precision`、`recall`、`f1`、`kappa`、`tp`、`fp`、`fn`、`tn`。

单看一致率不够。正例稀少时全判 0 也能拿到很高一致率，精确率与召回率把这两类错误分开，F1 只看 1 类，符合“这条政策有没有提到”的问法。

`alpha` 是 Krippendorff alpha，`level` 取 `nominal`、`ordinal`、`interval`、`ratio`。宽表按单元乘编码者给，长表需同时给 `items`、`coders`、`value` 三个列名。二值编码用 nominal，三档以上有序评分用 ordinal。`D_e` 为 0 时 alpha 记 NaN 并在 notes 说明，因为全体同值时无法判定一致是否偶然。

`agreement_table` 按维度或变量列一致率，`by='dim_id'` 看崩在哪一块。全样本一致率会把维度差异抹平，常见情形是某两维机器判得很差而其余正常，这时该改的是那两维的判据与词表。

两套数字必须分开写：人工内部用 alpha，机器对人工用精确率召回率 F1。混在一张表里会被高一致率拉高，看上去很好而实际什么都没测。

## 八、出图

七张图各管一件事，全部接受 `lang`、`style`、`fontsize`、`dpi`，多数接受 `figsize` 与 `title`。

| 函数 | 画什么 | 关键参数 | 读法 |
|---|---|---|---|
| `plot_scores(scores)` | 文档乘维度热力图 | `order`、`annotate`、`names`、`footnote_size`、`footnote_color` | 行按指数降序，列按理论顺序不排。`names=True` 在轴下给编号与维度名对照，默认按轴宽折行居中，深色主文字，可用 `footnote_size`、`footnote_color` 直接调，不必外部后处理 |
| `plot_pmc(graded)` | 指数条形 | `ref`、`xlim`、`annotate` | 条从 0 起，三条分级线按维度数换算，维度数不一致时自动关线 |
| `plot_surface(scores, doc='S1')` | 单文档 3×3 二维曲面 | `cmap`、`cbar`、`annotate` | 行自上而下 X1 到 X3，列以 X1、X4、X7 起头。0.5 为中性色 |
| `plot_surface3d(scores, doc='S1')` | 单文档三维曲面 | `table`、`subtitle`、`panel`、`labels`、`label_id`、`mesh`、`floor`、`levels`、`view`、`faceted`、`elev`、`azim`、`factor`、`contour`、`footer`、`footer_size`、`footer_color`、`total_order` | 格点打点保留可核对位置，双三次插值只影响呈现。`zlim` 固定 0 到 1 才能跨文档比。默认左栏带九维分表、标题下行带指数与等级、右缘色条竖排，九个格点始终挂维度编号，`faceted=True` 时返回 `(figure, axes列表)`；维度名行默认深色主文字，带分表时排在左栏下方，无分表时放图底，窄画布折行，`footer_size` 与 `footer_color` 可直接调；十维体系可把九个可视化维度传给 `order`、全部维度传给 `total_order`，隐藏维度不画但仍计入指数与等级 |
| `plot_radar(scores, doc='S1')` | 九维雷达 | `values`、`labels`、`fill`、`labelpad` | 径向固定 0 到 1，不按最大值缩放，否则单份永远满格 |
| `plot_radar_compare(scores, docs=...)` | 多政策雷达对比 | `docs`、`order`、`fill`、`legend`、`markers`、`values`、`labelpad` | 多份政策叠在一张极坐标图上，自动分配分类颜色、实线虚线点划线点线与顶点标记，自建画布时图例在圆下方横排居中列出政策；`docs` 缺省取全部，未知编号报错；多条填充默认关闭，避免叠色遮线 |
| `plot_compare(cmp['table'])` | 精确率召回率 F1 分组条形 | `annotate` | 三项一起画，单看任一项都能被操纵 |

常用组合：

```python
import matplotlib.pyplot as plt
from pylda import pmc

pmc.plot_scores(scores, title='四份政策文本的一级得分')
pmc.plot_pmc(graded, title='PMC 指数与分级')
fig, axes = plt.subplots(2, 2, figsize=(10.6, 9.4))
for ax, doc in zip(axes.ravel(), ['S1', 'S2', 'S3', 'S4']):
    pmc.plot_surface(scores, doc=doc, ax=ax, title=doc, cbar=False)
pmc.plot_surface3d(scores, doc='S1', footer=True)
pmc.plot_surface3d(scores, doc='S1', labels=True, view='front', panel='(b)')
pmc.plot_surface3d(scores, faceted=True)
pmc.plot_radar(scores, doc='S1', values=True)
pmc.plot_radar_compare(scores, docs=['S1', 'S2', 'S3', 'S4'])
```

出图口径：

- 二维曲面四份并排时共用一套 `vmin`、`vmax`，只留一个色条，否则四张图的深浅不可比
- 三维曲面默认形态即期刊单栏可用：左侧三成画布给九维分表，标题下行写指数与等级，右缘竖排色条，地板投影加五级等高线。分表与曲面合在一张图里，读者不必在两页之间来回对
- 九个格点始终标注维度编号，编号是曲面与分表之间唯一的锚点。分值由 `labels` 控制，缺省跟随拼版：单图不写，拼版写明并排成两行，半幅宽的格子横排会撞
- 视角用 `view='iso'`、`'front'`、`'top'` 三档预设，显式传 `elev`、`azim` 时以显式值为准
- 多份政策比较用 `faceted=True`：两列排布，各格标题带指数与等级，面板字母在左上，九维名只在末格下方写一次，色条共享一条
- 三维曲面嵌进子图时 `footer='auto'` 不列九维名，避免多张子图把同一行字叠印；`table=False` 关掉分表，避免小格塞不下
- 热力图对照行与三维底部维度行都按画布宽度折行居中，默认字号接近基准字号、颜色取主文字色；外部按 `X1 ` 前缀查找唯一文本对象的旧后处理仍可运行
- 雷达图维度名是四字时靠 `labelpad` 调圆周间距，自建画布会按维度名宽度预留侧边距，标题与图例位置自动贴合
- 多份政策比较维度差异用 `plot_radar_compare`，每份政策自动分配颜色、实线虚线点划线点线与顶点标记，图例在圆下方横排居中；`docs` 可按指定顺序选出政策子集
- 十维体系可配九维曲面，`order` 决定九个显示维度，`total_order` 传完整十个维度，隐藏维度仍进入指数与等级计算；不传 `total_order` 时沿用旧版九维口径
- 中英双语报告出两套图，不在图内混排

## 九、缺方法的处理

三层解耦是刻意的：编码层缺哪一法只影响那张表缺一种来源，合并、指数与曲面只认矩阵。

| 缺什么 | 还能做什么 | 不能做什么 |
|---|---|---|
| 缺词典 | 人工或 LLM 出矩阵，指数与曲面照常 | 无法做词表敏感性分析，无法给全量命中位置 |
| 缺人工 | 词典或 LLM 出矩阵，指数与曲面照常 | 无金标准，`compare` 缺参照，`alpha` 算不了人工信度 |
| 缺 LLM | 词典或人工出矩阵 | 无多轮稳定性，无大样本扩样 |
| 只有词典 | 全流程可跑 | 反讽与条件句判不准，需抽样复核并在报告里写明 |
| 只有人工 | 全流程可跑 | 样本量受限，需说明抽样方案 |
| 人工与 LLM 都缺 | 只有词典也能出指数与曲面 | 信度只剩词表层面的可复现性 |

缺方法不是错误。各函数在缺列时不编造默认值，缺就是缺，缺失一路带到 `complete` 列与 `imputed` 计数。报告里写清这批数据做了哪几步、没做哪几步即可。

## 十、常见错误

| 症状 | 原因 | 处理 |
|---|---|---|
| `ValueError` 提示维度数不是九 | `surface` 只收九个一级变量 | 用 `plot_scores` 看全维度，或重设维度表 |
| 曲面与预期位置不符 | 填充按列，不是按行 | 行方向是 X1 到 X3，列方向以 X1、X4、X7 起头 |
| 指数整体偏低 | `missing='zero'` 把没编的格当没提及 | 查 `imputed` 与 `complete`，改 `missing='nan'` 或补齐编码 |
| `compare` 精确率极低 | 待评方法判得宽，或参照太少 | 看 `mismatch` 抽样，先改判据再看词表 |
| `alpha` 为 NaN | 全体同值，`D_e` 为 0 | 扩大样本或换更有区分度的变量 |
| LLM 结果大量 `invalid` | 提示缺例子段，或值域写成文字 | 用 `build_prompt` 的完整四段，`parse_llm_output` 后再 `validate_items` |
| LLM 结论两次不同 | 抽样温度非零，或没有多轮 | `runs=2` 以上看 `llm_stability`，报告里写稳定率 |
| 人工表合并后缺格 | 有人漏填 | 先 `manual_check` 再合并，不要等到 `consensus` 才发现 |
| 分阶段 PCM 不可比 | 各批维度数或顺序不同 | 比 `schema_hash`，`order` 显式给 |

## 十一、与主题模型的衔接

主题模型给的是文档主题分布，PMC 要的是二值编码，两者的关系只能是线索而非取值：

- 主题词表可以当二级变量 `terms` 的候选，但词要回到原文确认命中
- 主题分布可以给维度设计提供依据，比如某主题集中在资金类表述，可据此把政策工具拆细
- 不要把连续分布在中间截一刀当 0 或 1，那既不是词典法也不是人工法，信度无从谈起
- 主题编号在重训后会漂，PMC 变量表不能引用主题编号

示例见 `examples/17_主题模型接PMC.ipynb`：先训主题，再从主题词里提取候选维度，接 `variable_table`，最后回到编码链路。
