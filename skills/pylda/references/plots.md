# 出图函数对照与统一参数

本文件列全部出图函数、它们的读法，以及所有图共用的主题参数。

## 一、统一参数

除 `vis` 的网页函数外，每个 `plot_*` 都接受下列参数，缺省值从主题层取，不必逐图重复设置。

| 参数 | 类型 | 缺省 | 作用 |
|---|---|---|---|
| `lang` | `'zh'` 或 `'en'` | 全局 | 文本、轴名、图例、图注的语言 |
| `style` | `'default'`、`'paper'`、`'muted'`、`'dark'` | 全局 | 配色与线宽 |
| `fontsize` | float | 9 左右 | 基准字号，其余字号按比例派生 |
| `figsize` | tuple | 各图自带 | 画布宽高，单位英寸 |
| `dpi` | float | 全局，150 | 画布分辨率 |
| `title` | str | 各图自带 | 标题，传空串即不画 |
| `ax` | Axes | None | 给定则画在该轴，用于拼版 |
| `annotate` | bool | True | 是否在图形内写数值 |

全局改法：

```python
import pylda
pylda.set_theme(lang='en', style='paper', fontsize=8, dpi=300)
```

临时改一次：

```python
with pylda.theme(lang='zh', style='default'):
    fig, ax = pmc.plot_surface(scores, doc='S1')
```

`plot_kscan`、`plot_priority`、`plot_quadrant` 三个早期函数的 `dpi` 已补齐，缺省同样读全局值。`geo.plot_labels` 只吃全局 `figsize`，它总是叠在已有底图上。

## 二、主题可视化 `vis`

| 函数 | 产物 | 说明 |
|---|---|---|
| `render_model(model, corpus, R=30, lang, title, subtitle)` | HTML 字符串 | 只出气泡图，没有页签 |
| `prepare(ttd, dtd, lengths, vocab, tf, R)` | PreparedData | 供页面、JSON 与本地服务复用 |
| `prepare_views(...)` | dict | 六个补充视图的数据，必须传这个字典才有页签 |
| `prepared_data_to_html(data, viewer, lang, views, ...)` | HTML 字符串 | `viewer='plus'` 才有页签 |
| `save_html(data, fileobj, ...)` | 文件 | 只收 PreparedData，不收模型与字符串 |
| `save_json(data, fileobj)` | JSON | 只存数据，不含 JS |
| `show(data, port=8888)` | 本地服务 | `open_browser=False` 不弹窗 |
| `display(data)` | notebook 内联 | 脚本里调用无输出 |
| `model_matrices(model, corpus)` | 五元组 | `ttd`、`dtd`、`lengths`、`vocab`、`tf` |
| `topic_coherence_scores(...)` | DataFrame | `c_v`、`c_uci`、`c_npmi` 要 `texts`，`u_mass` 只吃 `corpus` |
| `topic_flow(models, stage_corpora, labels)` | dict | 分阶段主题生灭，含 `born`、`died` |

## 三、评价与情感 `assess`

| 问题 | 函数 | 读法 |
|---|---|---|
| K 选多少 | `plot_kscan` | 一致性与困惑度上下分栏、共享主题数横轴，`pick` 标选定值。峰与拐点常不一致 |
| 哪个主题最该改 | `plot_priority` | 横条按综合分降序，条末写数值 |
| 重要性绩效落在哪个象限 | `plot_quadrant` | 右上高重要低绩效优先改。标签自动避让，压不住点时白底置顶 |
| 融合方法之间排序是否一致 | `plot_fusion` | 左名次热力图，右 Kendall 矩阵 |
| 权重扰动稳不稳 | `plot_perturb` | 左得分区间，右 τ 分布 |
| 情感分布像哪种分布 | `plot_sentiment_hist` | 直方图叠拟合曲线，看 KS 与 AIC 差值 |
| 每个主题的情绪构成 | `plot_topic_pie` | 百分比饼，可按主题挑、按 N×M 排 |
| 主题之间差异落在哪格 | `plot_sentiment_diff` | 左堆叠条，右标准化残差。残差才说清格子 |
| 情绪随时间怎么动 | `plot_sentiment_trend` | 折线加滚动平滑，注意每期样本量 |
| 极化度 | `plot_polarization` | 净情感与极化度散点，右上为口碑差且分裂 |
| 正负评论各说什么 | `plot_sentiment_cloud` | 双面板词云，需 wordcloud |

## 四、构念与组态 `construct` `qca`

| 问题 | 函数 | 读法 |
|---|---|---|
| 主题到构念的映射是否清楚 | `construct.plot_mapping` | 主题乘构念热力图，零格也标数 |
| 案例在六个构念上的形状 | `construct.plot_radar` | 多案例叠画，值域是强度不是份额 |
| 条件与结果的散点 | `qca.plot_xy` | 对角线两侧是充分与必要方向 |
| 每条解覆盖哪些案例 | `qca.plot_solution` | 实心为隶属度过 0.5 |

## 五、政策文本 PMC `pmc`

| 问题 | 函数 | 读法 |
|---|---|---|
| 全部政策在各维度上如何 | `pmc.plot_scores` | 行按指数降序，列按理论顺序 |
| 哪份政策整体更好 | `pmc.plot_pmc` | 条从 0 起，三条分级线按维度数换算 |
| 单份政策的二维格局 | `pmc.plot_surface` | 3×3 按列填充，0.5 中性 |
| 单份政策的起伏 | `pmc.plot_surface3d` | 双三次插值加格点打点，`zlim` 固定 0 到 1；左栏九维分表、副标题带指数等级，多份政策用 `faceted=True` |
| 单份政策的形状 | `pmc.plot_radar` | 径向固定 0 到 1，`values=True` 标顶点值 |
| 机器编码准不准 | `pmc.plot_compare` | 精确率、召回率、F1 三根条并排 |

## 六、地理 `geo`

| 问题 | 函数 | 读法 |
|---|---|---|
| 单期空间分布 | `plot_choropleth` | 染色图，`aspect='equal'` 不能改 |
| 多期对比 | `plot_panels` | 色标跨面板统一 |
| 冷热点 | `plot_hotspot` | 按 z 与显著性分色 |
| 密度面 | `plot_kde` | 等密度线，`coords` 保持 `lonlat` |
| 只有边界没有值 | `plot_outline` | 底图轮廓，做叠图底 |
| 单元标签 | `plot_labels` | 叠在染色图上，配 `annotate_min_area` |
| 时间乘单元矩阵 | `plot_matrix` | 行列热力图，可标数 |
| 阶段之间的流向 | `plot_sankey` | 节点是阶段与类别 |
| 多序列趋势 | `plot_series` | 同一坐标系多线 |
| 份额构成 | `plot_stack` | 百分比堆叠，`annotate_min` 过滤小段 |
| 三维时间立方 | `plot_cube` | 需 plotly，属 `geoall` |

## 七、观感约定

- 分类色采用 Okabe-Ito 色觉友好序列，前八色可支持灰度打印与常见色觉异常
- 连续量用 `seq`，默认 viridis，paper 档为 Greys；双向量用 `div`，0.5 为中性色
- 多系列图除颜色外叠加线型与顶点标记，象限图同时以圆、三角、方块等形状区分类别
- 等级图除颜色外保留等级文字，色条与标签始终同时存在，不单靠颜色传意
- 参考线与分割线用 `muted` 配虚线，不用灰底网格压住数据
- 数字标注字号为基准字号乘 0.88，标题乘 1.26
- 收边统一走 `decorate`，去上右框、刻度改零长、字号落 `tick`
- 图例默认无边框，放画布外，避免压数据与象限名
- 色条 `fraction=0.04`、`pad=0.02`，标签字号比基准小半档

## 八、存图

```python
pylda.set_theme(dpi=300, style='paper')
fig, ax = pmc.plot_surface(scores, doc='S1')
fig.savefig('曲面_S1.png', bbox_inches='tight', facecolor='white')
```

- `dpi` 已由画布持有，`savefig` 不必再传
- `bbox_inches='tight'` 去掉多余留白，投稿图必加
- 深色底样式要显式 `facecolor`，否则存出来是白底配浅色线
- 交互后端在大批量出图时先关掉，用 `matplotlib.use('Agg')`，否则图句柄堆积
