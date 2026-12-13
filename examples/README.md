# 示例

十二份notebook，每份自带合成语料。前六份演示`pylda.geo`的空间分析，语料规模在200条以上，底图取成都真实区县边界，由`geo.fetch_units`按adcode下载并缓存到`~/.pylda/cache/geo`，首次运行需要联网，之后离线可跑。后六份演示`assess`、`construct`、`qca`三个分析包，语料分别为126条、90条、66条、432条、228条、224条，全部用固定种子生成，第十二份另外需要`bertopic`，模型本机训练，不下载预训练句向量。出图写在`figs/`下。

| 研究主题 | 方法组合 | 文件 | 主要出图 |
| --- | --- | --- | --- |
| 城市功能区识别 | LDA 主题分布 + 主题坐标联合聚类 + 格网填色 | `01_城市功能区识别.ipynb` | `func_zone_grid.png` |
| 公众议题地域差异 | LDA + 区县聚合 + 层次聚类 + 行政区填色与热力 | `02_公众议题地域差异.ipynb` | `issue_county_map.png`、`issue_county_heat.png` |
| 公众议题时空演化 | 时间切片重跑 LDA + 主题对齐 + 构成变化 + 趋势检验 | `03_公众议题时空演化.ipynb` | `issue_stack_period.png`、`issue_trend_topic.png` |
| 学术主题空间分布 | 分区建模 + 跨区主题对齐 + 时空矩阵 + 气泡图 + 校区构成 | `04_学术主题空间分布.ipynb` | `academic_matrix.png`、`academic_bubble.png`、`academic_mix.png` |
| 游客感知意象 | POI 缓冲区归并 + 情感聚合 + 点位对比 | `05_游客感知意象.ipynb` | `tourism_buffer.png`、`tourism_sentiment.png` |
| 政策文本地理响应 | 时间窗建模 + 行政区聚合 + Moran 与 Gi* + 多期面板 | `06_政策文本地理响应.ipynb` | `policy_panels.png`、`policy_hotspot.png`、`policy_zmap.png` |
| 主题评价与优先级 | K 扫描 + 情感极性转写 + RF 加权排序 + 权重扰动 + 四象限 | `07_主题评价与优先级.ipynb` | `assess_kscan.png`、`assess_priority.png`、`assess_quadrant.png` |
| 构念映射与案例画像 | 种子词典映射 + 映射质量核验 + 维度得分 + 案例聚合 | `08_构念映射与案例画像.ipynb` | `construct_mapping.png`、`construct_radar.png` |
| 模糊集组态分析 | 三锚点校准 + 必要性 + 真值表 + 三解最小化 + 核心边缘条件 | `09_模糊集组态分析.ipynb` | `qca_xy.png`、`qca_solution.png` |
| 情感结构与主题演化 | LDA + 主题情感构成 + 卡方残差 + 极化度 + 季度演化 | `10_情感结构与演化.ipynb` | `sentiment_cloud.png`、`sentiment_hist.png`、`sentiment_topic_pie.png`、`sentiment_diff.png`、`sentiment_trend.png`、`sentiment_polarization.png` |
| 指标融合稳健性 | 融合前提诊断 + 归一化敏感性 + 五种融合基线 + 权重四方案扰动 + 分布自动拟合 | `11_指标融合稳健性.ipynb` | `fusion_norm.png`、`fusion_compare.png`、`fusion_perturb.png`、`fusion_fit_auto.png`、`fusion_fit_split.png`、`fusion_fit_manual.png` |
| BERTopic 结果接入 | 概率矩阵适配 + 主题情感构成 + 卡方残差 + 季度演化 + RF 排序 + fsQCA 组态 + 区县填色与核密度 | `12_BERTopic结果接入.ipynb` | `bertopic_topic_pie.png`、`bertopic_sentiment_diff.png`、`bertopic_sentiment_trend.png`、`bertopic_priority.png`、`bertopic_qca.png`、`bertopic_choropleth.png`、`bertopic_hotspot.png`、`bertopic_kde.png` |

## 依赖

```bash
pip install pylda-topic[geo]
pip install pylda-topic[analysis]
pip install pylda-topic[sentiment]
```

`geo` 装 `scipy`、`scikit-learn` 与 `shapely`。`analysis` 只补 `pandas`、`scipy`、`matplotlib`，三个分析包的顶层只依赖 pandas，scipy 仅权重扰动与分布拟合用到，matplotlib 只在出图时导入。`sentiment` 在 analysis 基础上多一个 `wordcloud`，只服务第十份的词云图，另外五张情感图不需要它；缺这个大可跳过词云单元，其余单元照常出图。

十二份示例都用 `jieba` 切词，库本身不依赖它，示例环境自己装一个。第十二份另外需要 `bertopic`、`umap-learn`、`hdbscan` 与 `scikit-learn`，这些只在示例里用，不随库发布。

`scipy` 与 `scikit-learn` 随 `geo` 一起装上。主题对齐走 `geo.align_topics`，内部是 `scipy.optimize.linear_sum_assignment` 的全局最优分配；聚类走 `scipy.cluster.hierarchy` 与 `sklearn`。地理示例只调 `pylda.geo` 的入口，不直接依赖这两个包。

主题编号对齐、关键词映射、份额聚合、矩阵热力图、堆叠带、单元文字标注都已收进 `pylda.geo`；评价排序、象限切分、映射质量检查、雷达图、XY 图与解图同样收进三个分析包，notebook 只保留数据生成与结果解读。

## 运行

```bash
cd examples
jupyter nbconvert --to notebook --execute --inplace "01_城市功能区识别.ipynb"
```

## 读图时的口径

- 底图是真实行政边界，不是示意图。边界只用于定位，任何数值都是合成语料算出来的，不能读到真实区县上。
- 主题号没有语义。跨模型比较前必须按 top 词做一一对齐，示例用 `geo.align_topics` 做全局最优分配，逐个取最大相似度会出现两个主题抢同一个编号。
- 份额变化不是流量。桑基要求两端守恒，用来画份额此消彼长会出现交叉带，示例用百分百堆叠带。
- 多期面板共用一套色标与一套视野，各图各自归一会把量级变化读成格局变化，各自缩放会把画布差读成格局变化。
- 气泡图里颜色是主导主题，大小是样本量，篇数直接标在气泡旁，两个通道不能互相推断；同一校区的样本量不同，气泡面积差不能读成主题强度差。
- Gi* 与 Moran's I 分工不同。整体梯度抬高的是全局自相关，局部统计量可以全不显著，两者不能互相替代。
- 热点判据是 z 过不过临界值，不是颜色深浅。自身占比高而邻居同样高时，局部统计量接近零。
- K 扫描的两条机械规则经常互相矛盾。一致性峰值与肘点各指一处时，取语料的设计结构，规则只作参考。
- 综合得分做了 min-max，只在参与排序的主题之间可比。换一批主题或增减主题，分数与排名都不能直接跨表比较。
- 象限按中位数切分，必然有一半主题落到低分区。象限是阅读工具，不是显著性判断。
- 映射质量的归类率、空维度、窄边际要一起看。份额阈值卡在某个主题的份额附近时，那个主题的归属不稳，margin 会很窄。
- 雷达图的形状受维度数与活跃维度数影响。数据里只有三个维度有内容时，图必然呈扇形，不能读成构念不均衡。
- 组态分析的方向性期望来自理论，库不会从数据推断。缺省时中间解静默退化成复杂解，必须看 diagnostics 里的纳入余项数。
- 核心条件是同时出现在简约解与中间解里的条件，边缘条件只出现在中间解。只看一个解分不出来。
- 校准锚点不要压在量表端点上。1 到 7 的量表取 1.5、4、6.5，端点会让 logit 发散，几乎所有样本挤到 0.5 附近。
- 净情感是正负占比之差，不是量表均值。三期滑动平均会削平单期振幅，读趋势看线，读起伏看观测点。
- 极化度不是坏评率。净情感接近零时极化度可以很高，口碑差且意见分裂是两回事，散点右上角才是后者。
- min-max 与 z-score 之间排序恒等，这条在热力图上表现为一片满分，不是稳健性证据。只有 rank、向量归一与对数压缩这类非线性缩放会动排序。
- 权重区间窄不等于加权相加合理。先看参与融合的指标是否强相关、综合分的区分度是否够，再看扰动稳不稳，两件事分开写。
- 双峰数据用单峰分布硬拟合会得到 KS p 接近 0，这是模型选错而不是代码出错。按极性分段再拟合，通常就能对上。
- 分析层只吃矩阵与表。BERTopic 的主题分布、成员概率、情感序列整理成矩阵就能直接接进来，不需要重新训练 pylda 的模型。
- 主题名是 c-TF-IDF 的代表词，不是极性标签。名字叫「毛巾蓬松」的主题照样可能有两成负面，极性一律看数据。
- 主题不是案例。把主题当案例跑 QCA，条件就变成「这个主题的负面率」，得到的是排序不是组态。案例要换成人、地区或时段。
- 条件与结果同源会让组态分析变成同义反复。结果若直接取负面占比，而条件里又有负面强度，两者是线性关系，跑出来的解必然一致。
- 离散或大量零值的条件按分位数取锚点会撞在一起，三个分位重合时 `calibrate` 直接报错。先线性缩放到 0 到 1 再取固定锚点可以绕开。
- `kde_grid` 同时返回米制网格与经纬度网格，叠行政底图必须用 `coords='lonlat'`。用米制那套会把底图压成原点附近一个点，画出一整块纯色。
- 区县数少于二十时，Moran's I 与 Gi* 的功效不足，跑出一片不显著是正常的，不能当作「没有空间结构」的证据。
- 十二个示例的语料都是合成的，叙事与数值只适用于方法演示，不能当作任何真实地区或真实产品的结论。
- XY 图里绿色阴影是对角线以上，即条件不低于结果的案例，对角线上方越多一致性越高。小图标题里那四组数分别是一致性、覆盖度、一致区案例数与条件高且结果也高的案例数，图下沿的点多是条件低而结果也低的案例，不参与解释。
- 解图按解隶属度 0.5 分成实心与空心两型，空心点是没被解覆盖的案例，落在左下说明这些案例的条件与结果都低。右下角清单里模式串按条件列序写，1 存在、0 缺席、短横无关。
- 热力图的格子数字按底色取黑或白，深浅色阶上都能读。换色阶不影响这套取色逻辑，只按色阶实际映射出的底色算。
- 主题饼图的 `min_docs` 超过一时代码会真的把样本不足的主题滤掉，不只是标注。要保留小主题就传 1，挑选主题用 `topics`，排版用 `ncols`。
