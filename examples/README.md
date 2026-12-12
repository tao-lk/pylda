# 示例

十份notebook，每份自带合成语料。前六份演示`pylda.geo`的空间分析，语料规模在200条以上，底图取成都真实区县边界，由`geo.fetch_units`按adcode下载并缓存到`~/.pylda/cache/geo`，首次运行需要联网，之后离线可跑。后四份演示`assess`、`construct`、`qca`三个分析包，语料分别为126条、90条、66条、432条，全部用固定种子生成，不依赖网络。出图写在`figs/`下。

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

## 依赖

```bash
pip install pylda-topic[geo]
pip install pylda-topic[analysis]
pip install pylda-topic[sentiment]
```

`geo` 装 `scipy`、`scikit-learn` 与 `shapely`。`analysis` 只补 `pandas`、`scipy`、`matplotlib`，三个分析包的顶层只依赖 pandas，scipy 仅权重扰动用到，matplotlib 只在出图时导入。`sentiment` 在 analysis 基础上多一个 `wordcloud`，只服务第十份的词云图，另外五张情感图不需要它；缺这个大可跳过词云单元，其余单元照常出图。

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
- 十个示例的语料都是合成的，叙事与数值只服务于方法演示，不能当作任何真实地区或真实产品的结论。
