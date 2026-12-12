# 地理分析示例

六个 notebook 各自自带合成语料，语料规模都在 200 条以上，用来演示 pylda 主题模型与 `pylda.geo` 的组合用法。每个例子都能离线跑通，出图写在 `figs/` 下。

| 研究主题 | 方法组合 | 文件 | 主要出图 |
| --- | --- | --- | --- |
| 城市功能区识别 | LDA 主题分布 + 主题坐标联合聚类 + 格网填色 | `01_城市功能区识别.ipynb` | `func_zone_grid.png` |
| 公众议题地域差异 | LDA + 区县聚合 + 层次聚类 + 行政区填色与热力 | `02_公众议题地域差异.ipynb` | `issue_county_map.png`、`issue_county_heat.png` |
| 公众议题时空演化 | 时间切片重跑 LDA + 主题对齐 + 构成变化 + 趋势检验 | `03_公众议题时空演化.ipynb` | `issue_stack_period.png`、`issue_trend_topic.png` |
| 学术主题空间分布 | 分区建模 + 跨区主题对齐 + 时空矩阵 + 气泡图 + 立方体 | `04_学术主题空间分布.ipynb` | `academic_matrix.png`、`academic_bubble.png`、`academic_cube.png` |
| 游客感知意象 | POI 缓冲区归并 + 情感聚合 + 核密度 | `05_游客感知意象.ipynb` | `tourism_buffer.png`、`tourism_kde.png` |
| 政策文本地理响应 | 时间窗建模 + 行政区聚合 + Moran 与 Gi* + 多期面板 | `06_政策文本地理响应.ipynb` | `policy_panels.png`、`policy_hotspot.png`、`policy_zmap.png` |

## 依赖

```bash
pip install pylda-topic[geo]
```

`scipy` 与 `scikit-learn` 随 `geo` 一起装上，示例里用到的 `scipy.optimize.linear_sum_assignment` 来自前者，`scipy.cluster.hierarchy` 与 `sklearn` 的聚类在 `pylda.geo` 内部调用。

## 运行

```bash
cd examples
jupyter nbconvert --to notebook --execute --inplace "01_城市功能区识别.ipynb"
```

## 读图时的口径

- 主题号没有语义。跨模型比较前必须按 top 词做一一对齐，示例用 `linear_sum_assignment` 全局最优分配，逐个取最大相似度会出现两个主题抢同一个编号。
- 份额变化不是流量。桑基要求两端守恒，用来画份额此消彼长会出现交叉带，示例用百分百堆叠带。
- 多期面板共用一套色标，各图各自归一会把量级变化读成格局变化。
- Gi* 与 Moran's I 分工不同。整体梯度抬高的是全局自相关，局部统计量可以全不显著，两者不能互相替代。
- 六个示例的语料都是合成的，叙事与数值只服务于方法演示，不能当作任何真实地区的结论。
