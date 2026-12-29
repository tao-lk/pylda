# 已知坑

按主题分组。每条都是踩过的，不是预防性提醒。

## 多进程与建模

- `LdaMulticore` 在 Windows 上用 spawn 起 worker，会把主模块重新 import 一遍。自写脚本必须把入口放进 `if __name__ == '__main__':`，否则进程数指数增长，几秒打满所有核
- 多核 worker 在父进程退出后不一定回收，Windows 上常见孤儿挂着，占内存与句柄。跑完先看进程表
- 自测用 `workers=2` 并只跑单个测试类。全量套件的 `TestLdaMulticore` 每建一个模型都跑 `passes=100`，一次全量等于上千轮多核训练
- `minimum_probability` 默认 0.01 会截断小概率，手工取分布时行和不到 1。训练与取值都写 0.0
- 主题编号只是训练顺序。重训后编号整体漂移，图、表、报告里的 T1 不再是同一件事，必须靠主题词重新对齐

## 可视化页面

- `prepare_views` 返回的字典才能开页签。`views=True` 会被原样塞进 payload，前端读到布尔值直接不渲染，页面看着正常但没有页签栏
- `vis.__version__` 仍是 3.4.1，那是上游 LDAvis 的版本号，不是 pylda 的版本。判断包版本用 `pylda.__version__`
- 改了 `vis/js/` 下的文件必须重跑生成脚本。页面内联的是生成时快照，刷新旧 HTML 还是旧代码
- `save_html` 只收 PreparedData。给模型或 HTML 字符串都会报属性错误
- 文档分布页签缺省不抽样，图上的点数就是语料篇数。显式给 `max_docs` 才抽样，抽样数写进图注，报告里别把抽样图写成全量
- 主题相似度格内的数值跟着格子边长自适应，字号小到装不下才退一位小数或省略。K 大时别据此断言矩阵没标值，先放大看
- 演变图默认不算，`views['flow']` 是一份空骨架，列表长度为零、`mode` 为 None，页面不会出演变页签，不必再手改 HTML 去删页签。要它就显式给 `flow_mode`、`stage_models`、`time_slices`、`n_slices` 或 `with_flow=True`
- 演变图在线固定按导出图区的 3:2 居中绘制，宽窗口两侧留白。截图与导出 PNG 的比例一致，裁图时不要只按内容范围裁，会破坏比例
- 卡片高度不足 340 像素时不套 3:2，改按整张画布绘制。此时屏幕比例与导出不一致是刻意的，为的是让段名、图例和色带都还有位置
- 气泡图要显示一致性，必须先算 `topic_coherence_scores` 再传 `prepare_views`，不传就没有这一列
- 主题相似度最低只到 `1 - ln2 ≈ 0.307`。图上没有 0 是定义决定的，不是数据缺失

## 主题层

- `set_theme` 对未知键直接抛 `TypeError`。拼错参数静默失效最难查，所以这里不宽容
- 主题层不改 `rcParams`。图是函数返回后由调用方 `savefig` 的，那时 `rcParams` 已失效，所以字体一律逐文本挂 `FontProperties`
- `_style.font` 的候选顺序始终中文优先，因为中文字体含拉丁字形而反过来不成立。要纯西文字形用 `family` 显式指定，那条路不做回退
- `_style.get_theme()` 无参，取 dpi 这类值要 `_style.cfg()['dpi']` 或 `get_theme()['dpi']`
- `scale` 与 `fontsize` 不是一件事。`scale` 是全局倍率，`fontsize` 是单次调用的基准字号，两者会相乘
- 框架 rcParams 的 dpi 是 100。函数自建画布必须显式 `fig.set_dpi` 或用主题值，否则内联渲染出来的刻度极小

## 评价与情感

- `log_perplexity` 返回每词对数似然下界，含随 K×V 增长的 β 先验与变分熵项，本身不是困惑度，也不能横向比较不同 K。`pylda.perplexity(model, corpus)` 或 `assess.perplexity(model, corpus)` 只是 `exp(-log_perplexity)`，子集评估传 `total_docs`；比较不同 K 用 `assess.predictive_perplexity(model, holdout_corpus)` 或 `pylda.predictive_perplexity`，`k_scan` 的 `perplexity` 列默认用 20% 保留集走这一函数
- `predictive_perplexity` 只评估，不划分数据，也不更新模型。用训练语料算出来的是训练困惑度，不能当泛化指标；必须用独立保留集，最终结论在未参与选择的测试集上报告
- 保留集必须用训练词典编码且不能更新词典。OOV 按统一规则处理并报告覆盖率；函数只接收整数词编号，识破不了用错词典的编号错位，越界、负数、浮点编号和负权重都直接报错
- 预测困惑度只在同一保留集、同一词典、同一分词与停用词处理、同一 OOV 规则下可比。换词典或换预处理后的绝对值不可比。它只衡量词预测能力，不替代主题一致性与可解释性
- `pick_k`缺省规则是`tradeoff`，按相对一致性损失与相对困惑度损失的加权和选K，缺省`perplexity_weight=0.25`，一致性权重是困惑度四倍，没有硬阈值。要纯一致性或旧拐点行为就显式传`rule='coherence'`或`rule='elbow'`，不要用`tradeoff`却按旧规则解释结果；调偏好只调`perplexity_weight`，不要另加截断阈值
- `predictive_perplexity` 会按行归一化 β，允许零概率但不加平滑；正权重词在所有主题上概率都为零时返回 `inf`。空文档与零权重词项跳过，重复词编号先合并权重，全空或全零权重语料抛 `ValueError`
- 推断 θ 时 `iterations`、`gamma_threshold` 与收敛程度会影响结果；被比较模型应使用一致的推断设置。`EnsembleLda` 必须先调用 `generate_gensim_representation`。pylda 模型的 `random_state` 会在评估前后恢复，外部随机源需自行固定种子
- `weight_perturb` 的 `scheme='loo'` 删掉一个指标后，权重顺序约束失效，此时只查非负不查大小。别把 loo 的 τ 与 grid 的 τ 放一张表比
- `normalization_sensitivity` 里 min-max、z-score、除以最大值、除以和都是逐指标仿射变换，同一方法用于全部指标时排序恒等，τ 为 1 是恒等式，不是稳健证据
- 软权重下 `sentiment_profile` 的 `polar` 列是 NaN，不是 0。要读极化度就转硬分配
- `polarization` 的分母按标签体系取，不看样本里是否出现中性。二类与三类口径的数值不能混比
- `plot_sentiment_hist` 只收 0 到 1 的分数，越界报错而不是自动缩放
- 双峰数据用单峰分布硬拟合，KS 必然显著。p 接近 0 是模型选错，不是代码出错
- `plot_quadrant` 的标签避让会先 `canvas.draw()` 再取真实包围盒。加引线会让包围盒从标签连到点上，永远判成压住自己的点，所以候选一律不带引线

## 组态

- 锚点顺序是完全不隶属、交叉点、完全隶属，写反直接报错
- 分位锚点在离散或大量取零的列上会撞在一起，锚点不严格递增就抛错。先把列缩放到 0 到 1 再传固定锚点可以绕开，但论文里要换回量表刻度
- `codebook` 的结构错误与建议缺项分开：缺 outcome、无序变量缺等级判据、切点数不对、锚点不递增直接抛错；缺词表、排除项、正反例、锚点只写 `attrs['issues']`。`strict=False` 只延后跨行与结构校验，逐行字段解析错误仍然直接抛错
- `lexicon_code` 只做字面匹配，不处理否定、反讽与隐含语义；长词优先、命中区间不复用，有序变量必须给与量程跨度等长的严格递增正整数切点
- `manual_sheet` 是空白骨架。`manual_check` 要传人工表本身；把三法合并后的长表传进去会把非人工行记成 `issues`，导致 `ok=False`。人工表里的 `final`、`adjudicated`、`裁决` 等裁决者优先于独立编码者多数决
- `to_raw_matrix` 平票默认留缺失并记 `attrs['ties']`，不随机取也不自动补零；补零或补其他值必须显式传 `fill`，补了多少格记 `attrs['filled']`。多个裁决者取值不一致也留缺失
- `llm_code` 的证据必须回原文校验，找不到的标 `verified=False` 并留在长表进复核队列。零值证据可以留空，若模型给了原文否定句也照样回验；不要因为 `strict=True` 只查格式合格就跳过人工复核
- `llm_coding_stability` 只有多轮才有稳定率，单轮整体是 NaN。`coding_review` 的 alpha 只算独立人工之间，机器对参照的一致率不是“准确率”，三种方法不合成总分
- `calibrate_coded` 按 codebook 理论量程归一，不按样本极值归一；样本只观察到 1 和 2 时不会把有序量表 0 到 2 的交叉点 1 缩错。缺失保持 NaN，进 `truthtable` 前必须显式处理
- `avoid_half` 默认 None，`calibrate` 与 `calibrate_frame` 旧行为不变，交叉点仍可能返回 0.5；只有显式传 `lower`、`upper` 或 0 到 1 之间的值时，才替换恰好 0.5 的格
- `solution='intermediate'` 不给 `directional` 不报错，只在 `diagnostics.note` 写明并按复杂解处理，同时发 `RuntimeWarning`。要真中间解必须显式给方向性期望
- 三种解的 pattern 顺序与条件表列序绑定。条件列改了顺序，pattern 的解读跟着变
- 核心条件取简约解与中间解的交集，两者都要先算出来，不要只跑一种

## PMC

- 维度不能照搬原文献的十维。那十维测的是政策建模类论文的质量，不是政策文本内容
- `surface` 与 `plot_surface3d` 必须恰好九维，第九维之后会被拒收。维度不是九个就别用曲面，用 `plot_scores`
- 填充按列：`dims[j*3+i]` 落在 `grid[i][j]`，行自上而下是 X1 到 X3。按行读会把坐标全错位
- `to_matrix` 的 `fill` 缺省保留缺失。补零会把“没判”写成“没提及”，指数随之下移且无法追溯，补了多少格记在 `attrs['filled']`
- `grade` 先换比值再比阈值。九维得 4.5 与十二维得 6 都是“一半维度提到”，按绝对分分级会系统性抬高维度多的政策
- `compare` 是单向的，truth 是参照。反过来当“机器更对”会用错方向
- LLM 的证据句必须回原文校验，`verify=True` 是默认值，不要关。模型会编出听起来像原文的句子
- `llm_stability` 只有一轮时全部记 1.0，那不代表稳定，代表没测
- `consensus` 平票时不要随机取。`tie_break='nan'` 留缺失，进 `review_queue`
- 主题模型的连续分布不能在中间截一刀当 0 或 1。那既不是词典法也不是人工法，信度无从谈起
- 主题编号在重训后会漂，PMC 变量表不能引用主题编号

## 地理

- 空间统计的对象是单元不是点位。先 `unit_centroids` 取代表点再建权重
- `unit_table` 里没有样本的单元是空值，不是 0。Moran 与核密度会把 0 当真实低值
- `plot_kde` 的 `coords` 默认 `lonlat`，叠行政底图必须保持默认。传 `xy` 会与底图差三个数量级
- `plot_choropleth` 的 `aspect='equal'` 不能改，改 `'auto'` 地图会拉伸
- 边界文件不随包分发，中国行政边界涉及审图合规，用标准地图服务的基础底图并标注审图号

## 分发与 skill

- import 时会把本 skill 同步到 `~/.agents/skills/pylda`，设环境变量 `PYLDA_NO_SKILL=1` 可关闭
- 同步判据只有版本号。改了 `SKILL.md` 或 `references/` 却没升版本时，已装同版本的机器不会覆盖，需要 `pylda._skill_install.install(pylda.__version__, force=True)` 重写
- skill 目录随包分发，`setup.py` 的 `package_data` 必须包含 `skills/pylda/*` 与 `skills/pylda/references/*`，漏掉子目录时 wheel 里缺参考文件
- `references/` 下的文件由 `shutil.copytree` 一并同步，子目录不改名不要手建层级
- 预编译 wheel 与 numpy 的 ABI 单向绑定。3.9 起的 wheel 必须用 numpy 2 的头文件编译，否则运行期 numpy 2 下 C 扩展导入失败，`matutils` 悄悄退回纯 Python 实现，速度掉一个量级而不报错。3.10 与 3.12 的解释器在降过 numpy 之后重建 wheel 最容易踩这条，构建前先确认该解释器 `numpy.__version__` 主版本是 2
- 核对方法：装完跑 `import pylda._matutils`，报 `numpy.core.multiarray failed to import` 就是头文件与运行期对不上
