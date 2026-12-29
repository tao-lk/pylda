# 报错与症状速查

按症状查，不要按报错类名猜。左列是能在终端或 notebook 里直接看到的字样。

## 依赖与安装

| 症状或报错 | 原因 | 处理 |
|---|---|---|
| `ModuleNotFoundError: No module named 'umap'` | 缺 vis 依赖 | `pip install "pylda-topic[vis]"`，或 `prepare_views` 不传 corpus 跳过 UMAP |
| numba 报错或首次调用极慢 | UMAP 需要 numba，首次编译 | 同进程后续调用变快，批量出图放同一进程 |
| `ImportError: wordcloud` | 缺情感词云依赖 | `pip install "pylda-topic[sentiment]"` |
| `ModuleNotFoundError: No module named 'plotly'` | 三维立方体属 `geoall` | `pip install "pylda-topic[geoall]"` |
| `ModuleNotFoundError: No module named 'shapely'` | 只装了 `geo3d` | 装 `geoall`，`geo3d` 只含 plotly |
| pip 说没有匹配版本 | 解释器不在 3.8 到 3.12，或平台不是 win_amd64 | 换解释器；源码安装需 C 编译器 |
| `_matutils` 的 numpy ABI 警告 | wheel 与运行时的 numpy 主版本不一致 | 按 pip 解析结果装 numpy，不要手改版本 |
| `import pylda` 拿到旧版本 | 同进程模块缓存，或 `PYTHONPATH` 指错 | 开新进程，打印 `pylda.__file__` 核对路径 |

## 建模

| 症状或报错 | 原因 | 处理 |
|---|---|---|
| `LdaMulticore` 卡死、进程暴涨 | Windows spawn 重跑主模块 | 入口放进 `if __name__ == '__main__':` |
| 多核跑完内存不释放 | worker 在父进程退出后不回收 | 看进程表，必要时手工结束；自测用 `workers=2` |
| 主题编号两次不一致 | 没固定 `random_state`，或每次重训 | 固定种子，复用同一个模型对象 |
| 文档分布行和不到 1 | 训练时没给 `minimum_probability=0.0` | 重训或取值时显式给 0 |
| `CoherenceModel` 抛 `ValueError` | 传了 `c_w2v` | 包内无 Word2Vec，换 `c_v` 或 `u_mass` |

## 可视化页面

| 症状或报错 | 原因 | 处理 |
|---|---|---|
| 页面没有页签栏 | `views` 传了 True 或空字典 | 传 `prepare_views` 返回的字典 |
| 改了 JS 不生效 | 页面内联的是生成时快照 | 重新生成 HTML，刷新旧页面无效 |
| 导出图是竖长条 | 0.2.11 及更早照抄容器尺寸 | 升到 0.2.12 以上，或临时把浏览器窗口拉宽再导 |
| 词云左右大片空白 | 0.2.11 及更早是 1400×980 横画布 | 升到 0.2.12 以上，画布已改正方形 |
| `AttributeError` 调 `save_html` | 第一个参数给了模型或 HTML 字符串 | 只接受 PreparedData，改用 `render_model` 或 `prepare` |
| `PermissionError` 写 HTML | 目标文件被占用 | 换路径，或先关闭占用的预览器 |
| `show` 端口占用 | 端口被别的服务拿走 | 函数会自动往后试，试满 `n_retries` 才报错，可显式换端口 |

## 字体与主题层

| 症状或报错 | 原因 | 处理 |
|---|---|---|
| 中文显示成方块 | 字体没落到文本对象上 | `pylda.set_theme(lang='zh')`，或自传 `_style.font()` 给每个 `set_title`、`set_xlabel` |
| `TypeError` 提示未知的主题参数 | `set_theme` 拼错键名 | 键只有 `lang`、`font`、`font_path`、`scale`、`style`、`dpi`、`grid`、`transparent` |
| `ValueError` 提示未知配色 | `style` 不在四套里 | `default`、`paper`、`muted`、`dark` |
| `ValueError` 提示未知语言 | `lang` 不是中英之一 | 只认 `zh` 与 `en`，中文与 english 这类写法会被归一 |
| 负号变方块 | 字体缺 U+2212 | 主题层已用 `ensure_minus` 改 ASCII 负号，自写图要调一次 |
| 调了字号整图不跟着变 | 用的是 `fontsize` 而非 `scale` | `scale` 是全局倍率，`fontsize` 是单次基准 |
| 第三方库的图字体没变 | 主题层不动 `rcParams` | 需要的话自行设 `rcParams['font.sans-serif']` |

## 评价与情感

| 症状或报错 | 原因 | 处理 |
|---|---|---|
| 权重报错 w1 大于 w2 大于 w3 | 默认约束生效 | 传 `constraint=None`，或在报告里说明顺序依据 |
| 情感分越界 | `plot_sentiment_hist` 只收 0 到 1 | 先 `normalize_sentiment(..., target='01')` |
| 极化度整列 NaN | 软权重下主题内极化度未定义 | 转硬分配再算 |
| `detect_sentiment_scale` 要求显式 `source` | 同时有负值又超过 1，或低于 -1 | 按外部口径显式给 `source` |
| 拟合表为空 | 传了离散分布 | 泊松与二项直接拒收，换连续分布 |
| 拟合 KS 的 p 接近 0 | 双峰数据用单峰硬拟合 | 按极性拆开分别拟合 |

## 组态

| 症状或报错 | 原因 | 处理 |
|---|---|---|
| `ValueError: max() arg is an empty sequence` | 0.2.10 及更早的 QCA 支配消解缺陷 | 升到 0.2.11 以上 |
| `ValueError` 提示锚点不严格递增 | 分位锚点撞在一起，或写反 | 先把列缩放到 0 到 1 再传固定锚点，或显式给 `anchors=` |
| `ValueError: 变量体系未通过校验` | 缺结果变量、等级判据不全、切点或锚点不合规 | 按报错逐条改 `role`、`rubric`、`lexicon_cutpoints`、`anchors`；只查建议缺项时传 `strict=False` 看 `attrs['errors']` 与 `attrs['issues']` |
| `以下变量没有词典词表` | 变量没有 `terms`，或覆盖时传了空列表 | 补 `terms`，或在 `lexicon_code` 传 `terms={'变量编号': [...]}` |
| `词典切点需要 N 个` | 有序变量没有 `lexicon_cutpoints`，或覆盖数量不对 | 切点数量等于 `max_value - min_value`，严格递增正整数 |
| 人工表 `ok=False` | 有漏填、重复、正等级缺证据、证据回原文失败或编码者不足 | 看 `missing`、`invalid`、`unverified`、`issues`；`manual_check` 只传人工表，不传三法合并长表 |
| `模型编码有 N 条不合格，缺 M 个变量` | `strict=True` 时有非法条目或漏项 | 或传 `strict=False` 看 `invalid` 与 `missing`，修提示词或判据后再跑 |
| 模型结果 `verified=False` | 模型给证据不在原文，或改写了原句 | 查 `evidence` 与原文，人工复核后再定稿；不要关闭 `verify` |
| `以下变量没有校准锚点` | codebook 缺 `anchors` | 补三个严格递增锚点；只用人工编码也建议补齐，校准前必须有 |
| `原始编码越界` 或 `必须是有限整数` | 原始矩阵不是 codebook 量程内的整数，或直接拿校准后矩阵再校准 | 从 `to_raw_matrix` 取原始矩阵，先冻结原始值再 `calibrate_coded` |
| `avoid_half 不能仍取0.5` | 想把 0.5 替换成 0.5 | 传 `lower`、`upper` 或 0 到 1 之间非 0.5 的数值 |
| 校准后仍有缺失 | 原始矩阵有平票或人工漏填，`calibrate_coded` 保留 NaN | 先处理复核队列，再显式补值或删例；不要直接拿含缺失表进真值表 |
| 中间解退化成复杂解 | 没给 `directional` | 显式给方向性期望，`diagnostics.note` 会写明原因 |
| 条件数超限 | 超过 10 个条件 | 合并或删条件，4 到 6 个是常见规模 |

## PMC

| 症状或报错 | 原因 | 处理 |
|---|---|---|
| 曲面报维度数不是九 | `surface` 只收九个一级变量 | 用 `plot_scores` 看全维度，或重设维度表 |
| 曲面格子位置与预期不符 | 填充按列不是按行 | 行方向 X1 到 X3，列方向以 X1、X4、X7 起头 |
| `variable_table` 报字段缺失 | 五个字段缺一个 | 补 `definition`、`terms`、`excludes`、`example_yes`、`example_no`，或用 `fields` 缩小校验集 |
| 指数整体偏低 | `missing='zero'` 把未编码格当没提及 | 查 `imputed` 与 `complete`，改 `missing='nan'` 或补齐编码 |
| `consensus` 结果大面积缺失 | 平票且 `tie_break='nan'` | 补人工，或改 `rule='manual_first'` 并说明口径 |
| `compare` 精确率极低 | 待评方法判得宽 | 看 `mismatch` 抽样，先改判据再看词表 |
| `alpha` 为 NaN | 全体同值，`D_e` 为 0 | 扩大样本或换更有区分度的变量 |
| LLM 结果大量 `invalid` | 提示缺例子段，或值域写成文字 | 用 `build_prompt` 四段，再 `parse_llm_output` 与 `validate_items` |
| LLM 两次结论不同 | 温度非零或没有多轮 | `runs=2` 以上，报 `llm_stability` 的稳定率 |
| 人工表合并后缺格 | 有人漏填 | 合并前先 `manual_check` |
| 跨批次指数不可比 | 维度数或顺序不同 | 比 `schema_hash`，`order` 显式给 |

## 地理

| 症状或报错 | 原因 | 处理 |
|---|---|---|
| 热力图与底图错位 | `plot_kde` 传了 `coords='xy'` | 改回 `lonlat` |
| `ValueError` 提示整张表有多期 | `plot_choropleth` 收到长表 | 用 `time=` 取一期，多期用 `plot_panels` |
| 底图被压成一个点 | 经纬度与米制坐标混用 | 坐标统一到经纬度，核密度按 `lonlat` 取 |
| 统计量与单元表行数对不上 | 用文档坐标直接建权重 | 先 `unit_centroids` 取代表点 |
| 小区县字叠在一起 | 注释不筛面积 | 设 `annotate_min_area` |
