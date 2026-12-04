# 基于机器学习的量价Alpha因子筛选与组合研究

研究问题：**从Alpha158中筛选特征，能否改善LightGBM的未来收益预测及组合表现？**

研究流程：使用Qlib Alpha158量价特征，执行因子筛选，将所选因子输入LightGBM生成预测得分，再进行股票排序、组合构建与交易评价。

在历史沪深300上交叉比较3／5／6年训练窗口与Full-158、Gain Top-K、RankIC Top-K、Redundancy-Aware Top-K。
训练历史长度比较作为控制实验，用于检查筛选效果在不同设置下的表现，不据此主张找到普遍最优训练窗口。
训练期计算筛选统计量，2024年验证IC选择K及惩罚，2025年评价预测及回测。
2025年曾被前期实验查看，当前属于事后探索，不是新的独立盲测。

**2026-12-04补充审查：** 新增18组等权／Ridge配置、验证集统一选方案、季度分解、
九组差值的同时区间及市场暴露诊断；51项测试、24段线性预测重建检查通过。
按验证IC在原63组网格中统一选择，得到**3年窗口、Redundancy-40、λ=1**，
2025年IC为0.00981、模拟扣费累计收益27.19%。6年Gain-40的39.00%是子组结果，不能当作统一选参的结果。

- **[成果展示首页（离线可筛选）](output/index.html)** · [成果阅读指南](output/README.md) · [当前研究报告（唯一PDF）](output/pdf/research-report.pdf)
- [复现说明](docs/REPRODUCIBILITY.md) · [历史技术记录](docs/research-history.md)

- [63组筛选配置](output/tables/selector_validation_grid.csv) · [18个模型IC／RankIC](output/tables/model_comparison.csv) · [36项费用场景](output/tables/backtest_comparison.csv)
- [三档费用收益与夏普](output/tables/risk_adjusted_returns.csv) · [全部费用情景每日净值](output/tables/daily_portfolio_by_fee.csv)
- [配对差值区间](output/evidence/paired_backtest_intervals.json) · [模型校验](output/evidence/model_audit.json) · [成交账本](output/evidence/ledger_audit.json) · [容量校验](output/evidence/capacity_audit.json)

`output/`已整体重建，只包含当前成果：`index.html`、`README.md`、`figures/`、`tables/`、`evidence/`、`pdf/`。
所有旧输出保留于`local/output-archive/`，不随Git发布；历史实验目录不再混入展示入口。

## 研究设计

| 窗口 | 训练信号区间 | 训练样本数 | 验证信号区间 | 评价信号区间 |
| --- | --- | ---: | --- | --- |
| 3年 | 2021-01-04—2023-12-27 | 217,306 | 2024-01-02—2024-12-27 | 2025-01-02—2025-12-29 |
| 5年 | 2019-01-02—2023-12-27 | 362,894 | 同上 | 同上 |
| 6年 | 2018-01-02—2023-12-27 | 433,138 | 同上 | 同上 |

标签为`Ref($close,-2)/Ref($close,-1)-1`，即信号日t之后，t+1收盘至t+2收盘的一日收益。
分段边界预留后续两个交易日；训练采用Qlib默认截面标准化标签，IC评价采用原始收益。
输出作为股票相对分数，不直接解释为收益率数值；输入保留Alpha158默认表达式。

| 方法 | 训练期选择依据 | 候选配置 |
| --- | --- | --- |
| Full-158 | 不筛选 | 158维 |
| Gain Top-K | 仅训练期固定100轮LightGBM的累计分裂增益 | K＝20／40／60／80 |
| RankIC Top-K | 单因子逐日截面RankIC的时间均值绝对值 | 同上 |
| Redundancy-Aware | 单因子质量与已选因子的平均相关性冗余折扣 | 同上，λ＝0.1／0.5／1 |

质量为`q_j = abs(mean_t(Spearman_i(x_j, future_return)))`；
冗余为`R_jk = mean_t(abs(Spearman_i(x_j, x_k)))`。
贪心选择最大化`q_j * (1 - lambda * mean(R_j,S))`，逐次加入直到选满K个。
这是相关性去冗余思想的具体应用，不保证全局最优或条件增量信息，不主张算法原创。
λ＝0等价于RankIC Top-K，最新网格不再重复列出。

每个不同子集独立训练LightGBM，固定超参数及种子42，按2024年MSE早停；
再按2024年平均日度Pearson IC选择各方法的K与λ，平分时优先少特征、再优先小λ。
2025年收益不用于本轮配置选择。输入未额外做行业中性化。

最新63组配置对应53个不同特征子集。上一版有50个子集，补充0.1只新增训练3个模型；
另9个弱惩罚子集与对应RankIC集合相同；历史增量比较已随旧输出归档。
63是当前网格数量，不是63次独立新训练；前后两轮累计尝试的配置多于当前网格。

## 特征筛选结果（2025年事后评价）

IC／RankIC基于241个共同有效信号日。收益为2025-01-03至2025-12-31、242个交易日的
**模拟扣费累计收益**，非完整自然年口径。同期沪深300价格指数累计收益21.19%，不是全收益指数。

| 窗口 | 方法 | K | λ | 测试IC | 测试RankIC | 净累计收益 | 最大回撤 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3年 | Full-158 | 158 | — | 0.00598 | 0.02283 | 21.24% | -6.18% |
| 3年 | Gain | 80 | — | 0.00443 | 0.02015 | 14.47% | -5.47% |
| 3年 | RankIC | 40 | — | 0.00750 | 0.02832 | 26.55% | -5.06% |
| 3年 | Redundancy | 40 | 1 | 0.00981 | 0.02887 | 27.19% | -5.35% |
| 5年 | Full-158 | 158 | — | 0.01411 | 0.01479 | 32.37% | -9.37% |
| 5年 | Gain | 60 | — | 0.01700 | 0.01653 | 27.86% | -9.65% |
| 5年 | RankIC | 80 | — | 0.00690 | 0.01090 | 36.34% | -10.90% |
| 5年 | Redundancy | 60 | 1 | 0.00752 | 0.01019 | 30.59% | -9.89% |
| 6年 | Full-158 | 158 | — | 0.01674 | 0.01853 | 31.14% | -10.42% |
| 6年 | Gain | 40 | — | 0.02240 | 0.02436 | 39.00% | -9.04% |
| 6年 | RankIC | 40 | — | 0.01333 | 0.01490 | 36.87% | -10.06% |
| 6年 | Redundancy | 40 | 0.1 | 0.01333 | 0.01490 | 36.87% | -10.06% |

![验证选中方案与窗口子组的净值和回撤](output/figures/nav_drawdown.png)

完整的窗口对照、模型IC／RankIC、季度热图、同时区间、费用及风险图见[展示首页](output/index.html)，
各图均提供PNG和SVG版本。

筛选方法没有跨窗口的稳定赢家。6年Gain-40相对Full的IC差为0.00566，20日分块Bootstrap
95%区间[-0.00079, 0.01171]；相对财富年化6.25%，区间[-7.74%, 23.89%]，均跨0。
相对财富年化不是两项年化收益率的百分点差。使用3000次循环块重采样，另报告10／40日敏感性，未校正多重比较。
较高点估计不构成稳定增量或风险调整后Alpha的证据。

### 简单模型与选择偏差补充

新实验沿用上述股票、标签、训练／验证／评价日期，对等权组合与Ridge补足同股票池对照。
线性模型只在训练集拟合中位数填补和标准化；树模型仍使用原生缺失值处理，因此这是
同信息集下的完整建模流程比较，不是只改变回归器的消融。等权方向由训练期单因子平均RankIC决定。
Ridge最小化`mean((y-Xβ-b)^2) + λ||β||²`，λ在0.0001／0.001／0.01／0.1／1中按2024年IC选择。
三个窗口均选λ=1，处于网格边界；未利用2025年表现继续扩大网格。

| 训练窗口 | Full LightGBM IC／RankIC | Ridge IC／RankIC | 等权 IC／RankIC |
| --- | --- | --- | --- |
| 3年 | 0.00598／0.02283 | 0.00311／0.02610 | -0.00299／0.02419 |
| 5年 | 0.01411／0.01479 | 0.01683／0.02173 | -0.00250／0.02305 |
| 6年 | 0.01674／0.01853 | 0.01622／0.02211 | -0.00266／0.02311 |

同窗口Full相对Ridge的配对IC和RankIC主区间均跨0，不能确认非线性增量。
九组“筛选减同窗口Full”的IC差值同时95%区间（20日块）也全部跨0；
6年Gain的IC差区间为[-0.00277, 0.01409]。该校正只覆盖当前九组IC比较；RankIC另成一个比较族，
不覆盖过去研究尝试，也不将已查看的2025年恢复为盲测。
6年Gain季度IC为0.03121／0.04364／-0.01113／0.02991，揭示全年正均值下的阶段失效。
详见[当前结果](output/README.md)与[模型对比图](output/figures/model_comparison.png)。线性模型只做预测对照，没有线性交易模拟。

6年冗余方案与RankIC集合相同，36项方法／费用结果对应33个不同模拟。
补充0.1未改变选中信号，最新结果复用原模拟并重新校验，不是新增36次交易模拟。

## 数据与执行假设

BaoStock量价数据覆盖2017-10-09至2025-12-31，2017年用于预热。
已准备历史沪深300与中证500成员并集1377只股票、2,515,411条日线、836份周度名单；
**当前研究只用历史沪深300**。名单在查询日之后首个交易日起启用，不是认证的官方逐日成分。
供应商复权及历史修订不具备经认证的时点数据库保证，原始响应与质量例外保留核查记录。

Qlib TopkDropout目标50股、换出参数5、初始1亿元、下一交易日收盘执行。
单股每日成交不超过原始成交量1%和5万股，预留1股缓冲；统一200股买入单位。
处理停牌、常规涨跌停及IPO特殊参考日；保守近似不等于完整板块规则或真实竞价撮合。

| 场景 | 买入 | 卖出 | 每笔最低费用 |
| --- | ---: | ---: | ---: |
| 零费用 | 0 | 0 | 0 |
| 主费用代理 | 0.05% | 0.15% | 5元 |
| 每边额外5bps | 0.10% | 0.20% | 5元 |

费用为固定代理，未逐日还原券商与税费账单；额外5bps是假设摩擦，不是实测滑点或市场冲击。
各方案平均现金约22%—47%，实际并非恒定95%仓位，现金及持仓差异仍需归因。
行业使用固定2021年底分类代理，行业与市值暴露仅作诊断，不是动态风险模型或组合中性化约束。
期末按模拟账面估值，不强制清仓；当前结果未发现期末未解决报价持仓。
内部核查证明计算和账本一致，不证明数据完美或真实成交。

## 代码入口与复用范围

| 模块 | 入口 |
| --- | --- |
| 数据接入与验收 | [prepare_expanded_data.py](src/prepare_expanded_data.py)、[verify_expanded_data.py](src/verify_expanded_data.py) |
| Alpha158与基线 | [hs300_features.py](src/hs300_features.py)、[hs300_baseline.py](src/hs300_baseline.py)、[hs300_history_length.py](src/hs300_history_length.py) |
| 特征选择与交叉实验 | [feature_selection.py](src/feature_selection.py)、[hs300_window_selection.py](src/hs300_window_selection.py) |
| 执行与回测 | [hs300_execution.py](src/hs300_execution.py)、[hs300_backtest.py](src/hs300_backtest.py)、[hs300_window_backtest.py](src/hs300_window_backtest.py) |
| 独立校验 | [verify_hs300_window_selection.py](docs/verify_hs300_window_selection.py)、[verify_hs300_backtest.py](docs/verify_hs300_backtest.py) |
| 简单模型与稳健性补充 | [hs300_review.py](src/hs300_review.py)、[verify_hs300_review.py](docs/verify_hs300_review.py) |

Qlib提供Alpha158、数据接口、LGBModel、TopkDropout与回测账户；LightGBM提供树模型训练。
本项目完成数据适配与审计、筛选实现、窗口控制实验、统计比较、执行约束适配和账本复核。
不克隆完整Qlib、不修改包内部源码；仅复用附来源哈希及许可证的[官方转换脚本](third_party/qlib/provenance.json)。

## 本地运行与复核

已验证环境：Windows x64、Python 3.9.7、pyqlib 0.9.7、LightGBM 4.6.0，CPU运行。
[requirements.txt](requirements.txt)固定直接依赖，[requirements-lock.txt](requirements-lock.txt)保存完整环境。
以下使用项目已有独立`.venv`，不安装依赖或下载数据：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe docs/build_presentation.py --publish --pdf
.\.venv\Scripts\python.exe docs/verify_published_results.py
```

展示生成器只读取`configs/presentation.yaml`固定的已核验实验，导出当前表格、八组PNG／SVG图、
离线筛选首页及六页PDF。新成果校验通过后，先把整个旧`output/`移至本地归档、核对哈希，再发布。
不重训或重新模拟。无本地行情时，可用标准库运行`python docs/verify_published_results.py`检查发布数据与文件哈希。
重新做研究的入口为：

```powershell
.\.venv\Scripts\python.exe -m src.hs300_window_selection
.\.venv\Scripts\python.exe -m src.hs300_window_backtest
.\.venv\Scripts\python.exe -m src.hs300_review
```

配置见[hs300_window_selection.yaml](configs/hs300_window_selection.yaml)。`history_run`为已校验的Full参考模型目录；
`reuse_study`为上一版实验，用于校验后复用。首次复现需先准备数据、运行Full基线与窗口实验并更新实际路径；
不复用旧实验时移除`reuse_study`。执行审计还需已核验的2026年交易日历与来源校验作为模拟器边界，
路径见[执行入口](src/hs300_window_backtest.py)，不加载2026年价格。
大文件未入库，上述增量命令不是新环境一键复现；采集及基线流程见[历史技术记录](docs/research-history.md)。
历史研究脚本可能产生旧格式导出；完成研究和审计后，更新展示配置中的运行路径，再用展示生成器统一发布。

`data/`、`.venv/`、`results/`、`mlruns/`由Git忽略；`output/`只保留汇总指标、图表和报告，不发布金融原始数据。

## 当前成果与历史归档

| 版本 | 内容 | 定位 |
| --- | --- | --- |
| [展示成果](output/README.md) | 当前研究的汇总、八组图与唯一PDF | 唯一公开成果入口 |
| `results/hs300_window_selection/20261203T143819146617Z` | 3／5／6年 × 四方法，λ＝0.1／0.5／1 | 当前树模型证据来源，本地保留 |
| `results/hs300_review/20261204T050711422338Z` | 等权／Ridge、季度与同时区间 | 当前补充证据来源，本地保留 |
| `local/output-archive/` | 所有重建前的旧输出完整快照 | 包含旧网格、旧窗口、旧指标与旧图 |
| `local/pdf-archive-20261204/` | 前期60股PDF、草稿与旧报告源文件 | 更早报告归档，不随Git发布 |

[历史说明全文](docs/research-history.md)保留旧配置、修复记录及结果；不破坏性删除旧代码和实验，避免失去证据链。
