# 当前实验的复现与版本边界

当前主研究为基于机器学习的量价Alpha因子筛选与组合，使用历史沪深300股票池，训练窗口比较作为控制实验；补充实验更新至2026-12-04。
所有旧输出（包括旧`metrics/`、筛选网格、窗口实验与图表）已整体移至`local/output-archive/`，
不能与当前数据拼接比较；更早的PDF归档位于`local/pdf-archive-20261204/`。
原始数据、虚拟环境、模型和逐笔账本保留在本地忽略目录；公开仓库包含研究代码、配置、汇总证据、图表和报告。

## 1. 阅读已发布证据

无需下载行情，打开`output/index.html`查看完整图表与可筛选模型表，或阅读`output/README.md`。
当前CSV在`output/tables/`，审计、协议与摘要在`output/evidence/`；8组图表提供PNG及SVG。
展示页、图表、报告和下载表格使用中文；IC、RankIC及必要的库名／文件格式保留。
`output/tables/`为中文表头与方法名，数值原精度不变；程序复核用原始表保存在`output/evidence/data/`。
CSV／JSON保留原始精度，README与PDF做展示舍入。
可用任意Python 3运行`python docs/verify_published_results.py`，仅用标准库检查配置数量、
验证选择、季度加权IC、收益摘要及区间均值的一致性；这项检查不需要本地行情，也不替代原始数据审计。
`output/pdf/`仅保留一份最新PDF：`research-report.pdf`；同名HTML为可编辑来源，
`research-report-inputs.json`记录输入，`research-report-validation.json`记录渲染检查。
生成器为`docs/build_current_report.py`，不会生成重复PDF。
旧PDF、开发草稿及旧报告源文件已移至`local/pdf-archive-20261204/`，不随Git发布。
旧60股报告生成器`docs/build_report.py`改为写入`local/legacy-reports/`，避免覆盖当前报告。

## 2. 当前机器上复核（已经执行）

从仓库根目录运行：

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe docs/verify_hs300_window_selection.py results/hs300_window_selection/20261203T143819146617Z
.\.venv\Scripts\python.exe docs/verify_hs300_backtest.py results/hs300_window_selection/20261203T143819146617Z/backtests/20261203T144044799638Z
.\.venv\Scripts\python.exe docs/verify_hs300_review.py results/hs300_review/20261204T050711422338Z
```

前三项分别检查51个测试、12组树预测和36项账本；最后一项检查原始缓存／结果哈希、训练期
预处理参数、18组验证预测、6组评价预测、独立相关性及63组验证选择。审计会写回各自的审计JSON。
内部复核支持计算一致性，不证明供应商时点质量或真实可成交性。

## 3. 重跑新增实验（已有本地输入）

```powershell
.\.venv\Scripts\python.exe -m src.hs300_review
.\.venv\Scripts\python.exe docs/verify_hs300_review.py
.\.venv\Scripts\python.exe docs/build_presentation.py --publish --pdf
```

配置`configs/hs300_review.yaml`指向原实验。新运行写入新的带UTC时间戳目录，旧结果不覆盖；
`results/hs300_review/latest.json`指向最近成功运行。完成研究与原始审计后，
将`configs/presentation.yaml`的`review_run`与`selection_study`更新为核验后的实际路径，
使用`docs/build_presentation.py --publish --pdf`生成统一成果包。
研究脚本保留原始实现以便校验其来源哈希，可能暂时导出旧格式目录；展示发布会将整个旧`output/`归档后替换。
因此应以展示发布命令作为研究后的最后一步，不单独依赖历史导出。
线性训练及原始行情不上传。展示生成器只读取结果，生成离线HTML、图表、表格和PDF，不重新训练或模拟。
固定2个数值库线程、种子42，CPU运行；Bootstrap共用日期保留截面和时间上的配对关系。

## 归档与只重建展示

```powershell
.\.venv\Scripts\python.exe docs/build_presentation.py --publish --pdf
python docs/verify_published_results.py
```

生成器先在`tmp/presentation-<UTC时间>/`准备完整成果并核对数值；通过后，将旧`output/`整体移至
`local/output-archive/<UTC时间>/`，逐文件校验SHA256并保存`archive-manifest.json`，再发布新成果。
不加`--publish`只生成临时预览，不更改当前`output/`。PDF仍仅保留`output/pdf/research-report.pdf`一份。
若文件被IDE／阅读器占用，Windows可能拒绝目录移动，需关闭相应预览后继续；不会主动终止阅读器。

## 4. 新机器从头运行的前提

已验证：Windows x64、CPython 3.9.7、pyqlib 0.9.7、LightGBM 4.6.0、scikit-learn 1.5.2。
保持原环境用于复核历史结果；迁移Python版本需另建环境并重新验证，不能直接宣称跨版本数值完全一致。
`requirements.txt`固定直接依赖，`requirements-lock.txt`记录原完整环境。
报告渲染独立使用本地Edge及本地PyMuPDF工具，不属于模型训练依赖。

以下是依赖顺序，**不是干净克隆后一条命令完成全部重现的承诺**：

```powershell
# 在独立新目录准备数据，避免覆盖已审计快照
.\.venv\Scripts\python.exe src/prepare_expanded_data.py --stage all --workers 2
.\.venv\Scripts\python.exe src/verify_expanded_data.py
.\.venv\Scripts\python.exe -m src.hs300_baseline --full
.\.venv\Scripts\python.exe -m src.hs300_history_length --config configs/hs300_history_length_2025.yaml
# 将 hs300_window_selection.yaml 的 history_run 更新为本机上一步的新目录
# 无历史实验可复用时删除 reuse_study，再运行：
.\.venv\Scripts\python.exe -m src.hs300_window_selection
.\.venv\Scripts\python.exe -m src.hs300_window_backtest
# 将 hs300_review.yaml 的 study 更新为本机新目录
.\.venv\Scripts\python.exe -m src.hs300_review
```

新下载需要网络和供应商SDK；修订后的行情可能无法匹配现存哈希。数据质量例外、历史代码变更与
复权处理必须重新审计，不能删除审计断言以强行通过。数据路径及详细修复记录见
`docs/research-history.md`。新机器需重新取得后续交易日历并更新执行脚本的日历路径；
该日历只确定模拟器边界，不包含未来价格。目前这部分仍依赖本地审计资产，尚未封装成可移植数据包。

## 结果解释约束

- 2025年是时间外事后评价，不是当前研究的新盲测，也没有把已发生的2026年伪称为留存评价。
- 当前63组网格、53个不同子集不等于63次独立训练；本轮新增18组线性候选，不计为新因子筛选配置。
- 36项费用场景对应33个不同模拟；本轮复核旧模拟，没有新增36次交易运行。
- 27.19%是验证IC统一选中树方案的模拟净累计收益；39.00%是6年Gain子组结果，均非实盘或风险中性Alpha。
- 单一评价年、供应商时点保证不足、周度成分代理及执行近似仍限制结论。

后续真正增强证据的做法是冻结研究规则并取得尚未查看的数据，再做多个评价起点的walk-forward验证；
已查看区间上的事后滚动回测只能补充稳健性诊断，不能重新命名为盲测。
