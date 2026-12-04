# 当前研究成果展示

只保留当前版本；本目录由已核验结果重新生成，不混入历史阶段文件。

- [离线展示首页](index.html)：图表与数据已嵌入，无需网络，可按训练窗口、指标和费用筛选。
- [最新研究报告（唯一PDF）](pdf/research-report.pdf) · [报告HTML](pdf/research-report.html)
- [模型对比](tables/model_comparison.csv) · [63组筛选配置](tables/selector_validation_grid.csv) · [18组线性配置](tables/linear_validation_grid.csv)
- [36项费用场景](tables/backtest_comparison.csv) · [每日组合汇总](tables/daily_portfolio.csv)
- [三档费用收益与夏普](tables/risk_adjusted_returns.csv) · [全部费用情景每日净值](tables/daily_portfolio_by_fee.csv)
- [季度IC](tables/quarterly_ic.csv) · [市场暴露](tables/market_exposure.csv)
- [研究摘要](evidence/summary.json) · [同时区间](evidence/simultaneous_intervals.json) · [发布检查](evidence/publication_validation.json)

## 研究结论

2024年验证IC统一选中3年窗口去冗余筛选-40、λ=1；2025年IC为0.00981，模拟净累计收益27.19%，最大回撤5.35%。
6年增益筛选-40的IC为0.02240、模拟净累计收益39.00%，是窗口子组结果。筛选和非线性增量尚未确认；多组比较主区间跨0，存在季度失效。

2025年已在前期研究中被查看，本次是事后时间外评价，不是新盲测。当前日期为2026年，评价数据仍截至2025年，未冒充最新市场绩效。

## 目录与使用

`figures/`提供8组中文PNG／SVG图；`tables/`提供中文字段、中文方法名的CSV，保留数值原始精度。
收益和权重以小数表示；`evidence/data/`保留程序复核用的原始字段，`evidence/`保留研究协议、来源及审计。
夏普由每日扣费收益按252日年化、无风险利率为0、样本标准差计算；完整定义见`evidence/return_metrics_policy.json`。
首页嵌入图表和筛选所需数据，单独复制HTML也可离线查看；下载CSV／PDF／SVG需要连同对应目录一起复制。

从仓库根目录重建：`.\.venv\Scripts\python.exe docs/build_presentation.py --publish --pdf`。
发布前先生成并校验新成果，再将整个旧`output/`移至`local/output-archive/`，核对归档哈希后发布。
原始行情、逐股预测与模型不在本目录；这里只导出组合级日度汇总。详见[复现说明](../docs/REPRODUCIBILITY.md)。
