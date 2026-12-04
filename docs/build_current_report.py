"""Build the six-page current-study HTML; --pdf prints with local Edge.

No model fitting. Run verify_hs300_review.py first. PDF rendering QA uses the
existing local PyMuPDF tools, separately from the training environment.
"""

import argparse
import base64
import hashlib
import html
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'output'
OUT = OUTPUT / 'pdf'
REVIEW = OUTPUT / 'evidence'
TABLES = OUTPUT / 'evidence/data'
USED = set()


def read(path):
    USED.add(path)
    return pd.read_csv(path) if path.suffix == '.csv' else json.loads(path.read_text(encoding='utf-8'))


def table(headers, rows):
    return '<table><thead><tr>' + ''.join(f'<th>{html.escape(str(v))}</th>' for v in headers) + '</tr></thead><tbody>' + ''.join(
        '<tr>' + ''.join(f'<td>{html.escape(str(v))}</td>' for v in row) + '</tr>' for row in rows) + '</tbody></table>'


def picture(path, caption):
    USED.add(path)
    encoded = base64.b64encode(path.read_bytes()).decode('ascii')
    return f'<figure><img src="data:image/png;base64,{encoded}"><figcaption>{caption}</figcaption></figure>'


def charts():
    figures = OUTPUT / 'figures'
    for filename in ['simultaneous_intervals.png', 'nav_drawdown.png']:
        if not (figures / filename).exists():
            raise FileNotFoundError('Generate current figures with docs/build_presentation.py first')
    return figures


def build():
    summary = read(REVIEW / 'summary.json')
    assert summary['passed'] and read(REVIEW / 'linear_audit.json')['passed']
    models = read(TABLES / 'model_comparison.csv')
    comparisons = read(TABLES / 'backtest_comparison.csv')
    risk_metrics = read(TABLES / 'risk_adjusted_returns.csv')
    read(REVIEW / 'linear_protocol.json')
    figures = charts()
    pages = []
    pages.append(('研究结论', '''
<div class="eyebrow">量化研究报告 · 2026-12-04</div>
<h1>基于机器学习的量价Alpha因子<br>筛选与组合研究</h1>
<p class="subtitle">历史沪深300 · Alpha158 · LightGBM / 岭回归 · 2025年事后评价</p>
<div class="notice">研究定位：2025年已在前期迭代中被查看，本报告不是一次新的独立盲测。全部数字来自本地实际运行；收益均为模拟。</div>
<h2>问题与独立工作</h2>
<p>从158个量价特征中筛选子集，能否改善未来收益预测？改善是否依赖训练历史长度，能否优于简单线性模型？本项目复用Qlib基础组件，自行实现数据审计、训练期筛选、窗口控制实验、统计诊断与成交账本复核。</p>
<div class="cards"><div><strong>63 + 18</strong><span>筛选配置 + 新增线性配置</span></div><div><strong>241</strong><span>共同有效信号日</span></div><div><strong>27.19%</strong><span>验证选中方案模拟净累计收益</span></div></div>
<h2>主要发现</h2>
<ol><li><b>验证选择和评价期最佳不能混为一谈。</b>原63组配置按2024年平均IC统一选择，得到3年窗口去冗余筛选-40、λ=1；2025年IC 0.00981，模拟净累计收益27.19%、最大回撤5.35%。</li>
<li><b>特征筛选没有跨窗口稳定赢家。</b>6年增益筛选-40的IC为0.02240，全因子为0.01674；九组IC差值的同时95%主区间全部跨0。</li>
<li><b>非线性增量未确认。</b>同窗口全因子 LightGBM与验证选出的岭回归相比，IC和RankIC差值的逐项95%主区间均跨0。</li>
<li><b>全年平均掩盖阶段失效。</b>6年增益筛选第三季度IC为-0.01113；价格指数贝塔系数与实际现金仓位差异也限制收益解释。</li></ol>
<p class="small">39.00%为6年增益筛选子组的模拟净累计收益，不是验证集统一选择策略的收益。较高点估计不构成稳定Alpha证据。数据范围、费用与容量假设见第2、5页。</p>
'''))
    pages.append(('数据与评价协议', '''
<h1>先固定信息边界，再比较结果</h1>
<h2>数据范围与股票池</h2>
<p>BaoStock数据覆盖2017-10-09至2025-12-31，2017年用于特征预热。采集历史沪深300与中证500成员并集1377只股票、2,515,411条日线、836份周度名单；当前建模只用历史沪深300。</p>
<p>周度名单在查询日之后首个交易日起生效。该规则避免当日名单提前启用，但仍不能还原正式逐日调入调出，也没有供应商认证的严格时点数据保证。</p>
''' + table(['窗口', '训练信号区间', '训练样本'], [
    ['3年', '2021-01-04 至 2023-12-27', '217,306'],
    ['5年', '2019-01-02 至 2023-12-27', '362,894'],
    ['6年', '2018-01-02 至 2023-12-27', '433,138']]) + '''
<p>验证信号：2024-01-02至12-27，71,900个学习样本。评价信号：2025-01-02至12-29，共241个有效日。三个窗口共用验证、评价日期和标签。</p>
<h2>标签、预处理与时序</h2>
<div class="formula">y(t,i) = close(t+2,i) / close(t+1,i) - 1</div>
<p>信号在t日收盘后计算，在t+1日收盘执行；预测的是t+1至t+2的一日收益。按交易日历清理分段末尾，训练最晚标签用价为2023-12-29，验证最晚为2024-12-31。未知未来收益保持缺失，不据此删除推断信号。</p>
<p>沿用Qlib Alpha158表达式；学习标签为Qlib默认截面标准化标签，预测评价使用原始收益。线性模型的中位数填补、标准化处理仅在训练有效标签样本拟合，之后冻结；树模型保留原生缺失值处理。</p>
<h2>质量控制与未解决限制</h2>
<p>核查原价与复权价、原始成交股数、停牌、代码更名及质量例外；保留源响应和哈希。质量隔离窗口有明确股票与日期范围。以上属于内部一致性控制，不能替代独立数据源、正式企业行为现金结算或完美的历史成分记录。</p>
<p class="small">数据并集是下载范围，不是每天的可投股票数量；不同窗口不仅改变长度，也改变训练环境、样本量与早停轮数，不能解释为纯粹的“多一年数据”因果效应。</p>
'''))
    selected = models.loc[models.method.isin(['full158', 'ridge', 'signed_equal'])]
    rows = []
    for w, name in [('three_years', '3年'), ('five_years', '5年'), ('six_years', '6年')]:
        for method, label in [('signed_equal', '方向等权'), ('ridge', '岭回归'), ('full158', '全因子 LightGBM')]:
            r = selected.loc[selected.window.eq(w) & selected.method.eq(method)].iloc[0]
            rows.append([name, label, f'{r.validation_ic:.5f}', f'{r.test_ic:.5f}', f'{r.test_rank_ic:.5f}'])
    pages.append(('模型与简单对照', '''
<h1>相同信息集下比较完整流程</h1>
<h2>训练期筛选与验证选择</h2>
<p>增益筛选使用训练期100轮LightGBM的累计分裂增益；RankIC使用单因子平均日度斯皮尔曼相关的绝对值q；去冗余法使用逐日绝对斯皮尔曼相关的时间平均R，贪心加入得分最高的特征：</p>
<div class="formula">score(j | S) = q(j) × [1 - λ × mean(R(j,S))]</div>
<p>K为20／40／60／80，λ为0.1／0.5／1；每窗口21组，合计63组配置，对应53个不同子集。固定树超参数与种子42，2024年MSE早停，再按2024年平均IC选择K和λ。贪心去冗余是已有思想的应用，不主张算法原创。</p>
<h2>新增18组简单模型配置</h2>
<p>等权：标准化因子乘以训练期平均RankIC方向后取均值。岭回归最小化平均平方误差加λ乘系数L2平方，scikit-learn的alpha设为n_train×λ。每窗口比较五个λ，从0.0001至1；三个窗口均选1，处于网格上边界。</p>
''' + table(['窗口', '模型', '2024 IC', '2025 IC', '2025 RankIC'], rows) + '''
<p>三个同窗口全因子减岭回归的平均IC差为0.00287／-0.00272／0.00052，20日块配对区间均跨0。只在线性候选中按验证IC统一选窗口，选中6年岭回归；只在树候选中选，选中3年去冗余筛选。</p>
<p class="small">线性与树的缺失值处理不同，故不是只替换回归器的纯消融。未扩大正则网格以追求评价优势。线性模型只做预测评价，没有新增线性交易模拟。</p>
'''))
    pages.append(('不确定性与阶段失效', '''
<h1>检验差值，而不只比较点估计</h1>
<p>在共同日期上对方法减同窗口全因子的差值做循环移动块自助法，重复3000次；主块长20日，10／40日作敏感性分析。股票不作为独立时间观测重新抽样。</p>
''' + picture(figures / 'simultaneous_intervals.png', 'IC与RankIC各九组差值的近似同时95%区间，均跨0；重复子集保留其完全相关性。') + '''
<p>共用日期抽样，中心化均值误差按自助法标准差缩放，以最大绝对统计量的95%分位数构造同时区间。6年增益筛选减全因子的IC差0.00566，主同时区间[-0.00277, 0.01409]；原逐项区间为[-0.00079, 0.01171]。</p>
''' + table(['模型', '第一季度IC', '第二季度IC', '第三季度IC', '第四季度IC'], [
 ['3年去冗余筛选', '.02083', '.02705', '-.04071', '.03864'],
 ['6年全因子', '.03595', '.03635', '-.02579', '.02598'],
 ['6年增益筛选', '.03121', '.04364', '-.01113', '.02991'],
 ['6年岭回归', '.03040', '.02778', '-.01407', '.02479']]) + '''
<p>季度为事后描述，不能据此再反向交易坏季度并称为独立评价。全年平均IC为正不意味着每个阶段有效；区间跨0也不证明方法等效。</p>
<p class="small">同时校正仅覆盖当前9组IC差值，RankIC另成一族，不能声称两个族联合95%覆盖。该方法不覆盖全部研究历史，也不消除自适应选参造成的偏差。单年观测限制精度。</p>
'''))
    cost_rows = []
    for case, label in [('three_years_full158','3年全因子'),('three_years_redundancy','验证选择：3年去冗余筛选'),('six_years_full158','6年全因子'),('six_years_gain','子组：6年增益筛选')]:
        group = comparisons.loc[comparisons.case_id.eq(case)].set_index('scenario')
        extra_sharpe = risk_metrics.loc[risk_metrics.case_id.eq(case) & risk_metrics.scenario.eq('plus_five_bps_each_side'), 'annualized_sharpe'].iloc[0]
        cost_rows.append([label, f"{group.loc['zero','total_return']:.2%}", f"{group.loc['official_fee_proxy','total_return']:.2%}",
                         f"{group.loc['plus_five_bps_each_side','total_return']:.2%}", f'{extra_sharpe:.2f}', f"{group.loc['official_fee_proxy','max_drawdown']:.2%}"])
    pages.append(('交易结果与风险边界', '''
<h1>模拟收益需要连同仓位解释</h1>
<p>Qlib TopkDropout目标50股、换出参数5、初始1亿元；下一交易日收盘执行。2025-01-03至12-31共242个交易日，收益为累计口径，非完整自然年。同期沪深300价格指数累计21.19%。</p>
''' + picture(figures / 'nav_drawdown.png', '既有净值与回撤重绘；本轮未新增交易模拟。价格指数不含分红。') + table(
 ['方案', '零费收益', '主费用收益', '额外摩擦收益', '额外摩擦夏普', '主费用回撤'], cost_rows) + '''
<p>主费用为买入0.05%、卖出0.15%、最低5元。每日单股成交限制为原始日成交量1%及5万股，预留1股缓冲；统一200股买入单位。处理停牌与常规涨跌停，仍是日频保守近似。附加5基点是假设摩擦，不是实测滑点或冲击。</p>
<p class="small">夏普按每日扣费收益计算，使用样本标准差、252日年化、无风险利率为0；全部36项费用情景的收益、夏普与每日净值均随成果发布，可独立复核。</p>
<p>验证选中方案平均现金45.13%，单市场贝塔系数约0.524；6年增益筛选分别为24.55%、0.896。单市场回归采用5／20阶异方差与自相关稳健协方差诊断，假设无风险利率设为0，未控制动态行业、市值与其他风格。回归截距不是被确认的风险调整后Alpha。</p>
<p class="small">固定2021年底行业分类仅作暴露代理。36项场景包含相同信号的复用，对应33个不同模拟。期末账面估值、不强制清仓；内部账本通过不等于真实撮合、完整企业行为现金结算或实盘收益。</p>
'''))
    pages.append(('复现、贡献与后续验证', '''
<h1>可追踪的证据，比单一好数字更重要</h1>
<h2>本轮实际完成的验证</h2>
<ul><li>51项单元测试通过，覆盖标签边界、历史成分生效、缺失标签、筛选、执行与统计约束。</li>
<li>既有12组树模型恢复与选择审计重跑通过；36项费用场景的成交账本重建通过。</li>
<li>新增独立审计重建训练中位数／均值／标准差及因子方向，核对18段验证和6段评价预测，独立计算皮尔逊／斯皮尔曼，检查原63组的统一验证选择；24段全部通过。</li>
<li>保存协议、依赖版本、输入与结果哈希；旧实验保留，当前报告引用本轮明确版本。</li></ul>
<h2>复现入口（仓库根目录，本地输入已存在）</h2>
<pre>.\\.venv\\Scripts\\python.exe -m unittest discover -s tests -v
.\\.venv\\Scripts\\python.exe -m src.hs300_review
.\\.venv\\Scripts\\python.exe docs/verify_hs300_review.py
.\\.venv\\Scripts\\python.exe docs/build_presentation.py --publish --pdf</pre>
<p>研究配置：configs/hs300_review.yaml；展示配置：configs/presentation.yaml。当前结果：output/tables/与output/evidence/，交互展示：output/index.html。新机器的数据前提见docs/REPRODUCIBILITY.md；原始行情、模型、环境未随Git分发。</p>
<h2>框架与项目实现边界</h2>
<p>Qlib提供Alpha158、数据接口、LGBModel、TopkDropout、账户与模拟器；LightGBM与scikit-learn提供学习算法。本项目负责数据适配审计、筛选实现、控制实验、统计诊断、执行约束适配及独立复核。未修改Qlib内部源码。</p>
<h2>结论与下一步</h2>
<p>当前比较中，筛选方法的点估计排序随窗口与季度变化，尚未确认稳定非线性Alpha，也没有确定普遍最优训练窗口。后续应冻结规则后取得真正未查看的数据，增加多个评价起点、可信历史成分及动态风险模型；不能把同一区间的反复研究重新命名为盲测。</p>
<p class="small">方法参考：Qlib 0.9.7官方策略文档；scikit-learn 岭回归目标定义。研究入口与数字依据见仓库README、docs/REPRODUCIBILITY.md及output/evidence/。output/pdf仅保留当前研究报告。</p>
<p class="small"><a href="https://qlib.readthedocs.io/en/stable/component/strategy.html">Qlib策略文档</a> · <a href="https://scikit-learn.org/1.5/modules/generated/sklearn.linear_model.Ridge.html">岭回归文档（1.5）</a></p>
'''))
    css = '''
@page { size:A4; margin:0; }
* { box-sizing:border-box; }
body { margin:0; background:#e9edf1; color:#1e2c3a; font-family:"Microsoft YaHei","Noto Sans CJK SC",sans-serif; font-size:9.3pt; line-height:1.62; }
.page { position:relative; background:white; width:210mm; height:297mm; padding:15mm 16mm 17mm; margin:8mm auto; overflow:hidden; page-break-after:always; }
.page:last-child { page-break-after:auto; }
.running { color:#177e89; border-bottom:1px solid #bdccd4; padding-bottom:3mm; margin-bottom:7mm; font-size:8.2pt; letter-spacing:.3px; }
h1 { font-size:23pt; line-height:1.42; margin:0 0 5mm; font-weight:700; }
h2 { color:#177e89; font-size:12pt; margin:5mm 0 2mm; }
p { margin:2.5mm 0; }
.eyebrow { font-size:8.5pt; color:#177e89; letter-spacing:1px; margin-bottom:5mm; }
.subtitle { color:#637585; font-size:11pt; margin-bottom:6mm; }
.notice { background:#eaf4f4; border-left:3px solid #177e89; padding:3mm 4mm; margin:5mm 0; }
.cards { display:flex; gap:3mm; margin:6mm 0; }
.cards div { flex:1; background:#f0f4f7; padding:4mm 3mm; }
.cards strong { display:block; font-size:22pt; color:#177e89; }
.cards span { display:block; font-size:8pt; }
table { width:100%; border-collapse:collapse; font-size:8.4pt; margin:3mm 0; }
th { text-align:left; background:#eaf1f4; color:#244453; }
th,td { padding:2mm 1.7mm; border-bottom:1px solid #dbe3e8; }
figure { margin:3mm 0; }
figure img { display:block; width:100%; }
figcaption,.small { font-size:8pt; color:#607080; line-height:1.6; }
ul,ol { padding-left:5mm; margin:3mm 0; }
li { padding-left:1mm; margin:2.5mm 0; }
.formula,pre { background:#f3f6f8; padding:3mm; font-family:Consolas,"Microsoft YaHei",monospace; font-size:8.5pt; white-space:pre-wrap; overflow-wrap:anywhere; }
.footer { position:absolute; bottom:8mm; left:16mm; right:16mm; display:flex; justify-content:space-between; border-top:1px solid #bdccd4; padding-top:2mm; color:#607080; font-size:7.5pt; }
a { color:#177e89; }
@media print { body {background:white;} .page {margin:0;} }
'''
    content = ''.join(f'<section class="page"><div class="running">量化研究 / {title}</div>{body}<div class="footer"><span>历史沪深300 · 事后研究 · 模拟结果</span><span>{i} / {len(pages)}</span></div></section>' for i,(title,body) in enumerate(pages,1))
    OUT.mkdir(exist_ok=True)
    target = OUT / 'research-report.html'
    target.write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>基于机器学习的量价Alpha因子筛选与组合研究</title><style>' + css + '</style><body>' + content + '</body></html>', encoding='utf-8')
    manifest = {'inputs': {str(p.relative_to(OUTPUT)).replace('\\', '/'): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(USED)},
                'builder_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'pages': len(pages),
                'report_scope': 'current HS300 retrospective 2025 study, not legacy 60-stock study'}
    (OUT / 'research-report-inputs.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return target


def main():
    global OUTPUT, OUT, REVIEW, TABLES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pdf', action='store_true')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'output')
    args = parser.parse_args()
    OUTPUT = args.output_root.resolve()
    OUT, REVIEW, TABLES = OUTPUT / 'pdf', OUTPUT / 'evidence', OUTPUT / 'evidence/data'
    target = build()
    print(f'HTML: {target}')
    if args.pdf:
        edge = Path('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe')
        if not edge.exists():
            raise FileNotFoundError('Local Edge unavailable; print the HTML as A4 without browser headers.')
        profile = ROOT / 'tmp/pdfs/edge-current-report'
        profile.mkdir(parents=True, exist_ok=True)
        pdf = OUT / 'research-report.pdf'
        subprocess.run([str(edge), '--headless', '--disable-gpu', '--disable-extensions',
            '--disable-background-networking', '--no-first-run', '--no-default-browser-check',
            '--no-pdf-header-footer', f'--user-data-dir={profile}', f'--print-to-pdf={pdf}',
            target.as_uri()], check=True, timeout=60, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if not pdf.exists():
            raise RuntimeError('Edge did not produce the report')
        print(f'PDF: {pdf}')


if __name__ == '__main__':
    main()
