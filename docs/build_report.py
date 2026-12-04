"""Build an eight-page research report from saved artifacts, without rerunning models.

Uses only the standard library. Print the resulting HTML with a local browser.
Default output is explicitly a development draft; --final-run requires completion.
"""

import argparse
import base64
import csv
import hashlib
import html
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NAMES = {'equal_weight': '等权组合', 'ridge': 'Ridge', 'lightgbm': '静态LightGBM',
         'static': '静态LightGBM', 'top40': '静态40特征', 'rolling': '三年滚动',
         'expanding': '扩展窗口', 'rolling_fixed_rounds': '固定2轮滚动'}
USED = set()


def load(path: Path):
    USED.add(path.resolve())
    if path.suffix == '.csv':
        with path.open(encoding='utf-8', newline='') as stream:
            return list(csv.DictReader(stream))
    return json.loads(path.read_text(encoding='utf-8'))


def latest(folder: str) -> Path:
    return Path(load(ROOT / folder / 'latest.json')['directory'])


def table(headers: list, rows: list) -> str:
    return '<table><thead><tr>' + ''.join(f'<th>{html.escape(str(v))}</th>' for v in headers) + '</tr></thead><tbody>' + ''.join(
        '<tr>' + ''.join(f'<td>{html.escape(str(v))}</td>' for v in row) + '</tr>' for row in rows) + '</tbody></table>'


def number(value, percent=False):
    if value in ['', None]:
        return '未定义'
    return f'{float(value):.2%}' if percent else f'{float(value):.6f}'


def image(path: Path, caption: str) -> str:
    USED.add(path.resolve())
    encoded = base64.b64encode(path.read_bytes()).decode('ascii')
    return f'<figure><img src="data:image/png;base64,{encoded}"><figcaption>{html.escape(caption)}</figcaption></figure>'


def build(final_run: Path = None) -> Path:
    USED.clear()
    comp, robust = latest('results/comparison_research'), latest('results/robustness')
    back, neutral = latest('results/backtest'), latest('results/neutralization')
    if (comp / 'superseded.json').exists():
        raise ValueError('Do not cite superseded model comparisons')
    assert load(robust / 'summary.json')['passed']
    assert load(neutral / 'audit.json')['passed']
    comparison = load(comp / 'common_date_comparison.csv')
    windows = load(robust / 'model_summary.csv')
    intervals = load(robust / 'paired_differences.csv')
    portfolios = load(back / 'comparison.csv')
    projections = load(neutral / 'common_date_comparison.csv')
    report_state = '开发研究稿 · 最终测试尚未完成'
    final_abstract = final_conclusion = ''
    final_section = '<div class="notice">2024–2025年保留区间尚未完成统一模型评价。本页不展示或推测任何最终分数。</div>'
    if final_run is not None:
        final_run = final_run.resolve()
        if (ROOT / 'results/final_test').resolve() not in final_run.parents:
            raise ValueError('Use a completed project final-run directory')
        state = load(final_run / 'state.json')
        if state['phase'] != 'complete':
            raise ValueError('Final report requires completed forecasts, evaluation and backtests')
        frozen = load(final_run / 'freeze.json')
        assert state['freeze_sha256'] == hashlib.sha256((final_run / 'freeze.json').read_bytes()).hexdigest()
        for name in ['source_roundtrip_audit.json', 'independent_trading_audit.json',
                     'prediction_protocol_audit.json', 'independent_statistics_audit.json',
                     'prediction_reproducibility.json', 'backtest/independent_ledger_audit.json',
                     'backtest/reproducibility.json']:
            if not load(final_run / name)['passed']:
                raise ValueError(f'Final report requires a passed audit: {name}')
        final_models = load(final_run / 'evaluation/model_comparison.csv')
        final_intervals = load(final_run / 'evaluation/paired_differences.csv')
        final_backtests = load(final_run / 'backtest/comparison.csv')
        final_backtest_summary = load(final_run / 'backtest/summary.json')
        report_state = '研究报告 · 含冻结最终区间检验'
        final_section = table(['模型', 'IC', 'RankIC', '有效日'], [
            [NAMES[r['model']], number(r['ic']), number(r['rank_ic']), r['defined_days']] for r in final_models])
        main = next(r for r in final_intervals if r['contrast'] == 'rolling_minus_static' and r['metric'] == 'rank_ic' and r['block_length'] == '20')
        final_section += f'<p>上表为各自有效日均值。主要比较使用{main["days"]}个共同日：滚动减静态RankIC为{number(main["mean_difference"])}，20日块95%区间[{number(main["lower"])}, {number(main["upper"])}]。不据此改变阈值、模型或主要假设。</p>'
        final_section += table(['保守费用', '累计净收益', '最大回撤'], [
            [NAMES[r['model']], number(r['total_return'], True), number(r['max_drawdown'], True)]
            for r in final_backtests if r['scenario'] == 'conservative_fees'])
        final_costs = {r['model']: r for r in final_backtests if r['scenario'] == 'conservative_fees'}
        baseline = final_costs['rolling']['benchmark_total_return']
        conclusion = ('主要差值区间覆盖0，未确认滚动相对静态的改善'
                      if float(main['lower']) <= 0 <= float(main['upper']) else
                      '主要差值区间未覆盖0，仍须结合多重比较与经济风险解释')
        final_abstract = f'<p>最终保留检验：{conclusion}。保守费用下滚动累计净收益{number(final_costs["rolling"]["total_return"], True)}，同期价格指数{number(baseline, True)}。预测指标、相对基线改善和扣费收益不能互相替代。</p>'
        final_conclusion = f'<p>最终检验中，{conclusion}。开发回测较好的固定2轮滚动在最终区间保守费用收益为{number(final_costs["rolling_fixed_rounds"]["total_return"], True)}，说明开发期优胜者不保证泛化；没有据此改换原主要方法。</p>'
        sensitivity = {r['block_length']: r for r in final_intervals if r['contrast'] == 'rolling_minus_static' and r['metric'] == 'rank_ic'}
        final_conclusion += f'<p class="small">块长敏感性：10日区间[{number(sensitivity["10"]["lower"])}, {number(sensitivity["10"]["upper"])}]，40日区间[{number(sensitivity["40"]["lower"])}, {number(sensitivity["40"]["upper"])}]，不事后挑选显著口径。最终保守费用的最大单行业权重范围为{number(min(float(r["max_industry_weight"]) for r in final_costs.values()), True)}–{number(max(float(r["max_industry_weight"]) for r in final_costs.values()), True)}，日均买卖合计换手约{number(min(float(r["mean_buy_plus_sell_turnover"]) for r in final_costs.values()), True)}–{number(max(float(r["mean_buy_plus_sell_turnover"]) for r in final_costs.values()), True)}，不能忽略风险集中与成本。</p>'
        if final_backtest_summary['unresolved_valuation_cases'] == 0:
            final_section += '<p class="small">21组均无未解决期末持仓，零回收压力值与原生估值一致；成交持仓审计确认合并股票在最后交易日前已退出。这不验证通用换股处理。执行窗口2024-01-03至2025-12-31，未知标签不填0。</p>'
        else:
            final_section += table(['模型/费用', '未解决权重', '零回收压力收益'], [
                [r['model']+'/'+r['scenario'], number(r['terminal_unresolved_weight'], True),
                 number(r['zero_recovery_stress_total_return'], True)]
                for r in final_backtests if float(r['terminal_unresolved_weight']) > 0])
        final_section += f'<p class="small">同期沪深300价格指数累计收益{number(baseline, True)}；不是全收益或风险中性基准。风险事件证据见event_review.json，最终区间仍为回顾性检验。</p>'

    pages = []
    pages.append(('研究问题与贡献边界', f'''
        <div class="eyebrow">MACHINE LEARNING / ALPHA RESEARCH</div>
        <h1>基于机器学习的Alpha因子挖掘<br>与样本外稳健性研究</h1>
        <p class="english">Machine Learning-Based Alpha Factor Research and Out-of-Sample Robustness Analysis</p>
        <div class="notice">{report_state}。所有开发数字来自本地真实实验；本报告不构成投资建议或盈利承诺。</div>
        <h3>研究问题</h3>
        <p>历史量价信号是否具有稳定的未来收益排序能力？LightGBM是否比线性组合提供样本外增量？市场波动状态变化时，滚动训练能否改善模型退化？特征选择的改善能否与样本更新和早停机制区分？</p>
        <h3>开发阶段的观察</h3>
        <p>2022–2023年固定历史60股群体中，静态模型未发现正向预测能力。滚动与扩展窗口相对静态存在改善，但改善、绝对预测能力和交易收益需要分别检验。21组成本回测的绝对累计收益均为负，不能宣称稳定盈利Alpha。最终检验的状态和结果见第7页。</p>
        {final_abstract}
        <h3>可归属本项目的研究工作</h3>
        <p>数据口径适配与来源审计、统一模型比较、标签边界清理、市场状态及窗口消融、配对分块区间、交易约束与风险诊断、失败分析和复现记录。研究结论以冻结协议、实际运行结果和可核查的证据为依据。</p>
        <h3>复用的开源能力</h3>
        <p>Qlib提供Alpha158、DatasetH、LGBModel、TopkDropoutStrategy及回测账户。LightGBM和Scikit-learn提供学习器与预处理。官方0.9.7转换脚本原样复用，无完整Qlib源码克隆或包内修改。</p>
    '''))
    pages.append(('数据、标签与时间协议', '''
        <h2>01 / 数据与可观测时间</h2>
        <p>从BaoStock返回的2018-01-02历史沪深300成分中，用种子42抽取60股。固定历史群体保留后来停止报价的股票，不按今日存续状态筛选。它不是动态沪深300成分，也不代表全市场结论。</p>
        <table><tr><th>区间</th><th>信号日期</th><th>最晚标签用价日</th></tr>
        <tr><td>训练</td><td>2018-01-02至2020-12-29</td><td>2020-12-31</td></tr>
        <tr><td>验证</td><td>2021-01-04至2021-12-29</td><td>2021-12-31</td></tr>
        <tr><td>开发测试</td><td>2022-01-04至2023-12-27</td><td>2023-12-29</td></tr>
        <tr><td>最终保留</td><td>2024年初至2025-12-29</td><td>2025-12-31</td></tr></table>
        <p>2017年第四季度用于滚动特征预热。开发源数据共90,464条日线。原始响应、配置、股票起止日期和SHA256分别保存；原始行情与模型缓存不进入Git。</p>
        <div class="formula">y(i,t) = P_adj(i,t+2) / P_adj(i,t+1) - 1</div>
        <p>标签是一日收益：t收盘形成信号，t+1收盘作为标签起价，t+2收盘作为终价。不是t起算两日累计收益。训练和验证的最后标签价格必须严格早于下一分段起点，按交易日历清理边界。</p>
        <h3>数据适配</h3>
        <p>原始价与后复权收盘价确定归一化系数：价格乘系数，成交量除系数，保留原始成交股数用于执行还原。停牌或零量日的模型量价字段为缺失，不前向填充。成交额除以原始股数得到的日均价不是盘中执行模型。</p>
        <h3>预处理与局限</h3>
        <p>中位数填补、均值及尺度只从当前训练样本拟合。未知未来标签不参与学习，也不用于筛掉推断样本。供应商数据未经历史数据库版本认证；历史成分和停牌检查减少偏差，但不证明消除了全部幸存者及可得性偏差。SDK开源许可不等于行情再分发许可。</p>
    '''))
    base_rows = []
    for model in ['equal_weight', 'ridge', 'lightgbm']:
        metrics = {r['metric']: r for r in comparison if r['feature_set'] == 'alpha158' and r['model'] == model}
        base_rows.append([NAMES[model], number(metrics['ic']['mean']), number(metrics['rank_ic']['mean']), metrics['rank_ic']['common_days']])
    pages.append(('模型比较与因子增量', f'''
        <h2>02 / 同样本模型比较</h2>
        <p>基线包括训练期定方向的等权因子组合、Ridge与LightGBM。所有模型使用相同股票/日期、有限训练标签及评价配对。Ridge用验证期选择正则强度；树模型用验证期早停。保持种子42和CPU计算。</p>
        <div class="formula">Ridge: min ||y-Xβ||² + α||β||²</div>
        <p>下表在三个模型共同有效的开发日期计算，避免常数预测造成不同评价覆盖。IC为每日股票截面Pearson相关，RankIC为截面Spearman相关，再对日期取均值。</p>
        {table(['Alpha158模型', '日均IC', '日均RankIC', '共同日期数'], base_rows)}
        <p>复杂模型未提供可确认的正向增量。Ridge选择原网格最大正则100000，不能因结果较弱而继续扩大测试驱动的搜索。树模型仅训练2轮即达到原验证选择结果，说明复杂度和验证信号需要谨慎解释。</p>
        <h3>少量新因子与消融</h3>
        <p>ILLIQ20描述单位成交额对应的绝对收益冲击；GAP5描述近期隔夜跳空。使用原158特征、分别加入以及同时加入四组特征，在相同协议下比较。开发研究未发现稳定增量，树模型各变体预测相同；不能把单因子相关或新增公式数量当成贡献。</p>
        <h3>评价中遇到的错误与修正</h3>
        <p>初版静态数据接口使树模型可能接收缺失训练标签，而线性模型已过滤。修复为公开学习处理器DropnaLabel并断言学习索引一致，撤销旧结果后重跑下游开发实验。本报告只读取更正后的实验目录。</p>
        <p>常数信号日相关系数无定义，不能填0或把浮点噪声当排序；同时报告有效日与成对覆盖。ICIR是日IC均值/样本标准差，未年化，不是策略Sharpe。</p>
    '''))
    window_table = table(['训练方法', 'IC', 'RankIC', '有效日', '常数日'], [
        [NAMES[r['model']], number(r['ic']), number(r['rank_ic']), r['days'], r['constant_dates']] for r in windows])
    main = next(r for r in intervals if r['contrast'] == 'rolling_minus_static' and r['metric'] == 'rank_ic' and r['block_length'] == '20')
    pages.append(('独立研究：时间稳健性', f'''
        <h2>03 / 预设假设与窗口消融</h2>
        <p>H1：静态模型在高波动状态更弱；H2：季度三年滚动优于冻结静态；H3：训练期增益选40特征改善稳定性。增加扩展窗口及固定2轮滚动，控制样本更新、历史长度和早停的作用，共26次拟合。</p>
        {window_table}
        <p>上表是各自有效日期均值，不能直接当作共同日期排名。主要成对比较使用481日：滚动减静态RankIC差为{number(main['mean_difference'])}，20日循环块探索性95%区间[{number(main['lower'])}, {number(main['upper'])}]。同时报告10/40日敏感性及多重比较局限。改善不等于滚动自身具有正预测能力。</p>
        <p>市场状态使用沪深300过去20日收益波动率，滞后一天，阈值仅取原训练期中位数。开发H1没有获得支持。40特征与静态预测完全相同，其中17个零增益并列特征，H3没有改善证据。</p>
        {image(robust / 'robustness.png', '开发期稳健性诊断。详细分组、区间及覆盖见源CSV；非最终保留检验。')}
    '''))
    cost_rows = []
    for model in ['equal_weight', 'ridge', 'static', 'top40', 'rolling', 'expanding', 'rolling_fixed_rounds']:
        costs = {r['scenario']: r for r in portfolios if r['model'] == model}
        cost_rows.append([NAMES[model], number(costs['zero']['total_return'], True),
                          number(costs['conservative_fees']['total_return'], True),
                          number(costs['plus_five_bps_each_side']['total_return'], True),
                          number(costs['conservative_fees']['max_drawdown'], True)])
    pages.append(('回测、成本与执行风险', f'''
        <h2>04 / Qlib回测与真实可交易性边界</h2>
        <p>复用TopkDropoutStrategy，目标10股、n_drop=2、初始100万元；参数不保证实际每日替换2股。前日信号、次日收盘成交；买入100原始股整手，累计日成交量上限1%。停牌及方向性涨跌停阻断交易；同分确定性排序，常数信号日持仓计价但不启用新排名。</p>
        {table(['模型', '零费用', '保守费用', '每侧再加5bp', '保守最大回撤'], cost_rows)}
        <p>累计净收益区间为2022-01-05至2023-12-29，共483个交易日。保守买费率0.03%、卖0.13%，单笔最低5元；固定卖费率高估2023-08-28后部分税费，是保守代理而非精确账单。三个成本情景分别回测，费用会改变后续持仓，不能直接当作同持仓手续费差。</p>
        <p>同区间沪深300价格指数收益约-30.23%。所有策略绝对收益为负；相对价格指数的差不等于风险调整Alpha，也没有控制股息口径。保守费用下平均每日买卖合计换手约25.65%–38.57%，最大单行业权重约41%–52%，存在明显成本与集中风险。</p>
        <h3>审计与局限</h3>
        <p>逐笔检查信号时间、涨跌停、T+1、整手、量上限与费用；从成交及收盘价独立重建21组账本，最大差异约9.31e-10元，验证计算一致性。实际持仓8–11股，目标10股不是严格约束。日线无法确认收盘竞价容量、排队成交、真实冲击及完整企业行为结算，不能称为可实盘执行收益。</p>
    '''))
    projection_rows = []
    for name in ['equal_weight', 'ridge', 'static', 'top40', 'rolling', 'expanding', 'rolling_fixed_rounds']:
        rows = {r['variant']: r for r in projections if r['entity'] == 'model_' + name and r['metric'] == 'rank_ic'}
        projection_rows.append([NAMES[name], rows['raw']['days'], *[number(rows[v]['mean']) for v in ['raw', 'size', 'industry', 'industry_size']]])
    pages.append(('风险暴露与中性化诊断', f'''
        <h2>05 / 行业与市值代理的截面投影</h2>
        <div class="formula">β̂ = argmin ||s-Xβ||² ; s_perp = s-Xβ̂ ; Xᵀs_perp ≈ 0</div>
        <p>X为固定历史行业哑变量和当日对数流通市值代理。市值代理用原始收盘价×成交股数/(换手率/100)估算，不是权威总市值。投影只使用当日信号和风险字段，不根据未来标签是否已知筛选回归样本。</p>
        {table(['模型', '共同日', '原始', '仅市值', '仅行业', '行业+市值'], projection_rows)}
        <p>每行内部使用四变体共同有效日期；行间日期不同，不可重新排列模型优劣。静态模型行业加市值后的RankIC仅约0.000329，即使相对负向原始信号改善，也不能认定有效Alpha。扩展窗口的正点估计同样不是已确认预测能力。</p>
        <h3>统计与经济含义</h3>
        <p>每日参与股票约58–59只，其中13–15个单股行业。设计矩阵秩约26–27，残差自由度最少31。单股行业会机械吸收信号，高样本内R²不能证明真实风险机制。数值零残差归零，防止舍入噪声制造伪排序。</p>
        <p>独立NumPy最小二乘复核20,244次投影，与保存结果最大差异为0，归一化正交误差约1e-14。14条未知未来标签仍参与投影，随后仅在评价时排除。该核查证明线性代数与时间口径，不证明风险代理完美。</p>
        <div class="notice">信号正交不等于组合中性：选取最高分、截断权重和成交限制会重新引入行业或规模暴露。这里只做诊断，没有把事后选择的残差策略替换为主要交易策略。</div>
    '''))
    final_protocol = ('''
        <h3>冻结、风险与修订</h3>
        <p>先验证开发预测，再冻结协议及代码哈希；全部固定预测齐备后统一评价。季度训练只用当时已实现的标签。数值校验、独立账本及预测文本重放均通过，没有根据最终结果调整方法。</p>
        <p>来源审计期间观察过原始行情；本地表解析与连接超时两次修订均在最终预测及汇总指标之前留档失效并重新冻结。股票池及统计规则不变。公司换股经济结算未通用建模，期末风险情景不等于经确认的现实所得。</p>
        ''' if final_run else '''
        <h3>冻结与顺序更新</h3>
        <p>先验证开发预测，再冻结代码、配置、环境、来源与父模型哈希。静态方向、Ridge参数与系数、静态树和40特征选择不变。季度训练只使用届时已实现的标签；不能依据最终结果挑窗口、翻因子方向或扩展参数搜索。</p>
        <p>报价终止、长期停牌和异常交易条先审阅发行人或交易所证据，不因后来结果剔除股票。全部预定模型预测齐备后统一打开指标。企业行为不完整时须披露原生冻结估值和零回收压力情景，不能虚构换股或现金结算。</p>
        <h3>暴露与修订记录</h3>
        <p>此前单股2024年连接与复权检查、开发回测用2024-01-02日历端点已披露，均不是最终模型评价。首次最终冻结在下载阶段发现本地DataFrame被误传给API解析器；未生成预测或打开指标即停止，原冻结留档失效，补回归测试后重新冻结。已有缓存通过哈希核对接续，不静默覆盖。</p>
        ''')
    pages.append(('冻结最终区间检验', f'''
        <h2>06 / 2024–2025年保留区间</h2>
        {final_section}
        {final_protocol}
    '''))
    paths = [comp, robust, back, neutral]
    if final_run:
        paths.append(final_run)
    pages.append(('结论边界与复现索引', '''
        <h2>07 / 研究结论应如何使用</h2>
        <p>开发研究揭示：静态量价模型较弱；窗口更新可能改善相对表现，但特征筛选没有显示增量，市场高波动退化假设未被支持，且成本与风险集中足以改变经济解释。结论只适用于所述群体、时间、协议与数据来源；不能推广为A股普遍规律。</p>
        <h3>尚不能由本实验证明</h3>
        <p>全市场或动态指数稳健性、认证历史时点的数据质量、风险调整后的独立Alpha、真实交易容量和经企业行为完整结算的收益。标签缺失带来的可得性偏差、固定行业与市值代理、多个探索性比较均限制推断。更大样本与新时期验证应作为新研究，不能反复使用已打开的最终区间调参。</p>
        <h3>复现入口</h3>
        <pre>python -m pip install -r requirements-lock.txt
python -m src.prepare_data --config configs/research.yaml
python -m src.check_features --config configs/research.yaml
python -m src.compare_models --config configs/research.yaml --research-protocol configs/robustness.yaml
python -m src.robustness
python -m src.audit_trading --config configs/research.yaml
python -m src.backtest
python -m src.neutralize</pre>
        <p class="small">上述命令须在独立虚拟环境中执行，下载需要网络。完整快照拒绝覆盖；网络中断按README续传。最终执行另按冻结流程进行，已打开的结果不得作为未观察保留集。归档源码、协议及报告输入哈希共同支持核查。</p>
        <h3>官方来源与实验索引</h3>
        <p class="small">Qlib v0.9.7：github.com/microsoft/qlib/tree/v0.9.7<br>
        Alpha158与公开接口：qlib/contrib/data/handler.py，qlib/contrib/model/gbdt.py<br>
        官方转换脚本：scripts/dump_bin.py，MIT许可证与SHA保存在third_party/qlib/<br>
        BaoStock：pypi.org/project/baostock/0.9.4/；只作个人研究，行情不再分发。</p>
        <p class="small">本报告数表与图直接来自所列实验目录，详细文件SHA256保存在相邻的报告inputs.json文件。原始行情、虚拟环境与大型模型不包含在报告交付中。</p>
        ''' + final_conclusion + '<p class="sources">' + '<br>'.join(html.escape(p.relative_to(ROOT).as_posix()) for p in paths) + '</p>'))
    css = '''
        @page { size: A4; margin: 14mm 16mm; }
        * { box-sizing: border-box; }
        body { margin:0; color:#182c3e; font:10.5pt/1.6 "Microsoft YaHei", "Noto Sans CJK SC", sans-serif; }
        .page { height:268mm; position:relative; padding-bottom:12mm; break-after:page; }
        .page:last-child { break-after:auto; }
        h1 { font-size:25pt; line-height:1.5; margin:9mm 0 4mm; }
        h2 { font-size:20pt; border-bottom:2px solid #1f756f; padding-bottom:4mm; margin:0 0 5mm; }
        h3 { font-size:12pt; color:#1f756f; margin:5mm 0 1.5mm; }
        p { margin:2.8mm 0; text-align:justify; }
        .eyebrow { letter-spacing:2px; color:#1f756f; font-size:9pt; padding-top:6mm; }
        .english { font-size:11pt; color:#607282; }
        .notice { border-left:3px solid #ca8e2c; padding:3mm 4mm; background:#f6f3eb; margin:5mm 0; }
        table { border-collapse:collapse; width:100%; font-size:9pt; margin:4mm 0; }
        th { background:#e9f0f2; color:#23455a; text-align:left; }
        td, th { border-bottom:1px solid #dce4e8; padding:2mm 1.6mm; }
        td:not(:first-child) { font-variant-numeric:tabular-nums; }
        .formula { background:#eef3f6; padding:3mm; text-align:center; font-family:"Cambria Math",serif; font-size:12pt; margin:4mm 0; }
        figure { margin:3mm 0; } img { display:block; width:100%; max-height:82mm; object-fit:contain; }
        figcaption, .small, .sources { font-size:8.5pt; color:#506573; line-height:1.55; }
        .sources { word-break:break-all; }
        pre { font:8.5pt/1.6 Consolas,monospace; background:#eef3f6; padding:3mm; white-space:pre-wrap; }
        footer { position:absolute; bottom:0; left:0; right:0; border-top:1px solid #cbd7df; padding-top:2mm; font-size:8pt; color:#607282; display:flex; justify-content:space-between; }
    '''
    content = '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Alpha Research Report</title><style>' + css + '</style><body>'
    for i, (title, body) in enumerate(pages, 1):
        content += f'<section class="page" aria-label="{html.escape(title)}">{body}<footer><span>{report_state}</span><span>{i:02d} / 08</span></footer></section>'
    content += '</body></html>'
    # Legacy 60-stock reports must not overwrite the current public report.
    destination = ROOT / 'local/legacy-reports'
    destination.mkdir(parents=True, exist_ok=True)
    name = 'research-report' if final_run else 'research-report-development'
    target = destination / f'{name}.html'
    content = '\n'.join(line.rstrip() for line in content.splitlines()) + '\n'
    target.write_bytes(content.encode('utf-8'))
    USED.add(Path(__file__).resolve())
    provenance = {'created_at_utc': datetime.now(timezone.utc).isoformat(), 'status': report_state,
                  'final_run': final_run.relative_to(ROOT).as_posix() if final_run else None, 'html_sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
                  'inputs': {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(USED)},
                  'page_count_expected': 8, 'pdf_visual_review': 'pending'}
    (destination / f'{name}-inputs.json').write_bytes((json.dumps(provenance, ensure_ascii=False, indent=2)+'\n').encode('utf-8'))
    return target


def render_pdf(path: Path, tools_directory: Path) -> Path:
    """Render every PDF page for human QA; never infer visual approval from text."""
    sys.path.insert(0, str(tools_directory.resolve()))
    import pymupdf
    document = pymupdf.open(path)
    if len(document) != 8:
        raise ValueError(f'Expected eight pages, found {len(document)}')
    destination = ROOT / 'results/report_review' / path.stem
    destination.mkdir(parents=True, exist_ok=True)
    checks = []
    for index, page in enumerate(document):
        text = page.get_text()
        if f'{index+1:02d} / 08' not in text or '\ufffd' in text:
            raise ValueError(f'Page number or text extraction failed on page {index+1}')
        for block in page.get_text('blocks'):
            if block[0] < 0 or block[1] < 0 or block[2] > page.rect.width+1 or block[3] > page.rect.height+1:
                raise ValueError(f'Text extends beyond page {index+1}')
        page.get_pixmap(matrix=pymupdf.Matrix(1.2, 1.2)).save(destination / f'page-{index+1}.png')
        checks.append({'page': index+1, 'characters': len(text), 'text_within_page': True})
    review = {'pdf_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'pages': len(document),
              'checks': checks, 'visual_review': 'pending: inspect every rendered PNG before delivery'}
    (destination / 'render-checks.json').write_bytes((json.dumps(review, indent=2)+'\n').encode('utf-8'))
    return destination


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--final-run', type=Path)
    parser.add_argument('--render-pdf', type=Path, help='Render an existing report for visual QA instead of building HTML')
    parser.add_argument('--tools-dir', type=Path, default=ROOT / 'results/report_tools')
    args = parser.parse_args()
    print(render_pdf(args.render_pdf, args.tools_dir) if args.render_pdf else build(args.final_run))
