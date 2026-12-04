"""Build current research figures, tables, self-contained HTML and report.

python docs/build_presentation.py --publish --pdf
Build in a new temporary directory; verify first, then archive all old output
and publish the complete new bundle. No downloads, fitting or trading replay.
"""

import argparse
import base64
import hashlib
import html
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from matplotlib import font_manager
import numpy as np
import pandas as pd
import yaml
from presentation_i18n import localize_tables

ROOT = Path(__file__).resolve().parents[1]
WINDOWS = ['three_years', 'five_years', 'six_years']
WINDOW_LABELS = dict(zip(WINDOWS, ['3年', '5年', '6年']))
METHODS = ['full158', 'gain', 'rankic', 'redundancy', 'ridge', 'signed_equal']
LABELS = dict(zip(METHODS, ['全部158因子', '增益筛选', 'RankIC筛选', '去冗余筛选', '岭回归', '因子方向等权']))
COLORS = dict(zip(METHODS, ['#758398', '#d9982e', '#5a72b8', '#16877f', '#9363a3', '#c27a82']))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def label(identifier):
    window, method = identifier.split('/', 1) if '/' in identifier else identifier.rsplit('_', 1)
    if method.startswith('ridge'):
        method = 'ridge'
    if method == 'equal':  # signed_equal needs its compound method name.
        window, method = identifier[:-len('_signed_equal')], 'signed_equal'
    return f'{WINDOW_LABELS[window]} {LABELS[method]}'


def inputs(config_path):
    config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    study, review = [ROOT / config[k] for k in ['selection_study', 'review_run']]
    protocol = json.loads((review / 'protocol.json').read_text(encoding='utf-8'))
    if (ROOT / protocol['settings']['study']).resolve() != study.resolve():
        raise ValueError('Review and tree study do not match')
    # Preserve original research code and validate its hashes before publishing.
    for rel, expected in protocol['code_sha256'].items():
        if digest(ROOT / rel) != expected:
            raise ValueError(f'Audited study code changed: {rel}')
    for rel, expected in json.loads((review / 'artifacts.json').read_text()).items():
        if digest(review / rel) != expected:
            raise ValueError(f'Audited review artifact changed: {rel}')
    for folder, filename in [(review, 'summary.json'), (review, 'independent_audit.json'),
                             (study, 'independent_selection_audit.json')]:
        if not json.loads((folder / filename).read_text())['passed']:
            raise ValueError(f'Unverified input: {filename}')
    run = Path(json.loads((study / 'completed_backtests.json').read_text())['run'])
    for filename in ['summary.json', 'ledger_validation.json', 'strict_capacity_validation.json']:
        if not json.loads((run / filename).read_text())['passed']:
            raise ValueError(f'Unverified trading input: {filename}')
    return config, study, review, run


def export(destination, config_path):
    config, study, review, run = inputs(config_path)
    sources = {str(config_path.relative_to(ROOT)): digest(config_path)}
    tables, evidence = destination / 'evidence/data', destination / 'evidence'
    tables.mkdir(parents=True)

    def copy(source, target):
        target.write_bytes(source.read_bytes())
        sources[str(source.relative_to(ROOT))] = digest(source)

    for name in ['model_comparison.csv', 'quarterly_ic.csv', 'quarterly_returns.csv',
                 'paired_controls.csv', 'market_exposure.csv']:
        copy(review / name, tables / name)
    copy(study / 'validation_grid.csv', tables / 'selector_validation_grid.csv')
    copy(study / 'backtest_comparison.csv', tables / 'backtest_comparison.csv')
    pd.concat([pd.read_csv(review / w / 'validation_grid.csv') for w in WINDOWS]).to_csv(
        tables / 'linear_validation_grid.csv', index=False)
    for w in WINDOWS:
        path = review / w / 'validation_grid.csv'
        sources[str(path.relative_to(ROOT))] = digest(path)
    for folder, old, new in [
        (review, 'summary.json', 'summary.json'),
        (review, 'protocol.json', 'linear_protocol.json'),
        (review, 'inputs.json', 'research_inputs.json'),
        (review, 'artifacts.json', 'research_artifacts.json'),
        (review, 'validation_policy.json', 'validation_policy.json'),
        (review, 'simultaneous_intervals.json', 'simultaneous_intervals.json'),
        (review, 'independent_audit.json', 'linear_audit.json'),
        (study, 'protocol.json', 'selector_protocol.json'),
        (study, 'independent_selection_audit.json', 'model_audit.json'),
        (study, 'paired_backtest_intervals.json', 'paired_backtest_intervals.json'),
        (run, 'ledger_validation.json', 'ledger_audit.json'),
        (run, 'strict_capacity_validation.json', 'capacity_audit.json'),
        (run, 'summary.json', 'backtest_audit.json')]:
        copy(folder / old, evidence / new)
    rows = pd.read_csv(tables / 'backtest_comparison.csv')
    portfolios = []
    for case in rows.case_id.unique():
        source = run / case / 'official_fee_proxy/portfolio.csv'
        frame = pd.read_csv(source)
        frame['cash_weight'] = frame.cash / frame.account
        frame['case_id'] = case
        portfolios.append(frame[['case_id', 'datetime', 'net_return', 'net_nav', 'cash_weight', 'bench']])
        sources[str(source.relative_to(ROOT))] = digest(source)
    pd.concat(portfolios).to_csv(tables / 'daily_portfolio.csv', index=False)
    # Publish daily aggregate evidence for every fee scenario so risk metrics
    # remain independently checkable without the private trading ledgers.
    fee_portfolios, risk_rows = [], []
    for row in rows.itertuples(index=False):
        source = run / row.case_id / row.scenario / 'portfolio.csv'
        frame = pd.read_csv(source)
        net = frame.net_return
        if len(net) != int(row.days) or not np.isfinite(net).all():
            raise ValueError(f'Invalid daily returns: {row.case_id}/{row.scenario}')
        wealth = (1 + net).cumprod()
        if not np.allclose(wealth, frame.net_nav, rtol=1e-10, atol=1e-12):
            raise ValueError(f'Daily NAV mismatch: {source}')
        close_return = float(wealth.iloc[-1] - 1)
        if not np.isclose(close_return, row.total_return, rtol=1e-10, atol=1e-12):
            raise ValueError(f'Total return mismatch: {source}')
        sharpe = float(np.sqrt(252) * net.mean() / net.std(ddof=1))
        if not np.isfinite(sharpe):
            raise ValueError(f'Undefined Sharpe: {source}')
        daily = frame[['datetime', 'net_return', 'net_nav']].copy()
        daily.insert(0, 'scenario', row.scenario)
        daily.insert(0, 'case_id', row.case_id)
        fee_portfolios.append(daily)
        risk_rows.append({'case_id': row.case_id, 'scenario': row.scenario,
                          'days': len(net), 'total_return': close_return,
                          'max_drawdown': row.max_drawdown, 'annualized_sharpe': sharpe})
        sources[str(source.relative_to(ROOT))] = digest(source)
    pd.concat(fee_portfolios).to_csv(tables / 'daily_portfolio_by_fee.csv', index=False)
    pd.DataFrame(risk_rows).to_csv(tables / 'risk_adjusted_returns.csv', index=False)
    save(evidence / 'return_metrics_policy.json', {
        'annualization_days': 252, 'risk_free_daily_return': 0,
        'sample_standard_deviation_ddof': 1,
        'sharpe_formula': 'sqrt(252) * mean(net_return) / sample_std(net_return)',
        'return_definition': 'Daily portfolio return after scenario costs; cash earns zero.',
        'start': '2025-01-03', 'end': '2025-12-31', 'days': 242,
        'scope': 'Derived from saved simulations; no new fitting or trading replay.'})
    save(evidence / 'presentation_sources.json', {
        'scope': config['scope'], 'selection_study': config['selection_study'],
        'review_run': config['review_run'], 'backtest_run': str(run.relative_to(ROOT)),
        'source_sha256': sources,
        'description': 'Re-export and visualization of verified saved results; no new experiments.'})


def style():
    windows_font = Path('C:/Windows/Fonts/msyh.ttc')
    if windows_font.exists():
        font_manager.fontManager.addfont(str(windows_font))
    font = None
    for candidate in ['Microsoft YaHei', 'Noto Sans CJK SC', 'Source Han Sans SC', 'SimHei']:
        try:
            font_manager.findfont(candidate, fallback_to_default=False)
            font = candidate
            break
        except ValueError:
            pass
    if font is None:
        raise RuntimeError('需要可用中文字体以生成中文图表')
    plt.rcParams.update({'font.family': font, 'font.size': 10, 'axes.unicode_minus': False,
        'axes.titlesize': 13, 'axes.titleweight': 'bold', 'axes.labelcolor': '#445368',
        'text.color': '#26344b', 'axes.edgecolor': '#dce3eb', 'axes.spines.top': False,
        'axes.spines.right': False, 'grid.color': '#e6ebf0', 'figure.facecolor': 'white',
        'savefig.facecolor': 'white', 'svg.fonttype': 'none'})


def plots(destination):
    style()
    folder = destination / 'figures'
    folder.mkdir()
    models = pd.read_csv(destination / 'evidence/data/model_comparison.csv')
    tree = pd.read_csv(destination / 'evidence/data/backtest_comparison.csv')
    primary = tree.loc[tree.scenario.eq('official_fee_proxy')].copy()
    daily = pd.read_csv(destination / 'evidence/data/daily_portfolio.csv', parse_dates=['datetime'])
    daily = {case: frame.set_index('datetime') for case, frame in daily.groupby('case_id', sort=False)}
    reference = next(iter(daily.values()))
    benchmark = (1 + reference.bench).cumprod()
    initial_day = reference.index[0] - pd.Timedelta(days=1)
    figures = []

    def initial(series):
        return pd.concat([pd.Series([1.], index=[initial_day]), series])

    def finish(fig, name):
        fig.savefig(folder / f'{name}.png', dpi=180, bbox_inches='tight')
        fig.savefig(folder / f'{name}.svg', bbox_inches='tight')
        plt.close(fig)
        figures.append(name)

    # Main policy is chosen by validation; subgroup is explicitly labeled.
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 7.1), sharex=True, layout='constrained',
                             gridspec_kw={'height_ratios': [2.4, 1]})
    shown = [('three_years_redundancy', '验证选中：3年去冗余筛选40因子', '#16877f'),
             ('three_years_full158', '同窗口基线：3年全部158因子', '#758398'),
             ('six_years_gain', '窗口子组：6年增益筛选40因子', '#d9982e')]
    for case, name, color in shown + [(None, '沪深300价格指数', '#c36a78')]:
        nav = initial(benchmark if case is None else daily[case].net_nav)
        axes[0].plot(nav, color=color, label=name, linewidth=1.8)
        axes[1].plot(nav / nav.cummax() - 1, color=color, linewidth=1.3)
    axes[0].set_title('验证选中方案与窗口子组的净值比较', loc='left')
    axes[0].set_ylabel('净值（初始为1）')
    axes[0].legend(loc='upper left', fontsize=9)
    axes[1].set_ylabel('回撤')
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    for ax in axes:
        ax.grid(alpha=.7)
    finish(fig, 'nav_drawdown')

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout='constrained')
    for ax, metric, name in zip(axes, ['test_ic', 'test_rank_ic'], ['IC（皮尔逊相关）', 'RankIC（斯皮尔曼相关）']):
        for j, method in enumerate(METHODS):
            subset = models.loc[models.method.eq(method)].set_index('window').reindex(WINDOWS)
            ax.bar(np.arange(3) + (j - 2.5) * .125, subset[metric], width=.12,
                   color=COLORS[method], label=LABELS[method])
        ax.axhline(0, color='#9da9b8', linewidth=.8)
        ax.set_xticks(range(3), ['3年训练窗口', '5年训练窗口', '6年训练窗口'])
        ax.set_title(f'2025年日均{name}', loc='left')
        ax.grid(axis='y', alpha=.6)
        ax.set_axisbelow(True)
    axes[1].legend(ncol=2, fontsize=8)
    finish(fig, 'model_comparison')

    fig, ax = plt.subplots(figsize=(10.5, 5.1), layout='constrained')
    for method in METHODS:
        subset = models.loc[models.method.eq(method)]
        ax.scatter(subset.validation_ic, subset.test_ic, color=COLORS[method],
                   s=65, label=LABELS[method], zorder=3)
        for row in subset.itertuples():
            ax.annotate(WINDOW_LABELS[row.window], (row.validation_ic, row.test_ic),
                        xytext=(5, 4), textcoords='offset points', fontsize=8)
    ax.plot([-.01, .045], [-.01, .045], '--', color='#c5ced9', label='验证IC与评价IC相等')
    ax.set(xlabel='2024年验证期日均IC', ylabel='2025年评价期日均IC')
    ax.set_title('验证期排序不能决定评价期排序', loc='left')
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=.6)
    finish(fig, 'validation_generalization')

    quarterly = pd.read_csv(destination / 'evidence/data/quarterly_ic.csv')
    order = [r.id for w in WINDOWS for m in METHODS for r in models.loc[models.window.eq(w) & models.method.eq(m)].itertuples()]
    heat = quarterly.pivot(index='id', columns='quarter', values='ic').reindex(order)
    fig, ax = plt.subplots(figsize=(10.8, 8.2), layout='constrained')
    limit = float(np.max(np.abs(heat.to_numpy())))
    im = ax.imshow(heat, cmap='RdBu', vmin=-limit, vmax=limit, aspect='auto')
    ax.set_yticks(range(len(heat)), [label(i) for i in heat.index])
    ax.set_xticks(range(4), ['2025年第一季度', '2025年第二季度', '2025年第三季度', '2025年第四季度'])
    for y in range(len(heat)):
        for x in range(4):
            v = heat.iloc[y, x]
            ax.text(x, y, f'{v:.3f}', ha='center', va='center', fontsize=9,
                    color='white' if abs(v) > limit * .6 else '#243449')
    for boundary in [5.5, 11.5]:
        ax.axhline(boundary, color='white', linewidth=3)
    ax.set_title('季度IC：全年均值掩盖阶段失效', loc='left', pad=14)
    fig.colorbar(im, ax=ax, label='日均IC（皮尔逊相关）', shrink=.65)
    finish(fig, 'quarterly_ic')

    family = json.loads((destination / 'evidence/simultaneous_intervals.json').read_text())
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), layout='constrained', sharey=True)
    for ax, metric in zip(axes, ['ic', 'rank_ic']):
        info = family[metric]
        interval = next(r for r in info['intervals'] if r['block_length'] == 20)
        mean, lo, hi = [np.asarray(interval[k]) for k in ['mean', 'lower', 'upper']]
        ax.errorbar(mean, np.arange(9), xerr=[mean - lo, hi - mean], fmt='o', capsize=3, color='#16877f')
        ax.axvline(0, color='#b55a6c', linewidth=1)
        ax.set_yticks(range(9), [label(s.split('-')[0]) + ' − 全因子' for s in info['names']])
        ax.set_title('IC差值' if metric == 'ic' else 'RankIC差值', loc='left')
        ax.set_xlabel('各指标比较族内的同时95%区间')
        ax.grid(axis='x', alpha=.6)
    axes[0].invert_yaxis()
    fig.suptitle('筛选方案减同窗口全因子基线：20个交易日分块', fontsize=13)
    finish(fig, 'simultaneous_intervals')

    order_cases = [f'{w}_{m}' for w in WINDOWS for m in METHODS[:4]]
    primary = primary.set_index('case_id').reindex(order_cases)
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.6), layout='constrained', sharey=True)
    for j, scenario in enumerate(['zero', 'official_fee_proxy', 'plus_five_bps_each_side']):
        values = tree.loc[tree.scenario.eq(scenario)].set_index('case_id').reindex(order_cases).total_return
        axes[0].barh(np.arange(12)+(j-1)*.23, values, height=.22,
                     label=['零费用', '主费用代理', '每边额外5基点'][j],
                     color=['#bdc8d4', '#16877f', '#d9982e'][j])
    axes[0].set_yticks(range(12), [label(s) for s in order_cases])
    axes[0].invert_yaxis()
    axes[0].xaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_title('不同费用情景下的模拟净累计收益', loc='left')
    axes[0].legend(fontsize=8, loc='upper left', bbox_to_anchor=(0, -.06), ncol=3)
    axes[1].barh(range(12), primary.mean_cash_weight, color='#758398', height=.58)
    axes[1].xaxis.set_major_formatter(PercentFormatter(1))
    axes[1].set_title('平均现金权重（主费用代理）', loc='left')
    for ax in axes:
        ax.grid(axis='x', alpha=.6)
        ax.set_axisbelow(True)
    finish(fig, 'cost_and_cash')

    exposure = pd.read_csv(destination / 'evidence/data/market_exposure.csv')
    exposure = exposure.loc[exposure.hac_lag.eq(20)].set_index('id').reindex(order_cases)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), layout='constrained', sharey=True)
    y = np.arange(12)
    axes[0].errorbar(exposure.market_beta, y,
        xerr=[exposure.market_beta-exposure.beta_lower, exposure.beta_upper-exposure.market_beta],
        fmt='o', color='#16877f', capsize=3)
    axes[0].set_yticks(y, [label(s) for s in order_cases])
    axes[0].invert_yaxis()
    axes[0].set_title('市场贝塔系数及95%稳健区间', loc='left')
    axes[0].set_xlabel('沪深300价格指数单因子回归；无风险利率设为0')
    axes[1].barh(y, exposure.r_squared, color='#758398', height=.55)
    axes[1].set_title('日收益波动解释比例（决定系数）', loc='left')
    axes[1].set_xlim(0, 1)
    for ax in axes:
        ax.grid(axis='x', alpha=.6)
    finish(fig, 'market_exposure')

    fig, axes = plt.subplots(3, 1, figsize=(11.5, 9.3), layout='constrained', sharex=True)
    for ax, window in zip(axes, WINDOWS):
        for method in METHODS[:4]:
            ax.plot(initial(daily[f'{window}_{method}'].net_nav), label=LABELS[method], color=COLORS[method], linewidth=1.5)
        ax.plot(initial(benchmark), label='沪深300价格指数', color='#c27a82', linestyle='--', linewidth=1.3)
        ax.set_title(f'{WINDOW_LABELS[window]}训练历史', loc='left')
        ax.grid(alpha=.6)
        ax.set_ylabel('净值')
    axes[0].legend(fontsize=8, ncol=5)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    fig.suptitle('全部验证选中的树模型方案：交易设置一致', fontsize=13)
    finish(fig, 'window_nav')
    return figures


def dashboard(destination, figures):
    models = pd.read_csv(destination / 'evidence/data/model_comparison.csv').astype(object)
    models = models.where(pd.notna(models), None).to_dict('records')
    backtests = pd.read_csv(destination / 'evidence/data/backtest_comparison.csv').merge(
        pd.read_csv(destination / 'evidence/data/risk_adjusted_returns.csv')[['case_id', 'scenario', 'annualized_sharpe']],
        on=['case_id', 'scenario'], validate='one_to_one').to_dict('records')
    captions = {
        'nav_drawdown': ('净值与回撤', '统一验证选择为3年去冗余筛选-40；6年增益筛选-40仅为窗口子组。242个交易日，全部为模拟净收益。'),
        'model_comparison': ('预测能力：完整模型与简单对照', '18个参考／选中模型共用241个有效信号日。线性模型仅作预测对照，不包含交易收益。'),
        'validation_generalization': ('验证期优势能否延续', '每点为一个参考／选中模型；横轴2024年验证IC，纵轴2025年评价IC，虚线为相等水平。'),
        'quarterly_ic': ('季度表现与阶段失效', '完整展示18个模型的四季IC；季度为事后描述，不用于重新调参。'),
        'simultaneous_intervals': ('筛选增量的不确定性', '两个指标各有九组同时区间，分别组成比较族；主块长20日，3000次循环块自助法，均跨0。'),
        'cost_and_cash': ('成本敏感性与实际仓位', '三档费用下的模拟累计收益；每日均值现金仓位差异意味着各方案承担的风险不同。'),
        'market_exposure': ('市场暴露诊断', '单市场普通最小二乘回归，20阶异方差与自相关稳健区间，无风险利率设为0。未控制其他风格，不能据此确认可交易超额收益。'),
        'window_nav': ('全部窗口与筛选方法', '3／5／6年窗口、四种树模型方案全量对照；相同费用代理、执行规则和评价日期。')}
    sections = []
    for i, name in enumerate(figures, 1):
        title, caption = captions[name]
        encoded = base64.b64encode((destination / 'figures' / f'{name}.png').read_bytes()).decode('ascii')
        sections.append(f'<section class="panel" id="figure-{name}"><div class="section-head"><span class="section-no">{i:02d}</span><div><h2>{title}</h2><p>{caption}</p></div><a class="download" href="figures/{name}.svg" download>SVG ↗</a></div><img loading="lazy" src="data:image/png;base64,{encoded}" alt="{html.escape(title)}"></section>')
    payload = json.dumps({'models': models, 'backtests': backtests}, ensure_ascii=False, allow_nan=False).replace('</', '<\\/')
    template = (ROOT / 'docs/presentation.html').read_text(encoding='utf-8')
    built = datetime.now(timezone.utc).astimezone(__import__('zoneinfo').ZoneInfo('Asia/Shanghai')).strftime('%Y-%m-%d %H:%M')
    (destination / 'index.html').write_text(template.replace('@@FIGURES@@', '\n'.join(sections)).replace('@@DATA@@', payload).replace('@@BUILT@@', built), encoding='utf-8')
    (destination / 'README.md').write_text('''# 当前研究成果展示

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

从仓库根目录重建：`.\\.venv\\Scripts\\python.exe docs/build_presentation.py --publish --pdf`。
发布前先生成并校验新成果，再将整个旧`output/`移至`local/output-archive/`，核对归档哈希后发布。
原始行情、逐股预测与模型不在本目录；这里只导出组合级日度汇总。详见[复现说明](../docs/REPRODUCIBILITY.md)。
''', encoding='utf-8')


def manifest(destination):
    files = {str(p.relative_to(destination)).replace('\\', '/'): digest(p)
             for p in sorted(destination.rglob('*')) if p.is_file() and p.name != 'presentation_manifest.json'}
    save(destination / 'evidence/presentation_manifest.json', {
        'version': '2025-retrospective-current-presentation',
        'builder_sha256': digest(Path(__file__)), 'template_sha256': digest(ROOT / 'docs/presentation.html'),
        'translation_sha256': digest(ROOT / 'docs/presentation_i18n.py'),
        'display_language': '简体中文',
        'published_sha256': files})


def validate_pdf(destination):
    """Render the final PDF for QA with the already installed local tools."""
    sys.path.insert(0, str(ROOT / 'results/report_tools'))
    import fitz
    from PIL import Image
    path = destination / 'pdf/research-report.pdf'
    document = fitz.open(path)
    if len(document) != 6:
        raise ValueError('Current report must contain six pages')
    review = ROOT / 'tmp/presentation-qa' / destination.name
    review.mkdir(parents=True, exist_ok=True)
    contact = Image.new('RGB', (1320, 1250), '#e1e7ee')
    for i, page in enumerate(document):
        text = page.get_text()
        if f'{i+1} / 6' not in text or '\ufffd' in text or len(text) < 500:
            raise ValueError(f'PDF page text check failed: {i+1}')
        image_path = review / f'page-{i+1}.png'
        page.get_pixmap(matrix=fitz.Matrix(1.3, 1.3)).save(str(image_path))
        thumb = Image.open(image_path).convert('RGB')
        thumb.thumbnail((420, 594))
        contact.paste(thumb, ((i % 3) * 440 + 10, (i // 3) * 625 + 10))
    contact.save(review / 'contact-sheet.png')
    document.close()
    save(destination / 'pdf/research-report-validation.json', {
        'passed': True, 'pages': 6, 'pdf_sha256': digest(path),
        'checks': ['six A4 pages', 'page footers', 'valid extracted text', 'all pages rendered'],
        'visual_review': 'pending inspection of generated page images'})
    print(f'PDF REVIEW: {review}', flush=True)


def publish(stage):
    workspace = ROOT.resolve()
    current = (workspace / 'output').resolve()
    if stage.resolve().parent != (workspace / 'tmp').resolve() or current.parent != workspace:
        raise ValueError('Publication paths must stay within the intended workspace')
    archive = workspace / 'local/output-archive' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    if not archive.resolve().is_relative_to(workspace / 'local'):
        raise ValueError('Archive must stay inside local/')
    if current.exists():
        hashes = {str(p.relative_to(current)): digest(p) for p in current.rglob('*') if p.is_file()}
        archive.parent.mkdir(parents=True, exist_ok=True)
        # Same-volume rename keeps the complete old snapshot; never delete it.
        current.rename(archive)
        for rel, expected in hashes.items():
            if digest(archive / rel) != expected:
                raise ValueError(f'Archive hash mismatch: {rel}')
        save(archive / 'archive-manifest.json', {'files_sha256': hashes, 'purpose': 'Previous complete output snapshot'})
    stage.rename(current)
    print(f'PUBLISHED: {current}\nARCHIVE: {archive}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/presentation.yaml')
    parser.add_argument('--pdf', action='store_true')
    parser.add_argument('--publish', action='store_true')
    args = parser.parse_args()
    stage = ROOT / 'tmp' / datetime.now(timezone.utc).strftime('presentation-%Y%m%dT%H%M%S%fZ')
    stage.mkdir(parents=True, exist_ok=False)
    print(f'BUILDING: {stage}', flush=True)
    export(stage, ROOT / args.config)
    localize_tables(stage)
    figures = plots(stage)
    dashboard(stage, figures)
    command = [sys.executable, str(ROOT / 'docs/build_current_report.py'), '--output-root', str(stage)]
    if args.pdf:
        command.append('--pdf')
    subprocess.run(command, cwd=ROOT, check=True)
    if args.pdf:
        validate_pdf(stage)
    subprocess.run([sys.executable, str(ROOT / 'docs/verify_published_results.py'), '--output-root', str(stage)], cwd=ROOT, check=True)
    manifest(stage)
    if args.publish:
        publish(stage)
    else:
        print(f'PREVIEW: {stage / "index.html"}', flush=True)


if __name__ == '__main__':
    main()
