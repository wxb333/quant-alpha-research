"""Backtest all validation-selected window/selector combinations with shared fees."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.dataset import ROOT
from src.hs300_baseline import sha256
from src.hs300_execution import prepare, save_json
from src.hs300_backtest import main as backtest
from src.compare_models import paired_block_interval


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--study', type=Path)
    args = parser.parse_args()
    study = args.study or Path(json.loads((ROOT / 'results/hs300_window_selection/latest.json').read_text())['directory'])
    research = json.loads((study / 'protocol.json').read_text())
    settings = yaml.safe_load((ROOT / research['settings']['backtest_config']).read_text(encoding='utf-8'))
    freeze = json.loads((study / 'selection_freeze.json').read_text())
    choices = freeze['selection']
    validation = json.loads((study / 'validation.json').read_text())
    if not validation['passed'] or len(choices) != 12:
        raise ValueError('Require all 12 verified window/method predictions')
    subprocess.run([sys.executable, 'docs/verify_hs300_window_selection.py', str(study)], cwd=ROOT, check=True)
    for name, digest in validation['predictions_sha256'].items():
        if sha256(study / choices[name]['artifact'] / 'test/predictions.parquet') != digest:
            raise ValueError('Selected predictions changed')
    # Independently recompute every validation-only choice before accepting it.
    for window in ['three_years', 'five_years', 'six_years']:
        rows = json.loads((study / window / 'candidates.json').read_text())['candidates']
        for method in ['full158', 'gain', 'rankic', 'redundancy']:
            expected = sorted([r for r in rows if r['method'] == method],
                              key=lambda r: (-r['validation_ic'], r['k'], r['penalty']))[0]
            if choices[f'{window}_{method}'] != expected:
                raise ValueError('Choice is not the frozen validation-IC winner')
    scope = {'selection_directory': str(study),
             'predictions': str(study / choices['three_years_full158']['artifact'] / 'test/predictions.parquet'),
             'output_root': 'data/hs300_execution_window_selection',
             'future_calendar': 'data/trading_audit_final/20261130T081130209718Z/raw/future_calendar.csv'}
    pointer = study / 'execution_pointer.json'
    parent = ROOT / research['settings']['reuse_study'] if research['settings'].get('reuse_study') else None
    if not pointer.exists() and parent:
        shutil.copyfile(parent / 'execution_pointer.json', pointer)
    if pointer.exists():
        audit = Path(json.loads(pointer.read_text())['directory'])
    else:
        audit = prepare(context=scope)
        save_json(pointer, {'directory': str(audit)})
    execution = json.loads((audit / 'summary.json').read_text())
    paths = {name: str(study / row['artifact'] / 'test/predictions.parquet') for name, row in choices.items()}
    context = {'audit': str(audit), 'choices': choices, 'paths': paths,
               'start': execution['execution_start'], 'end': execution['execution_end'],
               'scenarios': list(settings['cost_scenarios']), 'output_root': str(study / 'backtests'),
               'selection_metric': '2024 mean daily IC; no test return selection'}
    if parent:
        context['reuse_parent_run'] = json.loads((parent / 'completed_backtests.json').read_text())['run']
    save_json(study / 'backtest_freeze.json', {'context': context,
              'selection_freeze_sha256': sha256(study / 'selection_freeze.json'),
              'independent_selection_audit_sha256': sha256(study / 'independent_selection_audit.json'),
              'source_sha256': {p: sha256(ROOT / p) for p in ['src/hs300_window_backtest.py',
                  'src/hs300_execution.py', 'src/hs300_backtest.py', 'src/backtest.py']}})
    run = backtest(context)
    subprocess.run([sys.executable, 'docs/verify_hs300_backtest.py', str(run)], cwd=ROOT, check=True)
    capacity = verify_capacity(run, audit)
    table = pd.read_csv(run / 'comparison.csv').rename(columns={'method': 'case_id'})
    models = pd.read_csv(study / 'model_comparison.csv')
    models['case_id'] = models.window + '_' + models.method
    table = table.merge(models, on='case_id', validate='many_to_one')
    table.to_csv(study / 'backtest_comparison.csv', index=False)
    intervals = contrasts(study, run, choices, settings)
    save_json(study / 'paired_backtest_intervals.json', {'comparisons': intervals,
              'scope': 'Exploratory paired circular block bootstrap, no multiplicity correction'})
    plot(study, run, choices, table, settings)
    save_json(study / 'completed_backtests.json', {'passed': True, 'run': str(run),
              'execution_audit': str(audit), 'reported_cases': len(table),
              'ledger_passed': True, 'strict_capacity_cases': capacity['checked_cases'],
              'selection_metric': '2024 IC', 'test_used_for_selection': False,
              'scope': research['settings']['scope']})
    export(study, table, run)
    print(table[['window', 'method', 'k', 'penalty', 'scenario', 'total_return', 'cagr', 'max_drawdown']].to_string(index=False))
    print(f'ALL BACKTESTS PASSED: {study}', flush=True)


def verify_capacity(run: Path, audit: Path) -> dict:
    """Check unrounded raw-share totals against source volume and absolute cap."""
    quotes = pd.concat([pd.read_csv(p, usecols=['date', 'symbol', 'raw_volume'], parse_dates=['date'])
                        for p in sorted((audit / 'csv').glob('*.csv'))]).set_index(['date', 'symbol'])
    checked, headroom = 0, float('inf')
    for path in sorted(run.glob('*/*/executions.csv')):
        orders = pd.read_csv(path, parse_dates=['datetime'])
        fills = orders.loc[orders.filled_adjusted_shares.gt(0)].copy()
        fills['raw_shares'] = fills.filled_adjusted_shares * fills.factor
        raw = fills.groupby(['datetime', 'instrument']).raw_shares.sum()
        source = quotes.raw_volume.reindex(raw.index)
        if source.isna().any():
            raise ValueError('Missing raw volume reference')
        space = np.minimum(.01 * source, 50000.) - raw
        if (space < -1e-6).any():
            raise ValueError('Raw share capacity exceeded')
        headroom = min(headroom, float(space.min()))
        checked += 1
    report = {'passed': True, 'checked_cases': checked, 'minimum_headroom_raw_shares': headroom}
    save_json(run / 'strict_capacity_validation.json', report)
    return report


def contrasts(study: Path, run: Path, choices: dict, settings: dict) -> list:
    comparisons = []
    for window in ['three_years', 'five_years', 'six_years']:
        for method in ['gain', 'rankic', 'redundancy']:
            name, reference = f'{window}_{method}', f'{window}_full158'
            for metric in ['ic', 'rank_ic']:
                frames = [pd.read_csv(study / choices[key]['artifact'] / 'test/daily_ic.csv',
                                     index_col=0, parse_dates=True)[metric] for key in [name, reference]]
                paired = pd.concat(frames, axis=1).dropna()
                for block in [10, 20, 40]:
                    comparisons.append({'window': window, 'method': method, 'metric': metric,
                        **paired_block_interval((paired.iloc[:, 0] - paired.iloc[:, 1]).to_numpy(),
                                               block, 3000, .95, 42)})
            for scenario in settings['cost_scenarios']:
                frames = [pd.read_csv(run / key / scenario / 'portfolio.csv', index_col=0,
                                     parse_dates=True).net_return for key in [name, reference]]
                paired = pd.concat(frames, axis=1).dropna()
                delta = np.log1p(paired.iloc[:, 0]) - np.log1p(paired.iloc[:, 1])
                for block in [10, 20, 40]:
                    interval = paired_block_interval(delta.to_numpy(), block, 3000, .95, 42)
                    interval.update({f'relative_wealth_cagr_{key}': float(np.expm1(252 * interval[key]))
                                     for key in ['mean_difference', 'lower', 'upper']})
                    comparisons.append({'window': window, 'method': method, 'metric': 'daily_log_return',
                                        'scenario': scenario, **interval})
    return comparisons


def plot(study: Path, run: Path, choices: dict, table: pd.DataFrame, settings: dict) -> None:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors = ['#167d9a', '#b66a35', '#35915f', '#8e63a6']
    methods = ['full158', 'gain', 'rankic', 'redundancy']
    primary = settings['primary_cost_scenario']
    fig, axes = plt.subplots(3, 3, figsize=(16, 12), constrained_layout=True)
    for row, window in enumerate(['three_years', 'five_years', 'six_years']):
        for method, color in zip(methods, colors):
            name = f'{window}_{method}'
            choice = choices[name]
            report = pd.read_csv(run / name / primary / 'portfolio.csv', index_col=0, parse_dates=True)
            first = pd.Timestamp('2025-01-02')
            nav = pd.concat([pd.Series([1.], index=[first]), report.net_nav])
            label = f'{method} K={choice["k"]}'
            if method == 'redundancy':
                label += f' lambda={choice["penalty"]:g}'
            style = ':' if method == 'redundancy' else '-'
            axes[row, 0].plot(nav.index, nav, color=color, linestyle=style, label=label)
            axes[row, 1].plot(nav.index, nav / nav.cummax() - 1, color=color, linestyle=style)
        benchmark = pd.concat([pd.Series([1.], index=[first]), (1 + report.bench).cumprod()])
        axes[row, 0].plot(benchmark.index, benchmark, color='black', linestyle='--', label='CSI300 price index')
        axes[row, 0].legend(fontsize=7)
        axes[row, 0].set(title=f'{window}: fee-proxy net NAV', ylabel='Initial capital = 1')
        axes[row, 1].set(title='Fee-proxy net drawdown', ylabel='Drawdown')
        pivot = table.loc[table.window.eq(window)].pivot(index='method', columns='scenario', values='cagr').reindex(methods)
        pivot = pivot[list(settings['cost_scenarios'])]
        pivot.columns = ['Zero', 'Fee proxy', '+5bps/side']
        pivot.plot.bar(ax=axes[row, 2], color=['#91c8d2', '#167d9a', '#b66a35'], rot=0)
        axes[row, 2].axhline(table.benchmark_cagr.iloc[0], color='black', linestyle='--', label='Benchmark')
        axes[row, 2].set(title='Cost sensitivity: net CAGR', xlabel='')
        axes[row, 2].legend(fontsize=7)
        for ax in axes[row]:
            ax.grid(alpha=.2)
    fig.suptitle('Historical HS300 | Train-only feature selection | Validation 2024 / Test 2025\n'
                 'Top-50 / Drop-5; +5bps is hypothetical cost friction, not measured slippage', fontsize=13)
    fig.savefig(study / 'window_backtests.png', dpi=160)
    plt.close(fig)


def export(study: Path, table: pd.DataFrame, run: Path) -> None:
    research = json.loads((study / 'protocol.json').read_text())
    followup = bool(research['settings'].get('reuse_study'))
    output = ROOT / ('output/window_selection_2025_lambda01' if followup else 'output/window_selection_2025')
    output.mkdir(exist_ok=True)
    for name in ['backtest_comparison.csv', 'model_comparison.csv', 'validation_grid.csv',
                 'paired_backtest_intervals.json', 'window_backtests.png', 'completed_backtests.json',
                 'independent_selection_audit.json']:
        shutil.copyfile(study / name, output / name)
    primary = table.loc[table.scenario.eq('official_fee_proxy')]
    lines = ['# 训练窗口 × 因子筛选：2025年回测', '',
             '训练截止2023年底，2024年平均IC选K及冗余惩罚，2025年统一评价；不按测试收益选参。', '',
             '| 窗口 | 方法 | K | 惩罚 | 测试IC | 净累计收益 | 净年化 | 最大回撤 |',
             '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in primary.itertuples():
        lines.append(f'| {row.window} | {row.method} | {row.k} | {row.penalty:g} | {row.test_ic:.5f} | '
                     f'{row.total_return:.2%} | {row.cagr:.2%} | {row.max_drawdown:.2%} |')
    lines += ['', f'同期沪深300价格指数累计收益：{primary.benchmark_total_return.iloc[0]:.2%}。', '',
              f'每个窗口K候选为20、40、60、80；冗余惩罚为{research["settings"]["penalties"]}，共21组配置，三个窗口共63组。',
              'Gain由仅训练期固定100轮LightGBM导出；RankIC依据训练期逐日截面相关的时间均值绝对值。',
              '冗余感知得分为相关性质量乘以(1−惩罚×与已选因子的平均冗余)，惩罚0即RankIC消融。',
              '冗余为训练期逐日因子间Spearman绝对值的均值；该相关性去冗余方法不主张算法原创。',
              '三种筛选方法搜索预算不同；不能把最高验证分数视为未经选择偏差的能力估计。',
              '所有最终模型使用相同LightGBM参数及种子42，并按2024年验证MSE早停。', '',
              '主费用：买入5bps、卖出15bps、每笔最低5元；另报零费用及每边额外5bps。',
              '额外5bps通过费用加入，是假设摩擦，不是实测滑点或市场冲击。',
              '日频收盘成交、次日执行，目标50只、换出参数5；初始1亿元。',
              '每日成交不超过原始成交量1%和5万股，预留1股缓冲；统一200股买入单位。',
              '按板块/ST处理常规涨跌停，停牌及无法确认常规限制的参考价格日双向禁买卖。',
              '行业为固定2021年底分类代理，不能作为2025年动态风险模型。',
              '持仓期末按账面估值，不强制清仓；未解决终止报价风险另报零回收压力结果。',
              '样本来自每周历史指数成分快照，并非认证逐日成分；供应商复权历史不保证严格PIT。',
              '2025年已被前期实验查看，本实验是事后探索；多重选择和区间均未作多重比较校正。',
              '收益均为绝对收益；相对财富年化区间不是年化收益率百分点差。', '',
              '![净值、回撤与成本敏感性](window_backtests.png)', '',
              f'本地完整实验：`{study.relative_to(ROOT)}`。',
              f'回测成交、持仓和独立账本审计：`{run.relative_to(ROOT)}`。',
              '只导出小型汇总，不上传原始行情、模型或逐股预测。']
    (output / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
