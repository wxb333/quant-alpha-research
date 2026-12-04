"""Visualize saved final backtests without fitting or changing research artifacts."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = {'static': '静态训练', 'rolling': '三年滚动', 'expanding': '扩展窗口'}
COLORS = ['#2874a6', '#d97706', '#168575']
SCENARIOS = {'zero': '不计费用', 'conservative_fees': '手续费',
             'plus_five_bps_each_side': '手续费＋单边5bp额外成本'}


def build(run: Path, output: Path) -> None:
    """Read daily portfolios, reconcile returns, and save PNG/SVG figures."""
    summary = pd.read_csv(run / 'backtest/comparison.csv')
    plt.rcParams.update({'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
                         'axes.unicode_minus': False, 'font.size': 10,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.subplots_adjust(left=.07, right=.98, top=.87, bottom=.18, hspace=.45, wspace=.23)
    fig.suptitle('Alpha158＋LightGBM：交易成本如何影响回测结果', fontsize=21, fontweight='bold', y=.975)
    fig.text(.5, .925, '2024-01-03 至 2025-12-31｜484个交易日｜固定历史60股，目标持仓10股｜累计收益，非年化',
             ha='center', color='#475569', fontsize=11)
    x = np.arange(len(MODELS))
    for j, (scenario, label) in enumerate(SCENARIOS.items()):
        values = [summary.loc[(summary.model == model) & (summary.scenario == scenario),
                              'total_return'].item() for model in MODELS]
        bars = axes[0, 0].bar(x + (j-1)*.25, values, width=.23,
                              label=label, color=['#cbd5e1', '#4285af', '#e59b50'][j])
        for bar, value in zip(bars, values):
            axes[0, 0].annotate(f'{value:+.2%}', (bar.get_x()+bar.get_width()/2, value),
                                xytext=(0, 4 if value >= 0 else -4), textcoords='offset points',
                                ha='center', va='bottom' if value >= 0 else 'top', fontsize=9)
    axes[0, 0].set_xticks(x, list(MODELS.values()))
    axes[0, 0].set_ylim(-.22, .36)
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0, 0].axhline(0, color='#64748b', lw=.8)
    axes[0, 0].set_title('① 累计收益：毛收益与成本后的差距', loc='left', pad=12)
    axes[0, 0].legend(fontsize=8, frameon=False, loc='upper left')
    reference = None
    for i, model in enumerate(MODELS):
        for scenario, ax in [('conservative_fees', axes[0, 1]),
                             ('plus_five_bps_each_side', axes[1, 0])]:
            frame = pd.read_csv(run / 'backtest' / model / scenario / 'portfolio.csv',
                                index_col=0, parse_dates=True)
            if reference is None:
                reference = frame
            if not frame.index.equals(reference.index) or len(frame) != 484:
                raise ValueError('Unexpected or mismatched evaluation dates')
            nav = (1 + frame['net_return']).cumprod()
            expected = summary.loc[(summary.model == model) & (summary.scenario == scenario),
                                   'total_return'].item()
            if not np.isclose(nav.iloc[-1]-1, expected, atol=1e-10, rtol=0):
                raise ValueError('Daily NAV does not reconcile with summary')
            if not np.allclose(nav, frame['net_nav'], atol=1e-10, rtol=0):
                raise ValueError('Saved NAV differs from daily net returns')
            initial_date = nav.index[0] - pd.offsets.BDay(1)
            nav = pd.concat([pd.Series([1.], index=[initial_date]), nav])
            ax.plot(nav.index, nav, color=COLORS[i], lw=1.7, label=MODELS[model])
            if scenario == 'conservative_fees':
                drawdown = nav / nav.cummax() - 1
                saved = summary.loc[(summary.model == model) & (summary.scenario == scenario),
                                    'max_drawdown'].item()
                if not np.isclose(drawdown.min(), saved, atol=1e-10, rtol=0):
                    raise ValueError('Drawdown does not reconcile with summary')
                axes[1, 1].plot(drawdown.index, drawdown, color=COLORS[i], lw=1.4,
                                label=f'{MODELS[model]}：最大回撤 {saved:.2%}')
    benchmark = (1 + reference['bench']).cumprod()
    expected_benchmark = summary.benchmark_total_return.iloc[0]
    if not np.isclose(benchmark.iloc[-1]-1, expected_benchmark, atol=1e-10, rtol=0):
        raise ValueError('Benchmark does not reconcile with summary')
    benchmark = pd.concat([pd.Series([1.], index=[initial_date]), benchmark])
    for ax in [axes[0, 1], axes[1, 0]]:
        ax.plot(benchmark.index, benchmark, color='#475569', ls='--', lw=1.3,
                label=f'沪深300价格指数（参考）：{expected_benchmark:+.2%}')
        ax.axhline(1, color='#94a3b8', lw=.7)
        ax.set_ylabel('净值（初始＝1）')
        ax.legend(fontsize=8, frameon=False, loc='upper left')
    axes[0, 1].set_title('② 扣手续费后的净值', loc='left', pad=12)
    axes[1, 0].set_title('③ 手续费＋单边5bp额外成本后的净值', loc='left', pad=12)
    axes[1, 1].set_title('④ 扣手续费后的回撤', loc='left', pad=12)
    axes[1, 1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1, 1].legend(fontsize=8, frameon=False, loc='lower left')
    for ax in axes.flat:
        ax.grid(axis='y', alpha=.18)
        ax.set_axisbelow(True)
    fig.text(.07, .10, '手续费：买入0.03%、卖出0.13%，最低5元；卖出费率为固定保守代理，未逐日还原税率。', fontsize=10)
    fig.text(.07, .075, '单边5bp＝买卖各增加0.05%成本，属于假设压力测试；未测量真实滑点，动态市场冲击参数为0。', fontsize=10)
    fig.text(.07, .05, '沪深300为价格指数参考，并非同股票池或风险中性基准；日频成交假设不能保证真实成交。', fontsize=10, color='#475569')
    output.mkdir(parents=True, exist_ok=True)
    for extension in ['png', 'svg']:
        fig.savefig(output / f'alpha158_backtest.{extension}', dpi=180, facecolor='white')
    plt.close(fig)
    print(f'Validated 6 daily NAV paths, 3 drawdowns and benchmark; saved charts to {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, default=ROOT / 'results/final_test/20261130T081130209718Z')
    parser.add_argument('--output', type=Path, default=ROOT / 'output/figures')
    args = parser.parse_args()
    build(args.run, args.output)
