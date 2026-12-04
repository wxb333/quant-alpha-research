"""Visualize actual net NAV, drawdown, cost sensitivity and signal metrics."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('run_directory', type=Path)
    directory = parser.parse_args().run_directory
    protocol = json.loads((directory / 'protocol.json').read_text())
    primary = protocol['settings']['primary_cost_scenario']
    table = pd.read_csv(directory / 'comparison.csv')
    selected = table[table.scenario.eq(primary)].set_index('method')
    predictions = pd.read_csv(Path(protocol['selection_directory']) / 'model_comparison.csv').set_index('method')
    names = ['full158', 'gain', 'rankic', 'redundancy']
    display = ['Full-158', 'Gain-20', 'RankIC-80', 'Redundancy-80 (lambda=0)']
    colors = ['#167d9a', '#b66a35', '#35915f', '#8e63a6']
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), constrained_layout=True)
    calendar = pd.DatetimeIndex(pd.read_csv(Path(protocol['execution_audit']) / 'qlib/calendars/day.txt', header=None)[0])
    first = calendar[calendar.get_loc(pd.Timestamp(protocol['execution_start'])) - 1]
    for name, label, color in zip(names, display, colors):
        report = pd.read_csv(directory / name / primary / 'portfolio.csv', index_col=0, parse_dates=True)
        nav = pd.concat([pd.Series([1.], index=[first]), report.net_nav])
        style = ':' if name == 'redundancy' else '-'
        axes[0, 0].plot(nav.index, nav, label=label, color=color, linestyle=style)
        axes[0, 1].plot(nav.index, nav / nav.cummax() - 1, color=color, linestyle=style)
    benchmark = pd.concat([pd.Series([1.], index=[first]), (1 + report.bench).cumprod()])
    axes[0, 0].plot(benchmark.index, benchmark, label='CSI300 price index', color='black', linestyle='--')
    axes[0, 0].set(title='Net NAV | official fee proxy', ylabel='Initial capital = 1')
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].set(title='Net drawdown | official fee proxy', ylabel='Drawdown')
    pivot = table.pivot(index='method', columns='scenario', values='cagr').reindex(names)
    pivot = pivot[['zero', 'official_fee_proxy', 'plus_five_bps_each_side']]
    pivot.plot.bar(ax=axes[1, 0], color=['#91c8d2', '#167d9a', '#b66a35'])
    axes[1, 0].axhline(selected.benchmark_cagr.iloc[0], color='black', linestyle='--', label='Benchmark CAGR')
    axes[1, 0].set(title='Cost sensitivity | net CAGR', xlabel='', xticklabels=['Full', 'Gain', 'RankIC', 'Redundancy'])
    axes[1, 0].tick_params(axis='x', rotation=0)
    axes[1, 0].legend(['Benchmark', 'Zero', 'Fee proxy', '+5 bps/side'], fontsize=8)
    cells = [[label.replace(' (lambda=0)', '*'), f'{predictions.loc[name, "test_ic"]:.4f}',
              f'{selected.loc[name, "cagr"]:.1%}', f'{selected.loc[name, "max_drawdown"]:.1%}',
              f'{selected.loc[name, "mean_cash_weight"]:.1%}'] for name, label in zip(names, display)]
    axes[1, 1].axis('off')
    tab = axes[1, 1].table(cellText=cells, colLabels=['Method', 'IC', 'Net CAGR', 'Max DD', 'Mean cash'],
                            cellLoc='center', loc='center', colWidths=[.34, .15, .18, .16, .17])
    tab.auto_set_font_size(False)
    tab.set_fontsize(9)
    tab.scale(1, 1.7)
    axes[1, 1].set_title('Selected models | primary cost scenario')
    axes[1, 1].text(0, .12, '* Same signal and execution as RankIC; not independent evidence.\n'
                   '+5 bps/side is hypothetical cost friction, not measured slippage.\n'
                   'Daily-close fills, conservative lots/caps; no live execution claim.',
                   transform=axes[1, 1].transAxes, fontsize=9)
    for ax in [axes[0, 0], axes[0, 1], axes[1, 0]]:
        ax.grid(alpha=.2)
    fig.suptitle(f'Historical HS300 | Frozen feature subsets | {protocol["execution_start"]} to {protocol["execution_end"]}\n'
                 'Qlib Top-50 / Drop-5 | CPU | Retrospective out-of-time comparison', fontsize=13)
    fig.savefig(directory / 'backtest_diagnostics.png', dpi=170)
    fig.savefig(directory / 'backtest_diagnostics.svg')
    plt.close(fig)
    print(directory / 'backtest_diagnostics.png')


if __name__ == '__main__':
    main()
