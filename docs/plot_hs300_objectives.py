"""Plot the observed validation Pareto frontier and held-out objective tradeoffs."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('run_directory', type=Path)
    directory = parser.parse_args().run_directory
    protocol = json.loads((directory / 'protocol.json').read_text())
    scenario = protocol['settings']['primary_cost_scenario']
    grid = pd.read_csv(directory / 'validation_objective_grid.csv')
    table = pd.read_csv(directory / 'objective_comparison.csv')
    table = table.loc[table.scenario.eq(scenario)]
    names = ['full158', 'gain', 'rankic', 'redundancy']
    display = ['Full-158', 'Gain Top-K', 'RankIC Top-K', 'Redundancy-aware']
    fig, axes = plt.subplots(3, 1, figsize=(12, 11), constrained_layout=True)
    for method, label, color in zip(names, display, ['#167d9a', '#b66a35', '#35915f', '#8e63a6']):
        rows = grid.loc[grid.method.eq(method)]
        axes[0].scatter(rows.validation_ic, rows.validation_net_cagr, label=label, color=color, s=42, alpha=.75)
    front = grid.loc[grid.pareto].drop_duplicates(['validation_ic', 'validation_net_cagr']).sort_values('validation_ic')
    axes[0].plot(front.validation_ic, front.validation_net_cagr, '--', color='black', label='Observed validation Pareto frontier')
    for i, row in enumerate(front.itertuples()):
        axes[0].annotate(f'{row.method}: K={row.k}, lambda={row.penalty:g}',
                         (row.validation_ic, row.validation_net_cagr), xytext=(-8, -18),
                         textcoords='offset points', fontsize=8, ha='right')
    axes[0].margins(x=.08, y=.12)
    axes[0].set(xlabel='Validation mean daily IC', ylabel='Validation net CAGR',
                title='All fixed candidate configurations | selection scores, not independent return evidence')
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend(fontsize=8, loc='best')
    x = np.arange(len(names))
    for objective, shift, label, color in [('ic', -.18, 'IC-priority selection', '#167d9a'),
                                          ('net_return', .18, 'Net-return-priority selection', '#b66a35')]:
        rows = table.loc[table.objective.eq(objective)].set_index('method').reindex(names)
        axes[1].bar(x + shift, rows.test_ic, width=.36, label=label, color=color)
        axes[2].bar(x + shift, rows.test_net_cagr, width=.36, label=label, color=color)
    for ax in axes[1:]:
        ax.set_xticks(x, display)
        ax.axhline(0, color='black', linewidth=.7)
        ax.legend(fontsize=9)
    axes[1].set(ylabel='Test mean IC', title='Test prediction quality | 2022-2023')
    axes[2].set(ylabel='Test net CAGR', title='Test strategy returns | official fee proxy')
    axes[2].yaxis.set_major_formatter(PercentFormatter(1))
    for ax in axes:
        ax.grid(alpha=.2)
    fig.suptitle('Historical HS300 | Same candidate models and trading rules, different validation objectives\n'
                 'Retrospective exploration after initial test exposure; no global-optimum or live-profit claim', fontsize=12)
    fig.savefig(directory / 'objective_diagnostics.png', dpi=170)
    fig.savefig(directory / 'objective_diagnostics.svg')
    plt.close(fig)
    print(directory / 'objective_diagnostics.png')


if __name__ == '__main__':
    main()
