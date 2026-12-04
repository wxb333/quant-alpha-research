"""Render actual validation grid, selected-test metrics and paired IC intervals."""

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
    grid = pd.read_csv(directory / 'validation_grid.csv')
    table = pd.read_csv(directory / 'model_comparison.csv')
    intervals = json.loads((directory / 'paired_intervals.json').read_text())['comparisons']
    fig, axes = plt.subplots(3, 1, figsize=(11, 10), constrained_layout=True)
    for method, penalty, label in [('gain', 0, 'Gain'), ('rankic', 0, 'RankIC / redundancy lambda=0'),
                                    ('redundancy', .5, 'Redundancy lambda=0.5'), ('redundancy', 1, 'Redundancy lambda=1')]:
        rows = grid.loc[grid.method.eq(method) & grid.penalty.eq(penalty)].sort_values('k')
        axes[0].plot(rows.k, rows.validation_ic, marker='o', label=label)
    axes[0].axhline(table.loc[table.method.eq('full158'), 'validation_ic'].iloc[0],
                    color='black', linestyle='--', label='Full-158')
    axes[0].set(xlabel='Number of selected features', ylabel='Validation mean IC', xticks=[20, 40, 60, 80])
    axes[0].legend(fontsize=9, ncol=2)
    x = np.arange(len(table))
    axes[1].bar(x - .18, table.test_ic, width=.36, label='IC', color='#167d9a')
    axes[1].bar(x + .18, table.test_rank_ic, width=.36, label='RankIC', color='#b66a35')
    labels = []
    display = {'full158': 'Full', 'gain': 'Gain', 'rankic': 'RankIC', 'redundancy': 'Redundancy'}
    for row in table.itertuples():
        label = f'{display[row.method]}-{row.k}'
        if row.method == 'redundancy':
            label += f'\nlambda={row.penalty:g}'
            if row.penalty == 0:
                label += ' (same subset)'
        labels.append(label)
    axes[1].set(xticks=x, xticklabels=labels, ylabel='Test mean correlation')
    axes[1].legend(fontsize=9)
    for i, method in enumerate(['gain', 'rankic', 'redundancy']):
        row = next(r for r in intervals if r['method'] == method and r['metric'] == 'ic' and r['block_length'] == 20)
        axes[2].errorbar(row['mean_difference'], i, xerr=[[row['mean_difference'] - row['lower']],
                                                        [row['upper'] - row['mean_difference']]],
                         fmt='o', capsize=5, color='#167d9a')
    axes[2].axvline(0, color='black', linestyle='--')
    axes[2].set(yticks=range(3), yticklabels=labels[1:],
                xlabel='Test IC difference vs Full-158 | Exploratory 95% interval, 20-day blocks')
    for ax in axes[:2]:
        ax.axhline(0, color='grey', linewidth=.8)
    for ax in axes:
        ax.grid(alpha=.15)
    fig.suptitle('Historical HS300 | Train-only feature selection; validation-selected K and penalty\n'
                 'Test: 2022-2023 | Retrospective comparison | Correlations, not net returns', fontsize=12)
    fig.savefig(directory / 'selection_diagnostics.png', dpi=170)
    fig.savefig(directory / 'selection_diagnostics.svg')
    plt.close(fig)
    print(directory / 'selection_diagnostics.png')


if __name__ == '__main__':
    main()
