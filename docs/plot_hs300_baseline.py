"""Plot actual Full-158 monthly correlations and validation loss, never NAV."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('run_directory', type=Path)
    args = parser.parse_args()
    directory = args.run_directory
    metadata = json.loads((directory / 'run.json').read_text())
    daily = pd.read_csv(directory / 'test/daily_ic.csv', index_col=0, parse_dates=True)
    monthly = daily[['ic', 'rank_ic']].resample('MS').mean()
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), constrained_layout=True)
    colors = ['#167d9a', '#b66a35']
    for ax, metric, label, color in zip(axes[:2], ['ic', 'rank_ic'], ['IC', 'RankIC'], colors):
        ax.bar(monthly.index, monthly[metric], width=22, color=color, alpha=0.85)
        ax.axhline(0, color='black', linewidth=0.8)
        ax.axhline(daily[metric].mean(), color=color, linestyle='--', linewidth=1,
                   label=f"All test days: {daily[metric].mean():.5f}")
        ax.set_ylabel(f'Monthly mean {label}')
        ax.legend(loc='lower right', fontsize=9)
        ax.grid(axis='y', alpha=0.2)
    history = metadata['history']
    for name, color in [('train', '#167d9a'), ('valid', '#b66a35')]:
        values = history[name]['l2']
        axes[2].plot(range(1, len(values) + 1), values, label=name, color=color)
    axes[2].axvline(metadata['best_iteration'], color='black', linestyle='--', label='Best validation round')
    axes[2].set(xlabel='Boosting round', ylabel='MSE (z-scored labels)')
    axes[2].legend(fontsize=9)
    axes[2].grid(alpha=0.2)
    fig.suptitle('Historical HS300 | Full-158 LightGBM | Local-data workflow reproduction\n'
                 'Train: 2018-2020 | Validation: 2021 | Test: 2022-2023 | Correlations, not portfolio returns', fontsize=12)
    fig.savefig(directory / 'baseline_diagnostics.png', dpi=170)
    fig.savefig(directory / 'baseline_diagnostics.svg')
    plt.close(fig)
    print(directory / 'baseline_diagnostics.png')


if __name__ == '__main__':
    main()
