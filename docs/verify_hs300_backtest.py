"""Independently rebuild cash, adjusted shares and marked value from saved fills."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('run_directory', type=Path)
    directory = parser.parse_args().run_directory
    protocol = json.loads((directory / 'protocol.json').read_text())
    source = Path(protocol['execution_audit']) / 'csv'
    quotes = pd.concat([pd.read_csv(p, usecols=['date', 'symbol', 'close'], parse_dates=['date'])
                        for p in sorted(source.glob('*.csv'))]).set_index(['date', 'symbol'])['close'].astype('float32')
    checks = []
    for path in sorted(directory.glob('*/*/metrics.json')):
        folder = path.parent
        report = pd.read_csv(folder / 'portfolio.csv', index_col=0, parse_dates=True)
        orders = pd.read_csv(folder / 'executions.csv', parse_dates=['datetime'])
        positions = pd.read_csv(folder / 'positions.csv', parse_dates=['datetime'])
        transactions = dict(tuple(orders.loc[orders.filled_adjusted_shares.gt(0)].groupby('datetime', sort=False)))
        snapshots = dict(tuple(positions.groupby('datetime', sort=False)))
        cash = protocol['settings']['execution']['account_cny']
        quantities, marks = {}, {}
        cash_error, value_error, shares_error = 0., 0., 0.
        liquidation_dust_cny = 0.
        for day, row in report.iterrows():
            if day in transactions:
                for fill in transactions[day].itertuples():
                    direction = 1 if fill.direction == 1 else -1
                    cash -= direction * fill.value + fill.cost
                    code = fill.instrument
                    before = quantities.get(code, 0.)
                    quantities[code] = before + direction * fill.filled_adjusted_shares
                    marks.setdefault(code, fill.price)
                    # Qlib drops nearly liquidated positions via np.isclose.
                    # Bound and report the lost fractional-share dust explicitly.
                    liquidated = direction == -1 and np.isclose(before, fill.filled_adjusted_shares)
                    if liquidated:
                        if abs(quantities[code] * fill.factor) > .1:
                            raise ValueError('Material raw shares discarded at liquidation')
                        liquidation_dust_cny += quantities[code] * fill.price
                    if liquidated or abs(quantities[code]) < 1e-7:
                        quantities.pop(code)
                        marks.pop(code, None)
            expected = {} if day not in snapshots else snapshots[day].set_index('instrument')['adjusted_shares'].to_dict()
            if set(expected) != set(quantities):
                raise ValueError(f'Holdings keys differ: {folder}, {day}')
            for code, amount in quantities.items():
                difference = abs(amount - expected[code])
                shares_error = max(shares_error, difference)
                if not np.isclose(amount, expected[code], rtol=1e-10, atol=1e-5):
                    raise ValueError(f'Holdings quantity differs: {code}, {day}')
                price = quotes.get((day, code), np.nan)
                if np.isfinite(price):
                    marks[code] = float(price)
            value = cash + sum(amount * marks[code] for code, amount in quantities.items())
            cash_error = max(cash_error, abs(cash - row['cash']))
            value_error = max(value_error, abs(value - row['account']))
        if cash_error > 1e-4 or value_error > 1e-4:
            raise ValueError(f'Ledger mismatch: {folder}, cash={cash_error}, account={value_error}')
        checks.append({'path': str(folder.relative_to(directory)), 'days': len(report),
                       'cash_max_absolute_cny_error': cash_error, 'account_max_absolute_cny_error': value_error,
                       'adjusted_shares_max_absolute_error': shares_error, 'passed': True})
        checks[-1]['liquidation_dust_cny'] = liquidation_dust_cny
    if not checks:
        raise ValueError('No completed backtests found')
    result = {'passed': True, 'checked_scenarios': len(checks), 'checks': checks,
              'scope': 'Internal adjusted-price simulation accounting; not corporate-action cash settlement certification'}
    (directory / 'ledger_validation.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
