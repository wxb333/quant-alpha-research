"""Check one month of BaoStock daily bars; no model training or backtest."""

import hashlib
import importlib.metadata
import json
import socket
from datetime import datetime, timezone
from pathlib import Path

import baostock as bs
import numpy as np
import pandas as pd


CODE = "sh.600000"
START = "2024-01-01"
END = "2024-01-31"
FIELDS = (
    "date,code,open,high,low,close,preclose,volume,amount,"
    "adjustflag,tradestatus,isST"
)


def collect(result) -> pd.DataFrame:
    """Read a BaoStock result completely, raising on API or pagination errors."""
    if result.error_code != "0":
        raise RuntimeError(f"BaoStock {result.error_code}: {result.error_msg}")
    rows = []
    while result.next():
        rows.append(result.get_row_data())
    if result.error_code != "0":
        raise RuntimeError(f"BaoStock {result.error_code}: {result.error_msg}")
    return pd.DataFrame(rows, columns=result.fields)


def validate(bars: pd.DataFrame, calendar: pd.DataFrame) -> dict:
    """Check schema, trading-day coverage and numerical consistency."""
    if bars.empty or calendar.empty:
        raise ValueError("Empty bars or calendar; data source check failed.")
    if list(bars.columns) != FIELDS.split(","):
        raise ValueError(f"Unexpected fields: {list(bars.columns)}")
    dates = pd.to_datetime(bars["date"], errors="coerce")
    if list(calendar.columns) != ["calendar_date", "is_trading_day"]:
        raise ValueError(f"Unexpected calendar fields: {list(calendar.columns)}")
    expected = set(calendar.loc[calendar["is_trading_day"] == "1", "calendar_date"])
    actual = set(bars["date"])
    numbers = bars[["open", "high", "low", "close", "preclose", "volume", "amount"]].apply(
        pd.to_numeric, errors="coerce"
    )
    prices = numbers[["open", "high", "low", "close", "preclose"]]
    checks = {
        "valid_dates": bool(dates.notna().all()),
        "within_requested_range": bool(dates.between(START, END).all()),
        "ascending_dates": bool(dates.is_monotonic_increasing),
        "unique_date_code": not bool(bars.duplicated(["date", "code"]).any()),
        "correct_code": bool(bars["code"].eq(CODE).all()),
        "unadjusted": bool(bars["adjustflag"].eq("3").all()),
        "calendar_coverage": bool(expected) and actual == expected,
        "finite_numeric_values": bool(np.isfinite(numbers.to_numpy()).all()),
        "positive_prices": bool(prices.gt(0).all().all()),
        "nonnegative_volume_amount": bool(numbers[["volume", "amount"]].ge(0).all().all()),
        "consistent_ohlc": bool((
            numbers["low"].le(numbers[["open", "close"]].min(axis=1))
            & numbers["high"].ge(numbers[["open", "close"]].max(axis=1))
            & numbers["high"].ge(numbers["low"])
        ).all()),
        "valid_trade_status": bool(bars["tradestatus"].isin(["0", "1"]).all()),
        "valid_st_status": bool(bars["isST"].isin(["0", "1"]).all()),
    }
    return {
        "rows": len(bars),
        "first_date": bars["date"].min(),
        "last_date": bars["date"].max(),
        "expected_trading_days": len(expected),
        "missing_dates": sorted(expected - actual),
        "extra_dates": sorted(actual - expected),
        "suspended_rows": int(bars["tradestatus"].eq("0").sum()),
        "checks": checks,
        "passed": all(checks.values()),
    }


def main() -> None:
    """Fetch two small API results and save raw responses and an audit summary."""
    socket.setdefaulttimeout(20)
    print(f"Requesting {CODE}, {START} through {END}, adjustflag=3", flush=True)
    login = bs.login()
    if login.error_code != "0":
        raise RuntimeError(f"Login {login.error_code}: {login.error_msg}")
    try:
        bars = collect(bs.query_history_k_data_plus(
            CODE, FIELDS, start_date=START, end_date=END, frequency="d", adjustflag="3"
        ))
        calendar = collect(bs.query_trade_dates(start_date=START, end_date=END))
    finally:
        bs.logout()
    summary = validate(bars, calendar)
    now = datetime.now(timezone.utc)
    destination = Path(__file__).resolve().parent / "data" / "source_check" / now.strftime(
        "%Y%m%dT%H%M%S%fZ"
    )
    destination.mkdir(parents=True, exist_ok=False)
    bars_path = destination / "bars.csv"
    bars.to_csv(bars_path, index=False, encoding="utf-8")
    calendar.to_csv(destination / "calendar.csv", index=False, encoding="utf-8")
    summary.update({
        "provider": "BaoStock", "sdk_version": importlib.metadata.version("baostock"),
        "retrieved_at_utc": now.isoformat(), "code": CODE,
        "requested_start": START, "requested_end": END, "adjustflag": "3",
        "bars_sha256": hashlib.sha256(bars_path.read_bytes()).hexdigest(),
        "output_directory": str(destination),
        "scope": "Single-stock connectivity and structural checks; not research evidence.",
    })
    report = json.dumps(summary, indent=2, ensure_ascii=False)
    (destination / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)
    print(bars.head(3).to_string(index=False))
    if not summary["passed"]:
        raise RuntimeError("Data checks failed. Inspect the saved summary before proceeding.")


if __name__ == "__main__":
    main()
