"""Audit BaoStock adjustment conventions around one observed corporate action."""

import hashlib
import importlib.metadata
import json
import socket
from datetime import datetime, timezone
from pathlib import Path

import baostock as bs
import numpy as np
import pandas as pd

from check_data_source import collect


CODE = "sh.600000"
START, END = "2024-07-08", "2024-07-26"
EVENT = "2024-07-18"
FIELDS = "date,code,open,high,low,close,volume,amount,adjustflag,tradestatus"


def audit(frames: dict, factors: pd.DataFrame) -> tuple:
    """Return diagnostic summary and a conversion preview, without Qlib ingestion.

    factor = backward_close / raw_close, anchored so the first close is one.
    Adjusted volume is a Qlib normalization convention, not actual share volume.
    VWAP below is daily amount/volume, not an intraday execution simulation.
    """
    raw, front, back = (frames[name].set_index("date") for name in ("raw", "front", "back"))
    if raw.empty or not raw.index.equals(front.index) or not raw.index.equals(back.index):
        raise ValueError("Empty data or different dates across adjustment modes.")
    if not {"code", "dividOperateDate"}.issubset(factors.columns):
        raise ValueError(f"Unexpected factor schema: {list(factors.columns)}")
    prices = ["open", "high", "low", "close"]
    numeric = {}
    for name, table in (("raw", raw), ("front", front), ("back", back)):
        numeric[name] = table[prices + ["volume", "amount"]].apply(pd.to_numeric, errors="raise")
    r, f, b = (numeric[name] for name in ("raw", "front", "back"))
    if not all(np.isfinite(table.to_numpy()).all() for table in numeric.values()):
        raise ValueError("Nonfinite source values.")
    if not (r[prices + ["volume", "amount"]] > 0).all().all():
        raise ValueError("Audit window requires positive prices and active trading.")
    ratio = b["close"] / r["close"]
    front_ratio = f["close"] / r["close"]
    anchor = float(b["close"].iloc[0])
    factor = ratio / anchor
    preview = pd.DataFrame(index=r.index)
    preview["symbol"] = CODE.replace(".", "").upper()
    for column in prices:
        preview[column] = r[column] * factor
    preview["volume"] = r["volume"] / factor
    preview["amount"] = r["amount"]
    preview["vwap"] = r["amount"] / r["volume"] * factor
    preview["factor"] = factor
    raw_return = r["close"].pct_change(fill_method=None)
    front_return = f["close"].pct_change(fill_method=None)
    back_return = b["close"].pct_change(fill_method=None)
    factor_step = ratio / ratio.shift(1) - 1
    changed = factor_step.abs() > 1e-4
    calendar = frames["calendar"]
    expected_dates = set(calendar.loc[calendar["is_trading_day"] == "1", "calendar_date"])
    price_errors = {
        "back": float(np.max(np.abs(b[prices].to_numpy() - r[prices].mul(ratio, axis=0).to_numpy()))),
        "front": float(np.max(np.abs(f[prices].to_numpy() - r[prices].mul(front_ratio, axis=0).to_numpy()))),
    }
    checks = {
        "unique_sorted_dates": bool(r.index.is_unique and r.index.is_monotonic_increasing),
        "calendar_coverage": bool(expected_dates) and set(r.index) == expected_dates,
        "within_window": bool(((r.index >= START) & (r.index <= END)).all()),
        "correct_codes": all(table["code"].eq(CODE).all() for table in (raw, front, back)),
        "correct_adjustment_flags": all(frames[name]["adjustflag"].eq(flag).all() for name, flag in (("raw", "3"), ("front", "2"), ("back", "1"))),
        "event_in_factor_response": bool(((factors["code"] == CODE) & (factors["dividOperateDate"] == EVENT)).any()),
        "factor_changes_at_event": EVENT in ratio.index and bool(changed.loc[EVENT]),
        "only_event_has_material_factor_change": set(ratio.index[changed]) == {EVENT},
        "ohlc_same_daily_multiplier": max(price_errors.values()) < 0.002,
        "front_back_returns_agree": bool(np.allclose(front_return.iloc[1:], back_return.iloc[1:], atol=1e-4, rtol=0)),
        "source_volume_unchanged": bool(r["volume"].equals(f["volume"]) and r["volume"].equals(b["volume"])),
        "source_amount_unchanged": bool(np.allclose(r["amount"], f["amount"]) and np.allclose(r["amount"], b["amount"])),
        "vwap_inside_raw_daily_range": bool(((r["amount"] / r["volume"] >= r["low"] - 0.01) & (r["amount"] / r["volume"] <= r["high"] + 0.01)).all()),
        "normalized_first_close_one": bool(np.isclose(preview["close"].iloc[0], 1)),
        "vwap_volume_preserve_amount": bool(np.allclose(preview["vwap"] * preview["volume"], r["amount"])),
        "recover_raw_close": bool(np.allclose(preview["close"] / preview["factor"], r["close"])),
        "recover_raw_volume": bool(np.allclose(preview["volume"] * preview["factor"], r["volume"])),
    }
    report = {
        "code": CODE, "start": START, "end": END, "rows_per_mode": len(raw),
        "event_date": EVENT, "raw_event_return": float(raw_return.loc[EVENT]),
        "front_event_return": float(front_return.loc[EVENT]),
        "back_event_return": float(back_return.loc[EVENT]),
        "max_ohlc_reconstruction_error": price_errors,
        "checks": {key: bool(value) for key, value in checks.items()},
        "passed": bool(all(checks.values())),
        "scope": "One-stock adjustment audit; conversion preview only, no model or backtest.",
        "limitations": "Same-provider checks, not independent truth. Fixed data snapshot; not point-in-time certification. Anchor must remain fixed when appending data.",
    }
    return report, preview.reset_index()


def main() -> None:
    """Save three raw responses, corporate-action factors, and audit artifacts."""
    socket.setdefaulttimeout(20)
    login = bs.login()
    if login.error_code != "0":
        raise RuntimeError(f"Login failed: {login.error_code}: {login.error_msg}")
    frames = {}
    try:
        for name, flag in (("raw", "3"), ("front", "2"), ("back", "1")):
            print(f"Fetching {name}: {CODE} {START} through {END}", flush=True)
            frames[name] = collect(bs.query_history_k_data_plus(
                CODE, FIELDS, start_date=START, end_date=END, frequency="d", adjustflag=flag
            ))
        factors = collect(bs.query_adjust_factor(CODE, start_date="2024-01-01", end_date="2024-12-31"))
        frames["calendar"] = collect(bs.query_trade_dates(start_date=START, end_date=END))
    finally:
        bs.logout()
    now = datetime.now(timezone.utc)
    destination = Path(__file__).resolve().parent / "data" / "adjustment_check" / now.strftime("%Y%m%dT%H%M%S%fZ")
    destination.mkdir(parents=True, exist_ok=False)
    files = {**frames, "corporate_actions": factors}
    hashes = {}
    for name, frame in files.items():
        path = destination / f"{name}.csv"
        frame.to_csv(path, index=False, encoding="utf-8")
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    report, preview = audit(frames, factors)
    if report["passed"]:
        preview.to_csv(destination / "qlib_input_preview.csv", index=False, encoding="utf-8")
    report.update({"retrieved_at_utc": now.isoformat(), "baostock_version": importlib.metadata.version("baostock"), "raw_file_sha256": hashes, "output_directory": str(destination)})
    text = json.dumps(report, indent=2, ensure_ascii=False)
    (destination / "summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    if not report["passed"]:
        raise RuntimeError("Adjustment audit failed; inspect saved inputs and summary.")


if __name__ == "__main__":
    main()
