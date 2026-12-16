"""Order ledger persistence and live-vs-model execution drift reconciliation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from etf_swing_paper.logging_utils import JsonlLogger, utc_now_iso


@dataclass(frozen=True)
class DriftRecord:
    client_order_id: str
    broker_order_id: str
    trade_date_ny: str
    symbol: str
    side: str
    expected_price: float
    filled_avg_price: float
    filled_qty: float
    slippage_bps: float
    price_diff_bps: float
    notional_slippage_usd: float


def load_order_ledger(ledger_path: str | Path) -> dict[str, dict[str, Any]]:
    """Load local order ledger mapping client_order_id -> order metadata."""
    path = Path(ledger_path)
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "orders" in raw and isinstance(raw["orders"], dict):
        return dict(raw["orders"])
    if isinstance(raw, dict):
        return dict(raw)
    return {}


def save_order_ledger(ledger_path: str | Path, orders: dict[str, dict[str, Any]]) -> None:
    """Persist local order ledger safely to disk."""
    path = Path(ledger_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"orders": orders, "updated_at_utc": utc_now_iso()}
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def record_submitted_order(
    ledger_path: str | Path,
    *,
    client_order_id: str,
    broker_order_id: str,
    trade_date_ny: date | str,
    symbol: str,
    side: str,
    qty: float,
    expected_price: float,
) -> dict[str, Any]:
    """Record a submitted paper order in the local ledger for idempotency and drift tracking."""
    ledger = load_order_ledger(ledger_path)
    date_str = trade_date_ny.isoformat() if isinstance(trade_date_ny, date) else str(trade_date_ny)
    entry = {
        "client_order_id": client_order_id,
        "broker_order_id": broker_order_id,
        "trade_date_ny": date_str,
        "symbol": symbol.upper(),
        "side": side.lower(),
        "qty": float(qty),
        "expected_price": float(expected_price),
        "submitted_at_utc": utc_now_iso(),
        "reconciled": False,
    }
    ledger[client_order_id] = entry
    save_order_ledger(ledger_path, ledger)
    return entry


def compute_slippage_bps(
    expected_price: float,
    filled_avg_price: float,
    side: str,
) -> tuple[float, float]:
    """Compute (adverse_slippage_bps, raw_price_diff_bps).

    Positive adverse_slippage_bps means execution cost (bought higher or sold lower
    than expected_price). Negative means favorable price improvement.
    """
    if expected_price <= 0.0:
        raise ValueError(f"expected_price must be positive, got {expected_price}.")
    if filled_avg_price <= 0.0:
        raise ValueError(f"filled_avg_price must be positive, got {filled_avg_price}.")

    side_norm = side.strip().lower()
    if side_norm not in {"buy", "sell"}:
        raise ValueError(f"Invalid side '{side}'; expected 'buy' or 'sell'.")

    price_diff_bps = ((filled_avg_price - expected_price) / expected_price) * 10_000.0
    slippage_bps = price_diff_bps if side_norm == "buy" else -price_diff_bps
    return slippage_bps, price_diff_bps


def reconcile_fills(
    broker: Any,
    ledger_path: str | Path,
    drift_log_path: str | Path,
    run_id: str | None = None,
    lookback_date: date | None = None,
) -> list[DriftRecord]:
    """Compare prior expected execution prices against Alpaca filled_avg_price and log drift."""
    ledger = load_order_ledger(ledger_path)
    unreconciled = {
        cid: entry for cid, entry in ledger.items() if not entry.get("reconciled", False)
    }
    if not unreconciled:
        return []

    earliest_date = lookback_date
    for entry in unreconciled.values():
        raw_d = entry.get("trade_date_ny")
        if raw_d:
            parsed_d = date.fromisoformat(str(raw_d))
            if earliest_date is None or parsed_d < earliest_date:
                earliest_date = parsed_d
    if earliest_date is None:
        earliest_date = date.today()

    recent_orders = broker.get_recent_orders(earliest_date)
    by_cid = {o.client_order_id: o for o in recent_orders if getattr(o, "client_order_id", "")}
    by_id = {o.id: o for o in recent_orders if getattr(o, "id", "")}

    drift_logger = JsonlLogger(drift_log_path, run_id=run_id)
    records: list[DriftRecord] = []
    modified = False

    for cid, entry in unreconciled.items():
        broker_order = by_cid.get(cid) or by_id.get(str(entry.get("broker_order_id", "")))
        if broker_order is None:
            continue

        status = str(getattr(broker_order, "status", "")).lower()
        filled_price = getattr(broker_order, "filled_avg_price", None)
        filled_qty = float(getattr(broker_order, "filled_qty", 0.0) or 0.0)
        if status != "filled" or filled_price is None or float(filled_price) <= 0.0:
            continue

        expected_price = float(entry["expected_price"])
        side = str(entry["side"]).lower()
        symbol = str(entry["symbol"]).upper()
        slippage_bps, price_diff_bps = compute_slippage_bps(
            expected_price=expected_price,
            filled_avg_price=float(filled_price),
            side=side,
        )
        notional_slippage_usd = (slippage_bps / 10_000.0) * expected_price * filled_qty

        drift_rec = DriftRecord(
            client_order_id=cid,
            broker_order_id=str(getattr(broker_order, "id", entry.get("broker_order_id", ""))),
            trade_date_ny=str(entry.get("trade_date_ny", "")),
            symbol=symbol,
            side=side,
            expected_price=expected_price,
            filled_avg_price=float(filled_price),
            filled_qty=filled_qty,
            slippage_bps=slippage_bps,
            price_diff_bps=price_diff_bps,
            notional_slippage_usd=notional_slippage_usd,
        )

        drift_logger.log(
            module="reconcile",
            event_type="fill_drift_reconciled",
            symbol=symbol,
            payload={
                "client_order_id": drift_rec.client_order_id,
                "broker_order_id": drift_rec.broker_order_id,
                "trade_date_ny": drift_rec.trade_date_ny,
                "side": drift_rec.side,
                "expected_price": drift_rec.expected_price,
                "filled_avg_price": drift_rec.filled_avg_price,
                "filled_qty": drift_rec.filled_qty,
                "slippage_bps": round(drift_rec.slippage_bps, 4),
                "price_diff_bps": round(drift_rec.price_diff_bps, 4),
                "notional_slippage_usd": round(drift_rec.notional_slippage_usd, 4),
            },
        )

        ledger[cid] = {
            **entry,
            "reconciled": True,
            "filled_avg_price": float(filled_price),
            "filled_qty": filled_qty,
            "slippage_bps": round(slippage_bps, 4),
            "price_diff_bps": round(price_diff_bps, 4),
            "reconciled_at_utc": utc_now_iso(),
        }
        records.append(drift_rec)
        modified = True

    if modified:
        save_order_ledger(ledger_path, ledger)

    return records
