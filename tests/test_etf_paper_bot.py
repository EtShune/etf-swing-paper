"""Completely offline unit test suite for the P3B_01 ETF paper-trading bot."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from etf_swing_paper.broker_alpaca import (
    AccountSnapshot,
    AlpacaPaperBroker,
    MarketClock,
    OrderRecord,
    PaperOnlyViolationError,
    PositionSnapshot,
)
from etf_swing_paper.config import BotConfig, PathsConfig, compute_equal_sector_weights, load_config
from etf_swing_paper.logging_utils import JsonlLogger
from etf_swing_paper.reconcile import (
    compute_slippage_bps,
    load_order_ledger,
    reconcile_fills,
    record_submitted_order,
)
from etf_swing_paper.run_daily import run_daily_pipeline
from etf_swing_paper.strategy import (
    apply_rebalance_deadband,
    build_client_order_id,
    compute_ewma_annualized_vol,
    compute_target_weights,
    compute_tsmom_signal,
    generate_rebalance_plan,
)

NY_TZ = ZoneInfo("America/New_York")


def _make_daily_bars(
    closes: list[float],
    end_date: date = date(2026, 6, 15),
) -> pd.DataFrame:
    """Create synthetic trading-day daily bars ending on end_date (business days)."""
    dates = pd.bdate_range(end=pd.Timestamp(end_date), periods=len(closes))
    timestamps = [
        datetime(d.year, d.month, d.day, 16, 0, tzinfo=NY_TZ).astimezone(timezone.utc)
        for d in dates
    ]
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "session_date": [d.date() for d in dates],
            "open": closes,
            "high": [c * 1.005 for c in closes],
            "low": [c * 0.995 for c in closes],
            "close": closes,
            "volume": [1_000_000.0] * len(closes),
        }
    )


def _temp_config(tmp_path: Path) -> BotConfig:
    base_cfg = load_config()
    return replace(
        base_cfg,
        paths=PathsConfig(
            logs_dir=tmp_path / "logs",
            state_dir=tmp_path / "state",
            events_log=tmp_path / "logs" / "bot_events.jsonl",
            drift_report_log=tmp_path / "logs" / "drift_report.jsonl",
            order_ledger=tmp_path / "state" / "order_ledger.json",
        ),
    )


class FakeBroker:
    """In-memory mock broker matching AlpacaPaperBroker's public interface (zero network)."""

    def __init__(
        self,
        *,
        bars_by_symbol: dict[str, pd.DataFrame],
        positions: dict[str, PositionSnapshot] | None = None,
        equity: float = 100_000.0,
        is_open: bool = True,
        now_ny: datetime | None = None,
        recent_orders: list[OrderRecord] | None = None,
    ) -> None:
        self.bars_by_symbol = bars_by_symbol
        self.positions = positions or {}
        self.equity = equity
        self.is_open = is_open
        self.now_ny = now_ny or datetime(2026, 6, 16, 10, 0, tzinfo=NY_TZ)
        self.recent_orders: list[OrderRecord] = list(recent_orders or [])
        self.submitted_calls: list[dict[str, object]] = []

    def get_account_snapshot(self) -> AccountSnapshot:
        return AccountSnapshot(
            equity=self.equity,
            cash=self.equity,
            buying_power=self.equity,
            portfolio_value=self.equity,
            currency="USD",
            status="active",
        )

    def get_open_positions(self) -> dict[str, PositionSnapshot]:
        return dict(self.positions)

    def get_daily_bars(self, symbols, lookback_days: int = 400, end_utc=None) -> dict[str, pd.DataFrame]:
        return {sym: self.bars_by_symbol[sym].copy() for sym in symbols}

    def get_market_clock(self) -> MarketClock:
        next_open = self.now_ny + timedelta(days=1)
        next_close = self.now_ny.replace(hour=16, minute=0)
        return MarketClock(
            timestamp_utc=self.now_ny.astimezone(timezone.utc),
            timestamp_ny=self.now_ny,
            is_open=self.is_open,
            next_open_ny=next_open,
            next_close_ny=next_close,
        )

    def get_recent_orders(self, trade_date) -> list[OrderRecord]:
        return list(self.recent_orders)

    def submit_paper_order(
        self,
        symbol: str,
        notional_or_qty: float,
        side: str,
        client_order_id: str,
        order_type: str = "market",
        tif: str = "day",
    ) -> OrderRecord:
        self.submitted_calls.append(
            {
                "symbol": symbol,
                "qty": notional_or_qty,
                "side": side,
                "client_order_id": client_order_id,
                "order_type": order_type,
                "tif": tif,
            }
        )
        rec = OrderRecord(
            id=f"paper-ord-{len(self.submitted_calls)}",
            client_order_id=client_order_id,
            symbol=symbol,
            side=side,
            qty=float(notional_or_qty),
            notional=None,
            status="accepted",
            filled_qty=0.0,
            filled_avg_price=None,
            submitted_at=self.now_ny.astimezone(timezone.utc),
            filled_at=None,
        )
        self.recent_orders.append(rec)
        return rec


# ---------------------------------------------------------------------------
# 1. Paper-only guard tests
# ---------------------------------------------------------------------------


def test_paper_only_guard_rejects_false_or_missing_env(monkeypatch: pytest.MonkeyPatch) -> None:
    dummy_client = SimpleNamespace(_base_url="https://paper-api.alpaca.markets", _sandbox=True)

    monkeypatch.setenv("ALPACA_PAPER", "false")
    monkeypatch.delenv("ALPACA_BASE_URL", raising=False)
    monkeypatch.delenv("APCA_API_BASE_URL", raising=False)
    with pytest.raises(PaperOnlyViolationError):
        AlpacaPaperBroker(load_env=False, trading_client=dummy_client, data_client=SimpleNamespace())

    monkeypatch.delenv("ALPACA_PAPER", raising=False)
    with pytest.raises(PaperOnlyViolationError):
        AlpacaPaperBroker(load_env=False, trading_client=dummy_client, data_client=SimpleNamespace())

    monkeypatch.setenv("ALPACA_PAPER", "true")
    with pytest.raises(PaperOnlyViolationError):
        AlpacaPaperBroker(
            paper=False,
            load_env=False,
            trading_client=dummy_client,
            data_client=SimpleNamespace(),
        )


def test_paper_only_guard_rejects_live_urls(monkeypatch: pytest.MonkeyPatch) -> None:
    dummy_client = SimpleNamespace(_base_url="https://paper-api.alpaca.markets", _sandbox=True)
    monkeypatch.setenv("ALPACA_PAPER", "true")
    monkeypatch.delenv("ALPACA_BASE_URL", raising=False)
    monkeypatch.delenv("APCA_API_BASE_URL", raising=False)

    # Reject explicit live url_override
    with pytest.raises(PaperOnlyViolationError):
        AlpacaPaperBroker(
            url_override="https://api.alpaca.markets",
            load_env=False,
            trading_client=dummy_client,
            data_client=SimpleNamespace(),
        )

    # Reject live ALPACA_BASE_URL in environment
    monkeypatch.setenv("ALPACA_BASE_URL", "https://api.alpaca.markets/v2")
    with pytest.raises(PaperOnlyViolationError):
        AlpacaPaperBroker(load_env=False, trading_client=dummy_client, data_client=SimpleNamespace())
    monkeypatch.delenv("ALPACA_BASE_URL", raising=False)

    # Reject misconfigured client pointing to live endpoint
    live_client = SimpleNamespace(_base_url="https://api.alpaca.markets", _sandbox=False)
    with pytest.raises(PaperOnlyViolationError):
        AlpacaPaperBroker(load_env=False, trading_client=live_client, data_client=SimpleNamespace())

    # Valid paper configuration succeeds offline with injected mock clients
    broker = AlpacaPaperBroker(
        url_override="https://paper-api.alpaca.markets",
        load_env=False,
        trading_client=dummy_client,
        data_client=SimpleNamespace(),
    )
    assert broker.data_feed == "iex"


# ---------------------------------------------------------------------------
# 2. P3B_01 Long-Flat blend math & Zero Lookahead
# ---------------------------------------------------------------------------


def test_p3b01_tsmom_long_flat_blend_math() -> None:
    # Monotonic uptrend -> all 4 horizons +1.0 -> blend = 1.0
    up = pd.Series([100.0 + i * 0.5 for i in range(260)])
    blended_up, h_up = compute_tsmom_signal(up)
    assert blended_up == pytest.approx(1.0)
    assert h_up == {20: 1.0, 60: 1.0, 120: 1.0, 252: 1.0}

    # Monotonic downtrend -> all 4 horizons 0.0 (Long-Flat, never negative)
    down = pd.Series([300.0 - i * 0.5 for i in range(260)])
    blended_down, h_down = compute_tsmom_signal(down)
    assert blended_down == pytest.approx(0.0)
    assert h_down == {20: 0.0, 60: 0.0, 120: 0.0, 252: 0.0}

    # Mixed: latest=100; t-20=90 (+1), t-60=95 (+1), t-120=110 (0), t-252=120 (0) -> 0.50
    mixed = [100.0] * 260
    mixed[-1] = 100.0
    mixed[-1 - 20] = 90.0
    mixed[-1 - 60] = 95.0
    mixed[-1 - 120] = 110.0
    mixed[-1 - 252] = 120.0
    blended_mix, h_mix = compute_tsmom_signal(pd.Series(mixed))
    assert blended_mix == pytest.approx(0.50)
    assert h_mix == {20: 1.0, 60: 1.0, 120: 0.0, 252: 0.0}

    # Shorting is strictly forbidden
    with pytest.raises(ValueError):
        compute_tsmom_signal(up, allow_short=True)


def test_zero_lookahead_excludes_same_day_intraday_bar(tmp_path: Path) -> None:
    cfg = _temp_config(tmp_path)
    trade_date = date(2026, 6, 16)

    # Monotonic downtrend through 2026-06-15, plus a fake same-day 2026-06-16 bar spiking to 9999
    down_closes = [300.0 - i * 0.5 for i in range(260)]
    bars = {}
    for sym in cfg.symbols:
        df = _make_daily_bars(down_closes, end_date=date(2026, 6, 15))
        intraday_row = pd.DataFrame(
            [
                {
                    "timestamp": datetime(2026, 6, 16, 11, 30, tzinfo=NY_TZ).astimezone(timezone.utc),
                    "session_date": trade_date,
                    "open": 9999.0,
                    "high": 9999.0,
                    "low": 9999.0,
                    "close": 9999.0,
                    "volume": 500_000.0,
                }
            ]
        )
        bars[sym] = pd.concat([df, intraday_row], ignore_index=True)

    signals = compute_target_weights(bars, cfg, active_trade_date=trade_date)
    for sym, sig in signals.items():
        assert sig.last_bar_date == date(2026, 6, 15)
        assert sig.blended_signal == pytest.approx(0.0)
        assert sig.target_weight == pytest.approx(0.0)


def test_ewma_vol_floor() -> None:
    flat_prices = pd.Series([100.0] * 260)
    vol = compute_ewma_annualized_vol(flat_prices, span=20, bars_per_year=252.0, vol_floor=0.05)
    assert vol == pytest.approx(0.05)


# ---------------------------------------------------------------------------
# 3. Equal-sector weighting & 4. Gross exposure / single-weight caps
# ---------------------------------------------------------------------------


def test_equal_sector_weighting_matches_p3b01_universe() -> None:
    cfg = load_config()
    by_sym = {a.symbol: a for a in cfg.universe}

    assert by_sym["SPY"].sector == "equities"
    assert by_sym["QQQ"].sector == "equities"
    assert by_sym["GLD"].sector == "metals"
    assert by_sym["DBC"].sector == "commodities"
    assert by_sym["IEF"].sector == "rates"

    assert by_sym["SPY"].sector_weight == pytest.approx(0.125)
    assert by_sym["QQQ"].sector_weight == pytest.approx(0.125)
    assert by_sym["GLD"].sector_weight == pytest.approx(0.25)
    assert by_sym["DBC"].sector_weight == pytest.approx(0.25)
    assert by_sym["IEF"].sector_weight == pytest.approx(0.25)
    assert sum(a.sector_weight for a in cfg.universe) == pytest.approx(1.0)

    computed = compute_equal_sector_weights([(a.symbol, a.sector) for a in cfg.universe])
    assert computed == {"SPY": 0.125, "QQQ": 0.125, "GLD": 0.25, "DBC": 0.25, "IEF": 0.25}


def test_gross_exposure_cap_and_single_weight_cap(tmp_path: Path) -> None:
    cfg = _temp_config(tmp_path)
    # Very smooth uptrend -> very low vol (hits 0.05 floor) -> raw weights:
    # SPY/QQQ = 1.0 * 0.125 * (0.10 / 0.05) = 0.25 each; GLD/DBC/IEF = 1.0 * 0.25 * 2 = 0.50 each
    # Sum = 2.00 -> must scale down to gross <= 0.98 and each <= 0.50
    smooth_up = [100.0 * (1.0005**i) for i in range(260)]
    bars = {sym: _make_daily_bars(smooth_up, end_date=date(2026, 6, 15)) for sym in cfg.symbols}

    signals = compute_target_weights(bars, cfg, active_trade_date=date(2026, 6, 16))
    gross = sum(s.target_weight for s in signals.values())

    assert gross <= 0.98 + 1e-12
    assert gross == pytest.approx(0.98, abs=1e-9)
    for sym, sig in signals.items():
        assert sig.capped_weight <= 0.50 + 1e-12
        assert sig.target_weight <= 0.50 + 1e-12

    # Relative ratio preserved: GLD weight == 2x SPY weight
    assert signals["GLD"].target_weight == pytest.approx(2.0 * signals["SPY"].target_weight, rel=1e-6)


# ---------------------------------------------------------------------------
# 5. Rebalance deadband (0.10) including exit-to-flat & micro-trade filter
# ---------------------------------------------------------------------------


def test_rebalance_deadband_and_exit_to_flat() -> None:
    # Within 10% relative deadband: |0.215 - 0.20| = 0.015 <= 0.10 * 0.215 = 0.0215 -> hold 0.20
    w_exec, held = apply_rebalance_deadband(target_weight=0.215, current_weight=0.20, deadband=0.10)
    assert held is True
    assert w_exec == pytest.approx(0.20)

    # Outside 10% relative deadband: |0.25 - 0.20| = 0.05 > 0.10 * 0.25 = 0.025 -> trade to 0.25
    w_exec2, held2 = apply_rebalance_deadband(target_weight=0.25, current_weight=0.20, deadband=0.10)
    assert held2 is False
    assert w_exec2 == pytest.approx(0.25)

    # Exit-to-flat override: target 0.0 while holding 0.15 -> exits cleanly to 0.0
    w_exec3, held3 = apply_rebalance_deadband(target_weight=0.0, current_weight=0.15, deadband=0.10)
    assert held3 is False
    assert w_exec3 == pytest.approx(0.0)


def test_micro_trade_below_100_notional_is_skipped(tmp_path: Path) -> None:
    cfg = _temp_config(tmp_path)
    # Create an uptrend for SPY only (others flat) with tiny equity so delta notional < $100
    up = [10.0 * (1.001**i) for i in range(260)]
    down = [100.0 - i * 0.2 for i in range(260)]
    bars = {
        "SPY": _make_daily_bars(up, end_date=date(2026, 6, 15)),
        "QQQ": _make_daily_bars(down, end_date=date(2026, 6, 15)),
        "GLD": _make_daily_bars(down, end_date=date(2026, 6, 15)),
        "DBC": _make_daily_bars(down, end_date=date(2026, 6, 15)),
        "IEF": _make_daily_bars(down, end_date=date(2026, 6, 15)),
    }
    decision = generate_rebalance_plan(
        bars_by_symbol=bars,
        positions={},
        equity=200.0,  # 25% of $200 = $50 < $100 min_trade_notional
        config=cfg,
        active_trade_date=date(2026, 6, 16),
    )
    assert decision.orders == []
    assert decision.skipped_reasons["SPY"] == "below_min_notional"


# ---------------------------------------------------------------------------
# 6. SELL-before-BUY order sequencing
# ---------------------------------------------------------------------------


def test_sell_orders_are_queued_before_buy_orders(tmp_path: Path) -> None:
    cfg = _temp_config(tmp_path)
    up = [100.0 * (1.001**i) for i in range(260)]
    down = [200.0 - i * 0.4 for i in range(260)]

    # SPY & DBC downtrend (must SELL to exit); GLD & IEF uptrend (must BUY); QQQ flat & unheld
    bars = {
        "SPY": _make_daily_bars(down, end_date=date(2026, 6, 15)),
        "QQQ": _make_daily_bars(down, end_date=date(2026, 6, 15)),
        "GLD": _make_daily_bars(up, end_date=date(2026, 6, 15)),
        "DBC": _make_daily_bars(down, end_date=date(2026, 6, 15)),
        "IEF": _make_daily_bars(up, end_date=date(2026, 6, 15)),
    }
    positions = {
        "SPY": PositionSnapshot("SPY", qty=150.0, market_value=15_000.0, avg_entry_price=100.0, current_price=100.0, unrealized_pl=0.0),
        "DBC": PositionSnapshot("DBC", qty=200.0, market_value=20_000.0, avg_entry_price=100.0, current_price=100.0, unrealized_pl=0.0),
    }

    decision = generate_rebalance_plan(
        bars_by_symbol=bars,
        positions=positions,
        equity=100_000.0,
        config=cfg,
        active_trade_date=date(2026, 6, 16),
    )

    sides = [o.side for o in decision.orders]
    assert "sell" in sides and "buy" in sides
    first_buy_idx = sides.index("buy")
    assert all(s == "sell" for s in sides[:first_buy_idx])
    assert all(s == "buy" for s in sides[first_buy_idx:])
    assert [o.symbol for o in decision.orders[:first_buy_idx]] == ["DBC", "SPY"]
    assert [o.symbol for o in decision.orders[first_buy_idx:]] == ["GLD", "IEF"]


# ---------------------------------------------------------------------------
# 7. Idempotent duplicate-order blocking, dry-run default, & calendar safety
# ---------------------------------------------------------------------------


def test_dry_run_submits_zero_orders_and_writes_no_ledger(tmp_path: Path) -> None:
    cfg = _temp_config(tmp_path)
    up = [100.0 * (1.001**i) for i in range(260)]
    bars = {sym: _make_daily_bars(up, end_date=date(2026, 6, 15)) for sym in cfg.symbols}
    broker = FakeBroker(bars_by_symbol=bars, equity=100_000.0, is_open=False)

    res = run_daily_pipeline(cfg, broker, dry_run=True, allow_closed_market=True)
    assert res.status == "dry_run_complete"
    assert res.submitted_orders == []
    assert broker.submitted_calls == []
    assert res.decision is not None and len(res.decision.orders) == 5
    assert not cfg.paths.order_ledger.exists()


def test_submit_paper_exits_cleanly_on_closed_market(tmp_path: Path) -> None:
    cfg = _temp_config(tmp_path)
    up = [100.0 * (1.001**i) for i in range(260)]
    bars = {sym: _make_daily_bars(up, end_date=date(2026, 6, 15)) for sym in cfg.symbols}
    broker = FakeBroker(bars_by_symbol=bars, equity=100_000.0, is_open=False)

    res = run_daily_pipeline(cfg, broker, dry_run=False, allow_closed_market=True)
    assert res.status == "skipped_market_closed"
    assert res.submitted_orders == []
    assert broker.submitted_calls == []


def test_idempotent_duplicate_order_blocking(tmp_path: Path) -> None:
    cfg = _temp_config(tmp_path)
    up = [100.0 * (1.001**i) for i in range(260)]
    bars = {sym: _make_daily_bars(up, end_date=date(2026, 6, 15)) for sym in cfg.symbols}
    broker = FakeBroker(
        bars_by_symbol=bars,
        equity=100_000.0,
        is_open=True,
        now_ny=datetime(2026, 6, 16, 10, 0, tzinfo=NY_TZ),
    )

    # First run submits 5 paper orders with deterministic client_order_ids
    first = run_daily_pipeline(cfg, broker, dry_run=False)
    assert first.status == "paper_submit_complete"
    assert len(first.submitted_orders) == 5
    assert len(broker.submitted_calls) == 5
    expected_cid = build_client_order_id("p3b01", date(2026, 6, 16), "SPY", "buy")
    assert expected_cid == "p3b01-2026-06-16-SPY-buy"
    assert any(o.client_order_id == expected_cid for o in first.submitted_orders)

    # Re-run on the exact same date -> zero duplicate orders submitted
    second = run_daily_pipeline(cfg, broker, dry_run=False)
    assert len(second.submitted_orders) == 0
    assert len(second.blocked_duplicates) == 5
    assert len(broker.submitted_calls) == 5

    # Even if broker recent_orders is cleared, local ledger still blocks duplicates
    broker.recent_orders.clear()
    third = run_daily_pipeline(cfg, broker, dry_run=False)
    assert len(third.submitted_orders) == 0
    assert len(third.blocked_duplicates) == 5
    assert len(broker.submitted_calls) == 5


# ---------------------------------------------------------------------------
# 8. Reconciliation slippage in bps & drift_report.jsonl
# ---------------------------------------------------------------------------


def test_reconcile_slippage_bps_and_drift_jsonl(tmp_path: Path) -> None:
    # Direct formula checks
    buy_slip, buy_diff = compute_slippage_bps(expected_price=100.0, filled_avg_price=100.25, side="buy")
    assert buy_slip == pytest.approx(25.0)
    assert buy_diff == pytest.approx(25.0)

    sell_slip, sell_diff = compute_slippage_bps(expected_price=100.0, filled_avg_price=99.80, side="sell")
    assert sell_slip == pytest.approx(20.0)
    assert sell_diff == pytest.approx(-20.0)

    # Price improvement -> negative adverse slippage
    imp_slip, _ = compute_slippage_bps(expected_price=100.0, filled_avg_price=99.90, side="buy")
    assert imp_slip == pytest.approx(-10.0)

    # End-to-end reconcile_fills with mocked broker orders
    ledger_path = tmp_path / "state" / "order_ledger.json"
    drift_log_path = tmp_path / "logs" / "drift_report.jsonl"

    cid_buy = "p3b01-2026-06-16-SPY-buy"
    cid_sell = "p3b01-2026-06-16-GLD-sell"
    record_submitted_order(
        ledger_path,
        client_order_id=cid_buy,
        broker_order_id="ord-1",
        trade_date_ny="2026-06-16",
        symbol="SPY",
        side="buy",
        qty=20.0,
        expected_price=500.00,
    )
    record_submitted_order(
        ledger_path,
        client_order_id=cid_sell,
        broker_order_id="ord-2",
        trade_date_ny="2026-06-16",
        symbol="GLD",
        side="sell",
        qty=50.0,
        expected_price=200.00,
    )

    filled_orders = [
        OrderRecord(
            id="ord-1",
            client_order_id=cid_buy,
            symbol="SPY",
            side="buy",
            qty=20.0,
            notional=None,
            status="filled",
            filled_qty=20.0,
            filled_avg_price=500.50,  # +10 bps adverse slippage
            submitted_at=datetime(2026, 6, 16, 14, 0, tzinfo=timezone.utc),
            filled_at=datetime(2026, 6, 16, 14, 0, 5, tzinfo=timezone.utc),
        ),
        OrderRecord(
            id="ord-2",
            client_order_id=cid_sell,
            symbol="GLD",
            side="sell",
            qty=50.0,
            notional=None,
            status="filled",
            filled_qty=50.0,
            filled_avg_price=200.10,  # -5 bps (price improvement on sell)
            submitted_at=datetime(2026, 6, 16, 14, 0, tzinfo=timezone.utc),
            filled_at=datetime(2026, 6, 16, 14, 0, 5, tzinfo=timezone.utc),
        ),
    ]
    broker = FakeBroker(bars_by_symbol={}, recent_orders=filled_orders)

    drift_records = reconcile_fills(
        broker=broker,
        ledger_path=ledger_path,
        drift_log_path=drift_log_path,
        run_id="test-run-001",
    )
    assert len(drift_records) == 2
    by_sym = {r.symbol: r for r in drift_records}
    assert by_sym["SPY"].slippage_bps == pytest.approx(10.0)
    assert by_sym["GLD"].slippage_bps == pytest.approx(-5.0)

    # Verify JSONL schema in logs/drift_report.jsonl
    lines = [json.loads(line) for line in drift_log_path.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 2
    for row in lines:
        assert set(row.keys()) == {"ts_utc", "run_id", "module", "event_type", "symbol", "payload"}
        assert row["run_id"] == "test-run-001"
        assert row["event_type"] == "fill_drift_reconciled"
        assert "slippage_bps" in row["payload"]

    # Ledger entries are now marked reconciled -> second call does not duplicate
    ledger = load_order_ledger(ledger_path)
    assert ledger[cid_buy]["reconciled"] is True
    assert ledger[cid_sell]["reconciled"] is True
    assert reconcile_fills(broker, ledger_path, drift_log_path, run_id="test-run-002") == []


# ---------------------------------------------------------------------------
# 9. Structured JSONL logger redaction check
# ---------------------------------------------------------------------------


def test_jsonl_logger_schema_and_secret_redaction(tmp_path: Path) -> None:
    log_file = tmp_path / "logs" / "events.jsonl"
    logger = JsonlLogger(log_file, run_id="run-secret-test")
    logger.log(
        module="broker_alpaca",
        event_type="config_check",
        symbol="SPY",
        payload={
            "alpaca_api_key": "DO_NOT_LEAK",
            "alpaca_secret_key": "SUPER_SECRET",
            "safe_value": 42,
        },
    )

    text = log_file.read_text(encoding="utf-8")
    assert "DO_NOT_LEAK" not in text
    assert "SUPER_SECRET" not in text
    rec = json.loads(text.strip())
    assert rec["payload"]["alpaca_api_key"] == "[REDACTED]"
    assert rec["payload"]["alpaca_secret_key"] == "[REDACTED]"
    assert rec["payload"]["safe_value"] == 42
