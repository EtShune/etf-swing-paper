"""Frozen P3B_01 Long-Flat Multi-Horizon TSMOM strategy and order sizing."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from etf_swing_paper.config import BotConfig


@dataclass(frozen=True)
class AssetSignal:
    symbol: str
    sector: str
    sector_weight: float
    last_bar_date: date
    last_close: float
    horizon_signals: dict[int, float]
    blended_signal: float
    annualized_vol: float
    raw_weight: float
    capped_weight: float
    target_weight: float


@dataclass(frozen=True)
class ProposedOrder:
    symbol: str
    side: str
    qty: float
    expected_price: float
    est_notional: float
    current_qty: float
    target_qty: float
    current_weight: float
    target_weight: float
    executed_weight: float
    client_order_id: str
    reason: str


@dataclass(frozen=True)
class PortfolioDecision:
    trade_date_ny: date
    equity: float
    gross_target_exposure: float
    gross_exec_exposure: float
    signals: dict[str, AssetSignal]
    current_weights: dict[str, float]
    exec_weights: dict[str, float]
    skipped_reasons: dict[str, str]
    orders: list[ProposedOrder]


def build_client_order_id(
    strategy_id: str,
    trade_date_ny: date | str,
    symbol: str,
    side: str,
) -> str:
    """Build deterministic idempotent client_order_id: p3b01-<YYYY-MM-DD>-<SYMBOL>-<side>."""
    date_str = trade_date_ny.isoformat() if isinstance(trade_date_ny, date) else str(trade_date_ny)
    return f"{strategy_id.lower()}-{date_str}-{symbol.upper()}-{side.lower()}"


def filter_completed_bars(
    bars_df: pd.DataFrame,
    active_trade_date: date,
    tz_name: str = "America/New_York",
) -> pd.DataFrame:
    """Return daily bars strictly prior to active_trade_date (zero lookahead)."""
    if bars_df is None or bars_df.empty:
        return pd.DataFrame(columns=["session_date", "close"])

    df = bars_df.copy()
    tz = ZoneInfo(tz_name)

    if "session_date" in df.columns:
        session_dates = pd.to_datetime(df["session_date"]).dt.date
    elif "timestamp" in df.columns:
        ts = pd.to_datetime(df["timestamp"], utc=True)
        session_dates = ts.dt.tz_convert(tz).dt.date
    elif isinstance(df.index, pd.DatetimeIndex):
        idx = df.index
        if idx.tz is None:
            session_dates = pd.Series(idx.date, index=df.index)
        else:
            session_dates = pd.Series(idx.tz_convert(tz).date, index=df.index)
    else:
        parsed_idx = pd.to_datetime(df.index)
        session_dates = pd.Series(parsed_idx.date, index=df.index)

    df["session_date"] = session_dates.values
    # Strictly prior to active trading session: never include partial intraday bars
    df = df.loc[df["session_date"] < active_trade_date].copy()
    df = df.sort_values("session_date").drop_duplicates(subset=["session_date"], keep="last")
    return df.reset_index(drop=True)


def compute_tsmom_signal(
    closes: pd.Series,
    horizons: Sequence[int] = (20, 60, 120, 252),
    allow_short: bool = False,
) -> tuple[float, dict[int, float]]:
    """Compute Long-Flat multi-horizon TSMOM blend in [0.0, 1.0]."""
    if allow_short:
        raise ValueError("P3B_01 Long-Flat strategy forbids shorting (allow_short must be False).")

    clean_closes = pd.Series(closes, dtype="float64").dropna().reset_index(drop=True)
    max_lookback = max(horizons)
    if len(clean_closes) <= max_lookback:
        raise ValueError(
            f"Need at least {max_lookback + 1} completed daily closes, got {len(clean_closes)}."
        )

    latest_close = float(clean_closes.iloc[-1])
    horizon_signals: dict[int, float] = {}
    for lookback in horizons:
        prior_close = float(clean_closes.iloc[-1 - lookback])
        horizon_signals[int(lookback)] = 1.0 if latest_close > prior_close else 0.0

    blended = sum(horizon_signals.values()) / float(len(horizons))
    return blended, horizon_signals


def compute_ewma_annualized_vol(
    closes: pd.Series,
    span: int = 20,
    bars_per_year: float = 252.0,
    vol_floor: float = 0.05,
) -> float:
    """Compute causal EWMA annualized daily volatility floored at vol_floor."""
    clean_closes = pd.Series(closes, dtype="float64").dropna().reset_index(drop=True)
    if len(clean_closes) < 3:
        raise ValueError("Need at least 3 closes to compute volatility.")

    returns = clean_closes.pct_change().dropna()
    ewma_std = float(returns.ewm(span=span, adjust=False).std().iloc[-1])
    if math.isnan(ewma_std) or ewma_std < 0.0:
        ewma_std = 0.0

    annualized = ewma_std * math.sqrt(float(bars_per_year))
    return max(annualized, float(vol_floor))


def compute_target_weights(
    bars_by_symbol: Mapping[str, pd.DataFrame],
    config: BotConfig,
    active_trade_date: date,
) -> dict[str, AssetSignal]:
    """Compute P3B_01 signals, EWMA vol, and capped target weights across the universe."""
    strat = config.strategy
    preliminary: list[dict[str, Any]] = []

    for asset in config.universe:
        raw_df = bars_by_symbol.get(asset.symbol)
        if raw_df is None or raw_df.empty:
            raise ValueError(f"Missing daily bar history for symbol {asset.symbol}.")

        completed = filter_completed_bars(raw_df, active_trade_date=active_trade_date, tz_name=config.timezone)
        if completed.empty:
            raise ValueError(
                f"No completed daily bars strictly prior to {active_trade_date} for {asset.symbol}."
            )

        closes = completed["close"].astype(float)
        blended, horizon_sigs = compute_tsmom_signal(
            closes=closes,
            horizons=strat.horizons,
            allow_short=strat.allow_short,
        )
        ann_vol = compute_ewma_annualized_vol(
            closes=closes,
            span=strat.vol_ewma_span,
            bars_per_year=strat.bars_per_year,
            vol_floor=strat.vol_floor,
        )

        raw_weight = blended * asset.sector_weight * (strat.target_annual_vol / ann_vol)
        capped_weight = min(raw_weight, strat.max_single_weight)

        preliminary.append(
            {
                "asset": asset,
                "last_bar_date": completed["session_date"].iloc[-1],
                "last_close": float(closes.iloc[-1]),
                "horizon_signals": horizon_sigs,
                "blended_signal": blended,
                "annualized_vol": ann_vol,
                "raw_weight": raw_weight,
                "capped_weight": capped_weight,
            }
        )

    gross_capped = sum(item["capped_weight"] for item in preliminary)
    scale_factor = (
        strat.max_gross_exposure / gross_capped
        if gross_capped > strat.max_gross_exposure and gross_capped > 0.0
        else 1.0
    )

    signals: dict[str, AssetSignal] = {}
    for item in preliminary:
        asset = item["asset"]
        target_weight = item["capped_weight"] * scale_factor
        signals[asset.symbol] = AssetSignal(
            symbol=asset.symbol,
            sector=asset.sector,
            sector_weight=asset.sector_weight,
            last_bar_date=item["last_bar_date"],
            last_close=item["last_close"],
            horizon_signals=item["horizon_signals"],
            blended_signal=item["blended_signal"],
            annualized_vol=item["annualized_vol"],
            raw_weight=item["raw_weight"],
            capped_weight=item["capped_weight"],
            target_weight=target_weight,
        )

    return signals


def apply_rebalance_deadband(
    target_weight: float,
    current_weight: float,
    deadband: float = 0.10,
) -> tuple[float, bool]:
    """Apply relative rebalance deadband, exiting cleanly to flat when target is 0.0."""
    if target_weight == 0.0 and current_weight > 0.0:
        return 0.0, False
    if target_weight == 0.0 and current_weight == 0.0:
        return 0.0, True

    scale = max(target_weight, current_weight)
    if scale > 0.0 and abs(target_weight - current_weight) <= deadband * scale:
        return current_weight, True
    return target_weight, False


def _extract_position_qty_and_value(pos: Any) -> tuple[float, float]:
    """Read qty and market_value from a PositionSnapshot or mapping."""
    if pos is None:
        return 0.0, 0.0
    if isinstance(pos, Mapping):
        return float(pos.get("qty", 0.0)), float(pos.get("market_value", 0.0))
    return float(getattr(pos, "qty", 0.0)), float(getattr(pos, "market_value", 0.0))


def generate_rebalance_plan(
    bars_by_symbol: Mapping[str, pd.DataFrame],
    positions: Mapping[str, Any],
    equity: float,
    config: BotConfig,
    active_trade_date: date,
) -> PortfolioDecision:
    """Compute target weights, apply deadband & cash-only cap, and produce SELL-before-BUY orders."""
    if equity <= 0.0:
        raise ValueError(f"Account equity must be positive, got {equity}.")

    strat = config.strategy
    signals = compute_target_weights(
        bars_by_symbol=bars_by_symbol,
        config=config,
        active_trade_date=active_trade_date,
    )

    current_weights: dict[str, float] = {}
    current_qtys: dict[str, float] = {}
    exec_weights: dict[str, float] = {}
    deadband_held: dict[str, bool] = {}

    for asset in config.universe:
        sym = asset.symbol
        qty, mkt_val = _extract_position_qty_and_value(positions.get(sym))
        current_qtys[sym] = qty
        w_cur = max(0.0, mkt_val / equity)
        current_weights[sym] = w_cur
        w_exec, held = apply_rebalance_deadband(
            target_weight=signals[sym].target_weight,
            current_weight=w_cur,
            deadband=strat.rebalance_deadband,
        )
        exec_weights[sym] = w_exec
        deadband_held[sym] = held

    # Ensure buys never push total portfolio exposure past max_gross_exposure (cash-only buffer)
    gross_exec = sum(exec_weights.values())
    if gross_exec > strat.max_gross_exposure:
        excess = gross_exec - strat.max_gross_exposure
        buy_deltas = {
            sym: exec_weights[sym] - current_weights[sym]
            for sym in exec_weights
            if not deadband_held[sym] and exec_weights[sym] > current_weights[sym]
        }
        total_buy_delta = sum(buy_deltas.values())
        if total_buy_delta > 0.0:
            shrink = max(0.0, (total_buy_delta - excess) / total_buy_delta)
            for sym, delta_w in buy_deltas.items():
                exec_weights[sym] = current_weights[sym] + delta_w * shrink

    orders: list[ProposedOrder] = []
    skipped_reasons: dict[str, str] = {}

    for asset in config.universe:
        sym = asset.symbol
        sig = signals[sym]
        w_cur = current_weights[sym]
        w_exec = exec_weights[sym]
        cur_qty = current_qtys[sym]
        ref_price = sig.last_close

        if deadband_held[sym]:
            skipped_reasons[sym] = "deadband_hold"
            continue

        if ref_price <= 0.0:
            skipped_reasons[sym] = "invalid_reference_price"
            continue

        if w_exec == 0.0 and cur_qty > 0.0:
            target_qty = 0.0
            delta_shares = -cur_qty
            reason = "exit_to_flat"
        else:
            target_notional = w_exec * equity
            target_qty = float(math.floor(target_notional / ref_price))
            raw_delta = target_qty - cur_qty
            # Clean whole-share delta for non-exit rebalances
            delta_shares = float(int(raw_delta))
            reason = "rebalance_buy" if delta_shares > 0 else "rebalance_trim"

        est_notional = abs(delta_shares) * ref_price
        if delta_shares == 0.0:
            skipped_reasons[sym] = "zero_share_delta"
            continue
        if est_notional < strat.min_trade_notional:
            skipped_reasons[sym] = "below_min_notional"
            continue

        side = "sell" if delta_shares < 0.0 else "buy"
        cid = build_client_order_id(
            strategy_id=config.strategy_id,
            trade_date_ny=active_trade_date,
            symbol=sym,
            side=side,
        )
        orders.append(
            ProposedOrder(
                symbol=sym,
                side=side,
                qty=abs(delta_shares),
                expected_price=ref_price,
                est_notional=est_notional,
                current_qty=cur_qty,
                target_qty=target_qty,
                current_weight=w_cur,
                target_weight=sig.target_weight,
                executed_weight=w_exec,
                client_order_id=cid,
                reason=reason,
            )
        )

    # Queue SELL / trim orders strictly before BUY orders so freed cash settles first
    orders.sort(key=lambda o: (0 if o.side == "sell" else 1, o.symbol))

    gross_target = sum(sig.target_weight for sig in signals.values())
    final_gross_exec = sum(exec_weights.values())

    return PortfolioDecision(
        trade_date_ny=active_trade_date,
        equity=equity,
        gross_target_exposure=gross_target,
        gross_exec_exposure=final_gross_exec,
        signals=signals,
        current_weights=current_weights,
        exec_weights=exec_weights,
        skipped_reasons=skipped_reasons,
        orders=orders,
    )
