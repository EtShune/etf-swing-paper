"""Daily runner CLI for the frozen P3B_01 ETF paper-trading bot."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

from etf_swing_paper.broker_alpaca import AlpacaPaperBroker, MarketClock, OrderRecord
from etf_swing_paper.config import BotConfig, load_config
from etf_swing_paper.logging_utils import JsonlLogger, generate_run_id
from etf_swing_paper.reconcile import (
    DriftRecord,
    load_order_ledger,
    reconcile_fills,
    record_submitted_order,
)
from etf_swing_paper.strategy import PortfolioDecision, ProposedOrder, generate_rebalance_plan


@dataclass(frozen=True)
class DailyRunResult:
    run_id: str
    status: str
    dry_run: bool
    trade_date_ny: date | None
    clock: MarketClock
    decision: PortfolioDecision | None
    submitted_orders: list[OrderRecord]
    blocked_duplicates: list[ProposedOrder]
    reconciled_fills: list[DriftRecord]


def determine_active_trade_date(clock: MarketClock) -> date:
    """Return the active trading date in NY time for zero-lookahead bar filtering."""
    return clock.timestamp_ny.date() if clock.is_open else clock.next_open_ny.date()


def run_daily_pipeline(
    config: BotConfig,
    broker: Any,
    *,
    dry_run: bool = True,
    allow_closed_market: bool = False,
    run_id: str | None = None,
) -> DailyRunResult:
    """Execute one daily P3B_01 cycle: reconcile -> clock check -> signals -> idempotent orders."""
    resolved_run_id = run_id or generate_run_id()
    logger = JsonlLogger(config.paths.events_log, run_id=resolved_run_id)

    logger.log(
        module="run_daily",
        event_type="run_started",
        payload={
            "strategy_id": config.strategy_id,
            "dry_run": dry_run,
            "allow_closed_market": allow_closed_market,
            "data_feed": config.data_feed,
            "symbols": config.symbols,
        },
    )

    reconciled = reconcile_fills(
        broker=broker,
        ledger_path=config.paths.order_ledger,
        drift_log_path=config.paths.drift_report_log,
        run_id=resolved_run_id,
    )

    clock: MarketClock = broker.get_market_clock()
    active_trade_date = determine_active_trade_date(clock)
    logger.log(
        module="run_daily",
        event_type="market_clock",
        payload={
            "is_open": clock.is_open,
            "timestamp_ny": clock.timestamp_ny.isoformat(),
            "next_open_ny": clock.next_open_ny.isoformat(),
            "next_close_ny": clock.next_close_ny.isoformat(),
            "active_trade_date_ny": active_trade_date.isoformat(),
        },
    )

    # Calendar safety: never submit orders on closed markets / weekends / US holidays
    if not clock.is_open:
        if not dry_run:
            logger.log(
                module="run_daily",
                event_type="market_closed_skip",
                payload={
                    "reason": "submit_blocked_market_closed",
                    "next_open_ny": clock.next_open_ny.isoformat(),
                },
            )
            return DailyRunResult(
                run_id=resolved_run_id,
                status="skipped_market_closed",
                dry_run=dry_run,
                trade_date_ny=active_trade_date,
                clock=clock,
                decision=None,
                submitted_orders=[],
                blocked_duplicates=[],
                reconciled_fills=reconciled,
            )
        if not allow_closed_market:
            logger.log(
                module="run_daily",
                event_type="market_closed_skip",
                payload={
                    "reason": "dry_run_market_closed",
                    "hint": "Pass --allow-closed-market for after-hours dry-run inspection.",
                    "next_open_ny": clock.next_open_ny.isoformat(),
                },
            )
            return DailyRunResult(
                run_id=resolved_run_id,
                status="skipped_market_closed",
                dry_run=dry_run,
                trade_date_ny=active_trade_date,
                clock=clock,
                decision=None,
                submitted_orders=[],
                blocked_duplicates=[],
                reconciled_fills=reconciled,
            )

    account = broker.get_account_snapshot()
    positions = broker.get_open_positions()
    logger.log(
        module="run_daily",
        event_type="account_snapshot",
        payload={
            "equity": account.equity,
            "cash": account.cash,
            "buying_power": account.buying_power,
            "portfolio_value": account.portfolio_value,
            "open_position_count": len(positions),
        },
    )

    bars_by_symbol = broker.get_daily_bars(
        symbols=config.symbols,
        lookback_days=config.lookback_days,
    )

    decision = generate_rebalance_plan(
        bars_by_symbol=bars_by_symbol,
        positions=positions,
        equity=account.equity,
        config=config,
        active_trade_date=active_trade_date,
    )

    for sym, sig in decision.signals.items():
        logger.log(
            module="strategy",
            event_type="signal_computed",
            symbol=sym,
            payload={
                "sector": sig.sector,
                "sector_weight": sig.sector_weight,
                "last_bar_date": sig.last_bar_date.isoformat(),
                "last_close": round(sig.last_close, 4),
                "horizon_signals": sig.horizon_signals,
                "blended_signal": sig.blended_signal,
                "annualized_vol": round(sig.annualized_vol, 6),
                "raw_weight": round(sig.raw_weight, 6),
                "capped_weight": round(sig.capped_weight, 6),
                "target_weight": round(sig.target_weight, 6),
                "current_weight": round(decision.current_weights.get(sym, 0.0), 6),
                "exec_weight": round(decision.exec_weights.get(sym, 0.0), 6),
                "skipped_reason": decision.skipped_reasons.get(sym),
            },
        )

    recent_orders = broker.get_recent_orders(active_trade_date)
    local_ledger = load_order_ledger(config.paths.order_ledger)
    existing_cids: set[str] = {
        o.client_order_id for o in recent_orders if getattr(o, "client_order_id", "")
    } | set(local_ledger.keys())

    submitted_orders: list[OrderRecord] = []
    blocked_duplicates: list[ProposedOrder] = []

    for order in decision.orders:
        if order.client_order_id in existing_cids:
            blocked_duplicates.append(order)
            logger.log(
                module="run_daily",
                event_type="duplicate_order_blocked",
                symbol=order.symbol,
                payload={
                    "client_order_id": order.client_order_id,
                    "side": order.side,
                    "qty": order.qty,
                    "expected_price": order.expected_price,
                },
            )
            continue

        if dry_run:
            logger.log(
                module="run_daily",
                event_type="order_proposed_dry_run",
                symbol=order.symbol,
                payload={
                    "client_order_id": order.client_order_id,
                    "side": order.side,
                    "qty": order.qty,
                    "expected_price": round(order.expected_price, 4),
                    "est_notional": round(order.est_notional, 2),
                    "reason": order.reason,
                },
            )
            continue

        record = broker.submit_paper_order(
            symbol=order.symbol,
            notional_or_qty=order.qty,
            side=order.side,
            client_order_id=order.client_order_id,
            order_type=config.execution.order_type,
            tif=config.execution.time_in_force,
        )
        record_submitted_order(
            config.paths.order_ledger,
            client_order_id=order.client_order_id,
            broker_order_id=record.id,
            trade_date_ny=active_trade_date,
            symbol=order.symbol,
            side=order.side,
            qty=order.qty,
            expected_price=order.expected_price,
        )
        existing_cids.add(order.client_order_id)
        submitted_orders.append(record)
        logger.log(
            module="run_daily",
            event_type="order_submitted_paper",
            symbol=order.symbol,
            payload={
                "broker_order_id": record.id,
                "client_order_id": order.client_order_id,
                "side": order.side,
                "qty": order.qty,
                "expected_price": round(order.expected_price, 4),
                "est_notional": round(order.est_notional, 2),
                "status": record.status,
                "reason": order.reason,
            },
        )

    status = "dry_run_complete" if dry_run else "paper_submit_complete"
    logger.log(
        module="run_daily",
        event_type="run_completed",
        payload={
            "status": status,
            "trade_date_ny": active_trade_date.isoformat(),
            "gross_target_exposure": round(decision.gross_target_exposure, 6),
            "gross_exec_exposure": round(decision.gross_exec_exposure, 6),
            "proposed_order_count": len(decision.orders),
            "submitted_order_count": len(submitted_orders),
            "blocked_duplicate_count": len(blocked_duplicates),
            "reconciled_fill_count": len(reconciled),
        },
    )

    return DailyRunResult(
        run_id=resolved_run_id,
        status=status,
        dry_run=dry_run,
        trade_date_ny=active_trade_date,
        clock=clock,
        decision=decision,
        submitted_orders=submitted_orders,
        blocked_duplicates=blocked_duplicates,
        reconciled_fills=reconciled,
    )


def format_run_summary(result: DailyRunResult) -> str:
    """Format a concise human-readable summary of signals, weights, and orders."""
    lines = [
        f"Run ID: {result.run_id} | Mode: {'DRY-RUN' if result.dry_run else 'SUBMIT-PAPER'} | Status: {result.status}",
        f"Clock NY: {result.clock.timestamp_ny.strftime('%Y-%m-%d %H:%M:%S %Z')} | Market Open: {result.clock.is_open} | Active Trade Date: {result.trade_date_ny}",
    ]

    if result.reconciled_fills:
        lines.append(f"Reconciled prior fills: {len(result.reconciled_fills)}")

    if result.decision is None:
        lines.append(f"Submitted paper orders: {len(result.submitted_orders)}")
        return "\n".join(lines)

    dec = result.decision
    lines.append(
        f"Account Equity: ${dec.equity:,.2f} | Gross Target Exposure: {dec.gross_target_exposure:.2%} | Gross Exec Exposure: {dec.gross_exec_exposure:.2%}"
    )
    lines.append("")
    lines.append(
        f"{'Symbol':<6} {'Sector':<12} {'SecWt':>6} {'BarDate':<10} {'Close':>9} {'Signal':>6} {'AnnVol':>7} {'CurWt':>7} {'TgtWt':>7} {'ExecWt':>7}"
    )
    lines.append("-" * 86)
    for sym, sig in dec.signals.items():
        cur_w = dec.current_weights.get(sym, 0.0)
        exec_w = dec.exec_weights.get(sym, 0.0)
        lines.append(
            f"{sym:<6} {sig.sector:<12} {sig.sector_weight:>6.1%} {sig.last_bar_date.isoformat():<10} "
            f"{sig.last_close:>9.2f} {sig.blended_signal:>6.2f} {sig.annualized_vol:>7.2%} "
            f"{cur_w:>7.2%} {sig.target_weight:>7.2%} {exec_w:>7.2%}"
        )

    lines.append("")
    if dec.orders:
        lines.append("Proposed Orders (SELL before BUY):")
        for order in dec.orders:
            lines.append(
                f"  {order.side.upper():<4} {order.qty:>8.2f} {order.symbol:<5} "
                f"@ ~${order.expected_price:.2f} (${order.est_notional:,.2f}) "
                f"cid={order.client_order_id} [{order.reason}]"
            )
    else:
        lines.append("Proposed Orders: none")

    if result.blocked_duplicates:
        lines.append(f"Duplicate orders blocked: {len(result.blocked_duplicates)}")

    lines.append(
        f"Submitted paper orders: {len(result.submitted_orders)}"
        + (" (DRY-RUN: zero orders submitted)" if result.dry_run else "")
    )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the frozen P3B_01 Long-Flat ETF paper-trading bot.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute signals and print proposed orders without submitting (default).",
    )
    mode.add_argument(
        "--submit-paper",
        action="store_true",
        help="Explicitly submit paper orders to Alpaca Paper Trading when market is open.",
    )
    parser.add_argument(
        "--allow-closed-market",
        action="store_true",
        help="Allow read-only --dry-run inspection when the US equity market is closed.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Optional path to etf_universe.yaml.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    dry_run = not bool(args.submit_paper)
    config = load_config(config_path=args.config)
    broker = AlpacaPaperBroker(
        data_feed=config.data_feed,
        timezone_name=config.timezone,
        paper=True,
    )
    result = run_daily_pipeline(
        config=config,
        broker=broker,
        dry_run=dry_run,
        allow_closed_market=bool(args.allow_closed_market),
    )
    print(format_run_summary(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
