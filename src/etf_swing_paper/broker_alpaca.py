"""Paper-only Alpaca broker wrapper with strict live-trading prevention."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import pandas as pd
from dotenv import load_dotenv

PAPER_API_HOST = "paper-api.alpaca.markets"


class PaperOnlyViolationError(RuntimeError):
    """Raised whenever live credentials, paper=False, or non-paper URLs are detected."""


@dataclass(frozen=True)
class AccountSnapshot:
    equity: float
    cash: float
    buying_power: float
    portfolio_value: float
    currency: str
    status: str


@dataclass(frozen=True)
class PositionSnapshot:
    symbol: str
    qty: float
    market_value: float
    avg_entry_price: float
    current_price: float
    unrealized_pl: float


@dataclass(frozen=True)
class MarketClock:
    timestamp_utc: datetime
    timestamp_ny: datetime
    is_open: bool
    next_open_ny: datetime
    next_close_ny: datetime


@dataclass(frozen=True)
class OrderRecord:
    id: str
    client_order_id: str
    symbol: str
    side: str
    qty: float | None
    notional: float | None
    status: str
    filled_qty: float
    filled_avg_price: float | None
    submitted_at: datetime | None
    filled_at: datetime | None


def validate_paper_only(
    paper_env: str | None,
    paper_flag: bool = True,
    base_urls: Sequence[str | None] = (),
) -> None:
    """Enforce paper-only execution; fail immediately on any live trading indicator."""
    if paper_flag is not True:
        raise PaperOnlyViolationError("Paper-only lock violation: paper=True is strictly required.")

    if paper_env is None or paper_env.strip().lower() != "true":
        raise PaperOnlyViolationError(
            "Paper-only lock violation: ALPACA_PAPER must be explicitly set to 'true'."
        )

    for raw_url in base_urls:
        if raw_url is None or not str(raw_url).strip():
            continue
        parsed = urlparse(str(raw_url).strip())
        host = (parsed.hostname or "").lower()
        if parsed.scheme.lower() != "https" or host != PAPER_API_HOST:
            raise PaperOnlyViolationError(
                f"Paper-only lock violation: non-paper endpoint URL rejected (host='{host or 'invalid'}')."
            )


def _to_float_or_none(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _to_utc_datetime(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
    dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def _extract_enum_str(value: Any) -> str:
    if value is None:
        return ""
    if hasattr(value, "value"):
        return str(value.value).lower()
    return str(value).lower()


def _order_to_record(order: Any) -> OrderRecord:
    return OrderRecord(
        id=str(getattr(order, "id", "")),
        client_order_id=str(getattr(order, "client_order_id", "") or ""),
        symbol=str(getattr(order, "symbol", "")).upper(),
        side=_extract_enum_str(getattr(order, "side", "")),
        qty=_to_float_or_none(getattr(order, "qty", None)),
        notional=_to_float_or_none(getattr(order, "notional", None)),
        status=_extract_enum_str(getattr(order, "status", "")),
        filled_qty=float(getattr(order, "filled_qty", 0.0) or 0.0),
        filled_avg_price=_to_float_or_none(getattr(order, "filled_avg_price", None)),
        submitted_at=_to_utc_datetime(getattr(order, "submitted_at", None)),
        filled_at=_to_utc_datetime(getattr(order, "filled_at", None)),
    )


class AlpacaPaperBroker:
    """Alpaca Paper Trading & Market Data client wrapper with paper-only assertions."""

    def __init__(
        self,
        *,
        data_feed: str = "iex",
        timezone_name: str = "America/New_York",
        paper: bool = True,
        url_override: str | None = None,
        env_path: str | Path | None = None,
        load_env: bool = True,
        trading_client: Any | None = None,
        data_client: Any | None = None,
    ) -> None:
        if load_env:
            load_dotenv(dotenv_path=env_path, override=False)

        paper_env = os.environ.get("ALPACA_PAPER")
        env_base_url = os.environ.get("ALPACA_BASE_URL")
        apca_base_url = os.environ.get("APCA_API_BASE_URL")

        validate_paper_only(
            paper_env=paper_env,
            paper_flag=paper,
            base_urls=(url_override, env_base_url, apca_base_url),
        )

        self.data_feed = data_feed.strip().lower()
        if self.data_feed not in {"iex", "sip"}:
            raise ValueError(f"Unsupported data_feed '{self.data_feed}'; expected 'iex' or 'sip'.")

        self.timezone_name = timezone_name
        self.tz = ZoneInfo(timezone_name)
        self._paper = True

        if trading_client is not None:
            self._assert_client_is_paper(trading_client)
            self._trading_client = trading_client
        else:
            api_key = os.environ.get("ALPACA_API_KEY", "").strip()
            secret_key = os.environ.get("ALPACA_SECRET_KEY", "").strip()
            if not api_key or not secret_key:
                raise ValueError(
                    "Missing Alpaca paper credentials in environment (ALPACA_API_KEY / ALPACA_SECRET_KEY)."
                )
            from alpaca.trading.client import TradingClient

            kwargs: dict[str, Any] = {
                "api_key": api_key,
                "secret_key": secret_key,
                "paper": True,
            }
            if url_override:
                kwargs["url_override"] = url_override
            self._trading_client = TradingClient(**kwargs)
            self._assert_client_is_paper(self._trading_client)

        if data_client is not None:
            self._data_client = data_client
        else:
            api_key = os.environ.get("ALPACA_API_KEY", "").strip()
            secret_key = os.environ.get("ALPACA_SECRET_KEY", "").strip()
            if not api_key or not secret_key:
                raise ValueError(
                    "Missing Alpaca paper credentials in environment (ALPACA_API_KEY / ALPACA_SECRET_KEY)."
                )
            from alpaca.data.historical import StockHistoricalDataClient

            self._data_client = StockHistoricalDataClient(
                api_key=api_key,
                secret_key=secret_key,
            )

    @staticmethod
    def _assert_client_is_paper(client: Any) -> None:
        base_url = getattr(client, "_base_url", None)
        if isinstance(base_url, str) and base_url.strip():
            parsed = urlparse(base_url.strip())
            if (parsed.hostname or "").lower() != PAPER_API_HOST:
                raise PaperOnlyViolationError(
                    f"Paper-only lock violation: TradingClient base URL is not paper ({parsed.hostname})."
                )
        sandbox_attr = getattr(client, "_sandbox", None)
        if sandbox_attr is False:
            raise PaperOnlyViolationError("Paper-only lock violation: TradingClient is not in paper mode.")

    def get_account_snapshot(self) -> AccountSnapshot:
        """Fetch current paper account equity, cash, and buying power."""
        acct = self._trading_client.get_account()
        return AccountSnapshot(
            equity=float(getattr(acct, "equity", 0.0)),
            cash=float(getattr(acct, "cash", 0.0)),
            buying_power=float(getattr(acct, "buying_power", 0.0)),
            portfolio_value=float(getattr(acct, "portfolio_value", getattr(acct, "equity", 0.0))),
            currency=str(getattr(acct, "currency", "USD")),
            status=_extract_enum_str(getattr(acct, "status", "active")),
        )

    def get_open_positions(self) -> dict[str, PositionSnapshot]:
        """Fetch open paper positions keyed by uppercase symbol."""
        raw_positions = self._trading_client.get_all_positions()
        positions: dict[str, PositionSnapshot] = {}
        for pos in raw_positions:
            sym = str(getattr(pos, "symbol", "")).upper()
            positions[sym] = PositionSnapshot(
                symbol=sym,
                qty=float(getattr(pos, "qty", 0.0)),
                market_value=float(getattr(pos, "market_value", 0.0)),
                avg_entry_price=float(getattr(pos, "avg_entry_price", 0.0)),
                current_price=float(getattr(pos, "current_price", 0.0)),
                unrealized_pl=float(getattr(pos, "unrealized_pl", 0.0)),
            )
        return positions

    def get_market_clock(self) -> MarketClock:
        """Fetch Alpaca's market clock converted to America/New_York."""
        clock = self._trading_client.get_clock()
        ts_utc = _to_utc_datetime(getattr(clock, "timestamp"))
        next_open_utc = _to_utc_datetime(getattr(clock, "next_open"))
        next_close_utc = _to_utc_datetime(getattr(clock, "next_close"))
        assert ts_utc is not None and next_open_utc is not None and next_close_utc is not None

        return MarketClock(
            timestamp_utc=ts_utc,
            timestamp_ny=ts_utc.astimezone(self.tz),
            is_open=bool(getattr(clock, "is_open", False)),
            next_open_ny=next_open_utc.astimezone(self.tz),
            next_close_ny=next_close_utc.astimezone(self.tz),
        )

    def get_daily_bars(
        self,
        symbols: Sequence[str],
        lookback_days: int = 400,
        end_utc: datetime | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Fetch split/dividend-adjusted daily OHLCV bars for symbols."""
        from alpaca.data.enums import Adjustment, DataFeed
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame

        sym_list = [s.upper().strip() for s in symbols]
        resolved_end = end_utc or datetime.now(timezone.utc)
        start_utc = resolved_end - timedelta(days=int(lookback_days))
        feed_enum = DataFeed.IEX if self.data_feed == "iex" else DataFeed.SIP

        req = StockBarsRequest(
            symbol_or_symbols=sym_list,
            timeframe=TimeFrame.Day,
            start=start_utc,
            end=resolved_end,
            adjustment=Adjustment.ALL,
            feed=feed_enum,
        )
        barset = self._data_client.get_stock_bars(req)

        result: dict[str, pd.DataFrame] = {}
        df = getattr(barset, "df", None)
        if isinstance(df, pd.DataFrame) and not df.empty:
            reset = df.reset_index()
            if "symbol" in reset.columns and "timestamp" in reset.columns:
                for sym in sym_list:
                    sub = reset.loc[reset["symbol"] == sym].copy()
                    if sub.empty:
                        result[sym] = pd.DataFrame(columns=["timestamp", "session_date", "open", "high", "low", "close", "volume"])
                        continue
                    sub["timestamp"] = pd.to_datetime(sub["timestamp"], utc=True)
                    sub["session_date"] = sub["timestamp"].dt.tz_convert(self.tz).dt.date
                    sub = sub.sort_values("session_date").reset_index(drop=True)
                    result[sym] = sub
                return result

        # Fallback for mock objects exposing .data dict[symbol -> list[Bar]]
        raw_data = getattr(barset, "data", {}) or {}
        for sym in sym_list:
            rows = []
            for bar in raw_data.get(sym, []):
                ts = _to_utc_datetime(getattr(bar, "timestamp"))
                rows.append(
                    {
                        "symbol": sym,
                        "timestamp": ts,
                        "session_date": ts.astimezone(self.tz).date() if ts else None,
                        "open": float(getattr(bar, "open", 0.0)),
                        "high": float(getattr(bar, "high", 0.0)),
                        "low": float(getattr(bar, "low", 0.0)),
                        "close": float(getattr(bar, "close", 0.0)),
                        "volume": float(getattr(bar, "volume", 0.0)),
                    }
                )
            sub_df = pd.DataFrame(rows)
            if not sub_df.empty:
                sub_df = sub_df.sort_values("session_date").reset_index(drop=True)
            result[sym] = sub_df
        return result

    def get_recent_orders(self, trade_date: date | str) -> list[OrderRecord]:
        """Fetch paper orders from Alpaca starting one day prior to trade_date."""
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        parsed_date = date.fromisoformat(trade_date) if isinstance(trade_date, str) else trade_date
        after_ny = datetime.combine(parsed_date - timedelta(days=1), time.min, tzinfo=self.tz)
        after_utc = after_ny.astimezone(timezone.utc)

        req = GetOrdersRequest(
            status=QueryOrderStatus.ALL,
            after=after_utc,
            limit=500,
        )
        raw_orders = self._trading_client.get_orders(filter=req)
        return [_order_to_record(order) for order in raw_orders]

    def submit_paper_order(
        self,
        symbol: str,
        notional_or_qty: float,
        side: str,
        client_order_id: str,
        order_type: str = "market",
        tif: str = "day",
        *,
        use_notional: bool = False,
        limit_price: float | None = None,
    ) -> OrderRecord:
        """Submit a paper order after re-verifying paper-only invariants."""
        assert self._paper is True, "Paper-only lock invariant failed."
        self._assert_client_is_paper(self._trading_client)

        if notional_or_qty <= 0.0:
            raise ValueError(f"Order size must be positive, got {notional_or_qty}.")
        if not client_order_id or not client_order_id.strip():
            raise ValueError("client_order_id is required for idempotent order submission.")

        side_norm = side.strip().lower()
        if side_norm not in {"buy", "sell"}:
            raise ValueError(f"Invalid order side '{side}'; expected 'buy' or 'sell'.")

        order_type_norm = order_type.strip().lower()
        tif_norm = tif.strip().lower()

        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import LimitOrderRequest, MarketOrderRequest

        order_side = OrderSide.BUY if side_norm == "buy" else OrderSide.SELL
        tif_map = {
            "day": TimeInForce.DAY,
            "gtc": TimeInForce.GTC,
            "ioc": TimeInForce.IOC,
            "opg": TimeInForce.OPG,
            "cls": TimeInForce.CLS,
        }
        if tif_norm not in tif_map:
            raise ValueError(f"Unsupported time_in_force '{tif}'.")
        tif_enum = tif_map[tif_norm]

        common: dict[str, Any] = {
            "symbol": symbol.upper().strip(),
            "side": order_side,
            "time_in_force": tif_enum,
            "client_order_id": client_order_id.strip(),
        }
        if use_notional:
            common["notional"] = round(float(notional_or_qty), 2)
        else:
            common["qty"] = float(notional_or_qty)

        if order_type_norm == "market":
            order_req: Any = MarketOrderRequest(**common)
        elif order_type_norm == "limit":
            if limit_price is None or limit_price <= 0.0:
                raise ValueError("limit_price must be positive for limit orders.")
            order_req = LimitOrderRequest(**common, limit_price=float(limit_price))
        else:
            raise ValueError(f"Unsupported order_type '{order_type}'.")

        submitted = self._trading_client.submit_order(order_data=order_req)
        return _order_to_record(submitted)
