# ETF Swing Paper (`P3B_01` Long-Flat TSMOM)

A Python 3.14 daily ETF paper-trading bot that ports the frozen `P3B_01` Long-Flat Time-Series Momentum strategy onto a 5-ETF, 4-sector universe (`SPY`, `QQQ`, `GLD`, `DBC`, `IEF`) using Alpaca's Paper Trading API.

## Safety & Execution Guarantees

- **Paper-Only Lock**: Every broker client enforces `paper=True`, requires `ALPACA_PAPER=true`, and rejects any live trading endpoint URL.
- **Default Dry-Run**: The daily runner defaults to `--dry-run` (computes signals and prints proposed orders with zero submissions) and requires explicit `--submit-paper` to submit paper orders.
- **Zero Lookahead**: Signals are computed exclusively from split/dividend-adjusted completed daily bars strictly prior to the active trading session.
- **Idempotent Orders**: Deterministic `client_order_id` (`p3b01-<YYYY-MM-DD>-<SYMBOL>-<side>`) is verified against both Alpaca's recent orders and `state/order_ledger.json` before submission.
- **Cash-Only & Order Sequencing**: Gross exposure is capped at `0.98x` (no margin borrowing), and SELL/trim orders are queued before BUY orders.
- **Calendar Safety**: Checks Alpaca's market clock before submitting and exits cleanly on weekends, holidays, or closed sessions.

## Strategy Summary (`P3B_01`)

- **Universe & Equal-Sector Risk Budget (`25%` per sector)**:
  - `SPY` (`equities`, `12.5%`), `QQQ` (`equities`, `12.5%`)
  - `GLD` (`metals`, `25.0%`)
  - `DBC` (`commodities`, `25.0%`)
  - `IEF` (`rates`, `25.0%`)
- **Signal**: Equal-weighted average across `[20, 60, 120, 252]` trading-day lookbacks (`+1.0` if `close(t) > close(t - L)` else `0.0`, Long-Flat, `allow_short=false`).
- **Volatility Sizing**: Causal EWMA annualized daily volatility (`span=20`, `bars_per_year=252`, floor `0.05`) targeting `10%` annualized volatility.
- **Caps & Rebalance Deadband**: Single-ETF cap `<= 0.50`, gross exposure cap `<= 0.98`, relative deadband `0.10` (clean exit-to-flat when target is `0.0`), and `$100` minimum trade notional.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -e ".[dev]"
```

Configure `.env` based on `.env.example` with your Alpaca **Paper Trading** API keys (`ALPACA_PAPER=true`).

## Usage

Run offline unit tests (no network or API keys required):

```powershell
.\.venv\Scripts\pytest.exe -v
```

Run a read-only dry-run (default mode, submits zero orders):

```powershell
.\.venv\Scripts\python.exe -m etf_swing_paper.run_daily --dry-run --allow-closed-market
```

Submit paper orders during an open US equity session:

```powershell
.\.venv\Scripts\python.exe -m etf_swing_paper.run_daily --submit-paper
```

## Logs & State

- `logs/bot_events.jsonl`: Structured JSONL execution events.
- `logs/drift_report.jsonl`: Live-vs-model execution slippage (in basis points) produced by `reconcile.py`.
- `state/order_ledger.json`: Local ledger of submitted paper orders for idempotency and fill reconciliation.
