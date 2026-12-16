# ETF Swing Paper — Standing Engineering & Safety Rules

## 1. Environment, Secrets & Paper-Only Guard
- Runtime: Windows x64, Python 3.14 inside a local `.venv`. Use `pathlib.Path` and `zoneinfo.ZoneInfo` (`America/New_York` for US equity hours, with `tzdata` installed).
- Secrets: Load `ALPACA_API_KEY`, `ALPACA_SECRET_KEY`, and `ALPACA_PAPER=true` via `python-dotenv` (`override=False`). Do not commit `.env`, hardcode keys, or print/log key values, prefixes, or lengths.
- Paper-Only Lock: Every broker client wrapper must assert `paper=True` and refuse execution if a live trading URL or `ALPACA_PAPER != true` is detected.
- Default Dry-Run: Order execution CLI must default to `--dry-run` (computes signals and prints proposed orders without submitting) and require explicit `--submit-paper` to place paper orders.

## 2. Strategy & Execution Integrity
- Frozen Signal Rules: Port `P3B_01` Long-Flat multi-horizon TSMOM (`20/60/120/252d` equal blend, `equal_sector`, `EWMA asset vol span=20`, `10%` target annualized vol, `0.10` rebalance deadband, `allow_short=false`, max gross exposure `0.98x` cash-only with no margin borrowing).
- Zero Lookahead: Compute signals strictly from completed daily bars through the prior market close (no partial intraday bars).
- Idempotent Orders: Every submitted paper order must use a deterministic `client_order_id` incorporating `(strategy_id, trade_date_ny, symbol, side)` so re-running on the same date does not submit duplicate orders.
- Calendar Safety: Check Alpaca's market clock/calendar before submitting orders; exit cleanly with a logged status on weekends or US market holidays.

## 3. Logging & Offline Testing
- Write structured JSON Lines (`.jsonl`) to `logs/` (git-ignored) recording `ts_utc`, `run_id`, `module`, `event_type`, `symbol`, and `payload` (including expected execution price vs. actual paper fill price for drift tracking).
- `pytest` unit tests must run completely offline with mocked Alpaca clients and no live network or API calls.
