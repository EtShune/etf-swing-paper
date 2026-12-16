"""Configuration loading and validation for the P3B_01 ETF paper-trading bot."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import yaml


@dataclass(frozen=True)
class UniverseAsset:
    symbol: str
    sector: str
    sector_weight: float


@dataclass(frozen=True)
class StrategyConfig:
    horizons: tuple[int, ...]
    allow_short: bool
    vol_ewma_span: int
    bars_per_year: float
    vol_floor: float
    target_annual_vol: float
    max_single_weight: float
    max_gross_exposure: float
    rebalance_deadband: float
    min_trade_notional: float
    sector_weighting: str


@dataclass(frozen=True)
class ExecutionConfig:
    order_type: str
    time_in_force: str


@dataclass(frozen=True)
class PathsConfig:
    logs_dir: Path
    state_dir: Path
    events_log: Path
    drift_report_log: Path
    order_ledger: Path


@dataclass(frozen=True)
class BotConfig:
    strategy_id: str
    timezone: str
    data_feed: str
    lookback_days: int
    paths: PathsConfig
    strategy: StrategyConfig
    execution: ExecutionConfig
    universe: tuple[UniverseAsset, ...]

    @property
    def symbols(self) -> list[str]:
        return [asset.symbol for asset in self.universe]

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone)


def default_project_root() -> Path:
    """Resolve the repository root relative to this package."""
    return Path(__file__).resolve().parents[2]


def default_config_path() -> Path:
    """Return the default path to configs/etf_universe.yaml."""
    return default_project_root() / "configs" / "etf_universe.yaml"


def compute_equal_sector_weights(
    symbol_sectors: Sequence[tuple[str, str]],
) -> dict[str, float]:
    """Compute equal-sector risk budget weights (1 / num_sectors / assets_in_sector)."""
    if not symbol_sectors:
        raise ValueError("Universe cannot be empty.")

    sector_counts = Counter(sector for _, sector in symbol_sectors)
    num_sectors = len(sector_counts)
    sector_budget = 1.0 / float(num_sectors)

    weights: dict[str, float] = {}
    for symbol, sector in symbol_sectors:
        sym = symbol.upper().strip()
        if sym in weights:
            raise ValueError(f"Duplicate symbol in universe: {sym}")
        weights[sym] = sector_budget / float(sector_counts[sector])
    return weights


def _resolve_path(raw: str | Path, root_dir: Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else (root_dir / path)


def load_config(
    config_path: str | Path | None = None,
    root_dir: str | Path | None = None,
) -> BotConfig:
    """Load and validate BotConfig from YAML."""
    cfg_path = Path(config_path) if config_path is not None else default_config_path()
    if not cfg_path.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")

    resolved_root = (
        Path(root_dir).resolve()
        if root_dir is not None
        else (cfg_path.resolve().parents[1] if cfg_path.parent.name == "configs" else default_project_root())
    )

    raw: dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}

    strategy_id = str(raw.get("strategy_id", "p3b01")).strip().lower()
    timezone = str(raw.get("timezone", "America/New_York")).strip()
    # Validate timezone availability early (ensures tzdata works on Windows)
    ZoneInfo(timezone)

    data_feed = str(raw.get("data_feed", "iex")).strip().lower()
    if data_feed not in {"iex", "sip"}:
        raise ValueError(f"Unsupported data_feed '{data_feed}'; expected 'iex' or 'sip'.")

    lookback_days = int(raw.get("lookback_days", 400))
    if lookback_days < 300:
        raise ValueError(f"lookback_days must be >= 300 to cover 252 trading days, got {lookback_days}.")

    raw_paths = raw.get("paths", {})
    paths = PathsConfig(
        logs_dir=_resolve_path(raw_paths.get("logs_dir", "logs"), resolved_root),
        state_dir=_resolve_path(raw_paths.get("state_dir", "state"), resolved_root),
        events_log=_resolve_path(raw_paths.get("events_log", "logs/bot_events.jsonl"), resolved_root),
        drift_report_log=_resolve_path(
            raw_paths.get("drift_report_log", "logs/drift_report.jsonl"),
            resolved_root,
        ),
        order_ledger=_resolve_path(
            raw_paths.get("order_ledger", "state/order_ledger.json"),
            resolved_root,
        ),
    )

    raw_strat = raw.get("strategy", {})
    horizons = tuple(int(h) for h in raw_strat.get("horizons", [20, 60, 120, 252]))
    if not horizons or any(h <= 0 for h in horizons):
        raise ValueError(f"Invalid strategy horizons: {horizons}")

    allow_short = bool(raw_strat.get("allow_short", False))
    if allow_short:
        raise ValueError("Frozen P3B_01 Long-Flat rule requires allow_short=false.")

    max_gross_exposure = float(raw_strat.get("max_gross_exposure", 0.98))
    if not (0.0 < max_gross_exposure <= 0.98):
        raise ValueError(
            f"max_gross_exposure must be in (0, 0.98] for cash-only safety, got {max_gross_exposure}."
        )

    max_single_weight = float(raw_strat.get("max_single_weight", 0.50))
    if not (0.0 < max_single_weight <= max_gross_exposure):
        raise ValueError(
            f"max_single_weight must be in (0, {max_gross_exposure}], got {max_single_weight}."
        )

    strategy = StrategyConfig(
        horizons=horizons,
        allow_short=allow_short,
        vol_ewma_span=int(raw_strat.get("vol_ewma_span", 20)),
        bars_per_year=float(raw_strat.get("bars_per_year", 252.0)),
        vol_floor=float(raw_strat.get("vol_floor", 0.05)),
        target_annual_vol=float(raw_strat.get("target_annual_vol", 0.10)),
        max_single_weight=max_single_weight,
        max_gross_exposure=max_gross_exposure,
        rebalance_deadband=float(raw_strat.get("rebalance_deadband", 0.10)),
        min_trade_notional=float(raw_strat.get("min_trade_notional", 100.0)),
        sector_weighting=str(raw_strat.get("sector_weighting", "equal_sector")).strip().lower(),
    )

    if strategy.sector_weighting != "equal_sector":
        raise ValueError(f"Frozen P3B_01 rule requires sector_weighting='equal_sector', got {strategy.sector_weighting}.")

    raw_exec = raw.get("execution", {})
    execution = ExecutionConfig(
        order_type=str(raw_exec.get("order_type", "market")).strip().lower(),
        time_in_force=str(raw_exec.get("time_in_force", "day")).strip().lower(),
    )

    raw_universe = raw.get("universe", [])
    if not raw_universe:
        raise ValueError("Config universe cannot be empty.")

    pairs: list[tuple[str, str]] = [
        (str(item["symbol"]).upper().strip(), str(item["sector"]).lower().strip())
        for item in raw_universe
    ]
    computed_weights = compute_equal_sector_weights(pairs)

    assets: list[UniverseAsset] = []
    for item in raw_universe:
        sym = str(item["symbol"]).upper().strip()
        sector = str(item["sector"]).lower().strip()
        expected_w = computed_weights[sym]
        if "sector_weight" in item and item["sector_weight"] is not None:
            configured_w = float(item["sector_weight"])
            if abs(configured_w - expected_w) > 1e-6:
                raise ValueError(
                    f"Configured sector_weight for {sym} ({configured_w}) does not match "
                    f"equal_sector weight ({expected_w})."
                )
        assets.append(UniverseAsset(symbol=sym, sector=sector, sector_weight=expected_w))

    return BotConfig(
        strategy_id=strategy_id,
        timezone=timezone,
        data_feed=data_feed,
        lookback_days=lookback_days,
        paths=paths,
        strategy=strategy,
        execution=execution,
        universe=tuple(assets),
    )
