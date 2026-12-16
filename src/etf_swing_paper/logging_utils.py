"""Structured JSON Lines (.jsonl) logging with automatic secret redaction."""

from __future__ import annotations

import json
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

_SENSITIVE_KEY_TOKENS = (
    "api_key",
    "secret_key",
    "secret",
    "password",
    "token",
    "authorization",
    "credential",
)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def generate_run_id() -> str:
    """Create a unique, sortable run identifier."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{uuid.uuid4().hex[:8]}"


def _is_sensitive_key(key: str) -> bool:
    lowered = key.lower()
    return any(tok in lowered for tok in _SENSITIVE_KEY_TOKENS)


def sanitize_value(value: Any) -> Any:
    """Convert values to JSON-safe primitives and redact any secret-like fields."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if _is_sensitive_key(key_str):
                sanitized[key_str] = "[REDACTED]"
            else:
                sanitized[key_str] = sanitize_value(v)
        return sanitized
    if isinstance(value, (list, tuple, set)):
        return [sanitize_value(item) for item in value]
    # Handle numpy/pandas scalar types gracefully without importing them directly
    if hasattr(value, "item") and callable(value.item):
        try:
            return sanitize_value(value.item())
        except Exception:
            pass
    return str(value)


class JsonlLogger:
    """Append-only structured JSON Lines event logger."""

    def __init__(self, log_path: str | Path, run_id: str | None = None) -> None:
        self.log_path = Path(log_path)
        self.run_id = run_id or generate_run_id()

    def log(
        self,
        module: str,
        event_type: str,
        payload: dict[str, Any],
        symbol: str | None = None,
    ) -> dict[str, Any]:
        """Append one structured JSONL event record and return the written record."""
        record = {
            "ts_utc": utc_now_iso(),
            "run_id": self.run_id,
            "module": module,
            "event_type": event_type,
            "symbol": symbol,
            "payload": sanitize_value(payload),
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, sort_keys=False) + "\n")
        return record
