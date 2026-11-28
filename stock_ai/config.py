from __future__ import annotations

import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_TICKER_RE = re.compile(r"^[\^A-Z0-9][A-Z0-9&.\-]{0,19}$")


def _load_env_file() -> None:
    path = ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env_file()


def env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def docs_dir() -> Path:
    p = Path(env("DOCS_DIR", str(ROOT / "docs")))
    p.mkdir(parents=True, exist_ok=True)
    return p


def default_exchange_suffix() -> str:
    return env("DEFAULT_EXCHANGE_SUFFIX", ".NS")


def demo_mode() -> bool:
    return env("DEMO_MODE", "0") in ("1", "true", "True")


def normalize_ticker(raw: str) -> str:
    t = raw.strip().upper()
    if not _TICKER_RE.match(t):
        raise ValueError(f"Invalid ticker '{raw}'")
    if t == "DEMO" or t.startswith("^") or "." in t or "-" in t:
        return t
    return t + default_exchange_suffix()


def symbol_of(ticker: str) -> str:
    return ticker.split(".")[0]