"""Databento access with two safety nets: a cost guard and a local cache.

Every download goes through :func:`safe_get_range`, which

1. reuses a cached ``.dbn.zst`` file in ``data/`` if the same request was made before,
2. otherwise asks Databento what the request would cost (free metadata call),
3. refuses to download if that cost is above ``MAX_COST_USD`` (default 5.0),
4. downloads to a temporary file and renames it, so a failed download is never cached,
5. appends the cost to ``data/spend_log.csv`` so total spend is easy to audit.
"""

from __future__ import annotations

import csv
import os
import re
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

import databento as db
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
DEFAULT_MAX_COST_USD = 5.0


class CostLimitExceeded(RuntimeError):
    """Raised when a request would cost more than the configured limit."""


def get_client() -> db.Historical:
    """Return a Historical client using ``DATABENTO_API_KEY`` from the environment or ``.env``."""
    load_dotenv(REPO_ROOT / ".env")
    key = os.getenv("DATABENTO_API_KEY")
    if not key or key == "your_key_here":
        raise RuntimeError("Set DATABENTO_API_KEY in .env (copy .env.example to .env).")
    return db.Historical(key)


def max_cost_usd() -> float:
    """The per-request spending limit, from ``MAX_COST_USD`` or the default."""
    load_dotenv(REPO_ROOT / ".env")
    return float(os.getenv("MAX_COST_USD", DEFAULT_MAX_COST_USD))


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "", value.replace(":", ""))


def cache_path(
    dataset: str,
    schema: str,
    symbols: str | Iterable[str],
    start: str,
    end: str,
    limit: int | None = None,
    data_dir: Path = DATA_DIR,
) -> Path:
    """File name for a request: ``<dataset>_<schema>_<symbols>_<start>_<end>[_limitN].dbn.zst``."""
    sym = symbols if isinstance(symbols, str) else "-".join(symbols)
    parts = [dataset, schema, sym, start, end] + ([f"limit{limit}"] if limit else [])
    return Path(data_dir) / ("_".join(_slug(str(p)) for p in parts) + ".dbn.zst")


def _log_spend(path: Path, cost: float, request: dict) -> None:
    log = path.parent / "spend_log.csv"
    new = not log.exists()
    with log.open("a", newline="") as fh:
        writer = csv.writer(fh)
        if new:
            writer.writerow(["utc_time", "cost_usd", "file", *request.keys()])
        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        writer.writerow([stamp, f"{cost:.4f}", path.name, *map(str, request.values())])


def total_spend(data_dir: Path = DATA_DIR) -> float:
    """Sum of the costs recorded in ``spend_log.csv`` (USD)."""
    log = Path(data_dir) / "spend_log.csv"
    if not log.exists():
        return 0.0
    with log.open() as fh:
        return sum(float(row["cost_usd"]) for row in csv.DictReader(fh))


def safe_get_range(
    client: db.Historical,
    *,
    dataset: str,
    schema: str,
    symbols: str | list[str],
    start: str,
    end: str,
    stype_in: str = "raw_symbol",
    limit: int | None = None,
    max_cost: float | None = None,
    data_dir: Path = DATA_DIR,
) -> db.DBNStore:
    """Cost-checked, cached wrapper around ``client.timeseries.get_range``."""
    path = cache_path(dataset, schema, symbols, start, end, limit, data_dir)
    if path.exists():
        print(f"cache hit: {path.name}")
        return db.DBNStore.from_file(path)

    request = dict(
        dataset=dataset,
        schema=schema,
        symbols=symbols,
        start=start,
        end=end,
        stype_in=stype_in,
        limit=limit,
    )
    cost = client.metadata.get_cost(**request)
    limit_usd = max_cost_usd() if max_cost is None else max_cost
    print(f"estimated cost: ${cost:.4f} (limit ${limit_usd:.2f}) for {path.name}")
    if cost > limit_usd:
        raise CostLimitExceeded(f"${cost:.2f} is above the ${limit_usd:.2f} limit; not downloading")

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    client.timeseries.get_range(**request, path=tmp)
    tmp.rename(path)
    _log_spend(path, cost, request)
    return db.DBNStore.from_file(path)
