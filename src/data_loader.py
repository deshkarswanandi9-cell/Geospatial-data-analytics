"""
src/data_loader.py
CSV ingestion, schema validation, and data-quality reporting.

All anomalies are logged to data/processed/quality_report.csv as specified.
"""

import logging
import os
from pathlib import Path

import pandas as pd
import yaml

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def _cfg():
    """Load and return the master config dict."""
    root = Path(__file__).resolve().parents[1]
    with open(root / "config.yaml") as f:
        return yaml.safe_load(f)


def _resolve_path(subdir: str, filename: str) -> Path:
    """Return the first existing CSV across raw → synthetic directories."""
    cfg = _cfg()
    root = Path(__file__).resolve().parents[1]
    for folder in [cfg["paths"]["raw_data"], cfg["paths"]["synthetic_data"]]:
        p = root / folder / filename
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Cannot find '{filename}' in raw or synthetic directories. "
        "Run generate_synthetic_data.py first."
    )


# ---------------------------------------------------------------------------
# Individual loaders
# ---------------------------------------------------------------------------

def load_sales(path: Path | None = None) -> pd.DataFrame:
    """
    Load and validate sales_data.csv.

    Performs:
    - Schema check (required columns present)
    - lat/lon bounds validation (WGS84)
    - Revenue missing-value warning (> 5% triggers warning)
    - Duplicate transaction_id deduplication

    Parameters
    ----------
    path : Path, optional
        Explicit path to CSV. Auto-resolved if None.

    Returns
    -------
    pd.DataFrame
        Cleaned sales DataFrame.
    """
    cfg = _cfg()
    q_cfg = cfg["quality"]

    if path is None:
        path = _resolve_path(cfg["paths"]["raw_data"], cfg["paths"]["sales_file"])

    df = pd.read_csv(path, parse_dates=["date"])
    logger.info("Loaded %d rows from %s", len(df), path)

    anomalies = []

    # --- Required columns ---
    required = ["transaction_id", "date", "lat", "lon", "city", "region",
                "country", "revenue", "units_sold", "product_category",
                "channel", "customer_segment"]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"sales_data missing columns: {missing_cols}")

    # --- Duplicate transaction_id ---
    dupes = df.duplicated("transaction_id")
    if dupes.any():
        n = dupes.sum()
        logger.warning("Dropping %d duplicate transaction_id rows", n)
        anomalies.append({"check": "duplicate_transaction_id", "count": n,
                          "severity": "WARNING"})
        df = df[~dupes]

    # --- lat/lon bounds ---
    lat_range = q_cfg["lat_range"]
    lon_range = q_cfg["lon_range"]
    bad_lat = (df["lat"] < lat_range[0]) | (df["lat"] > lat_range[1])
    bad_lon = (df["lon"] < lon_range[0]) | (df["lon"] > lon_range[1])
    bad_coords = bad_lat | bad_lon
    if bad_coords.any():
        n = bad_coords.sum()
        logger.warning("Dropping %d rows with invalid lat/lon", n)
        anomalies.append({"check": "invalid_lat_lon", "count": n,
                          "severity": "WARNING"})
        df = df[~bad_coords]

    # --- Missing lat/lon (NaN) ---
    null_coords = df["lat"].isna() | df["lon"].isna()
    if null_coords.any():
        n = null_coords.sum()
        logger.warning("Dropping %d rows with null lat/lon", n)
        anomalies.append({"check": "null_lat_lon", "count": n,
                          "severity": "WARNING"})
        df = df[~null_coords]

    # --- Missing revenue ---
    null_rev = df["revenue"].isna()
    if null_rev.any():
        pct = null_rev.mean()
        level = "ERROR" if pct > q_cfg["max_missing_revenue_pct"] else "WARNING"
        logger.warning("Missing revenue: %.1f%% of rows (%s)", pct * 100, level)
        anomalies.append({"check": "missing_revenue",
                          "count": null_rev.sum(),
                          "pct": round(pct, 4),
                          "severity": level})
        df = df.dropna(subset=["revenue"])

    _save_quality_report(anomalies, cfg)
    logger.info("Sales data ready: %d rows after cleaning", len(df))
    return df.reset_index(drop=True)


def load_locations(path: Path | None = None) -> pd.DataFrame:
    """
    Load and validate locations.csv.

    Parameters
    ----------
    path : Path, optional
        Explicit path to CSV. Auto-resolved if None.

    Returns
    -------
    pd.DataFrame
        Cleaned locations DataFrame.
    """
    cfg = _cfg()
    if path is None:
        path = _resolve_path(cfg["paths"]["raw_data"], cfg["paths"]["locations_file"])

    df = pd.read_csv(path, parse_dates=["opened_date"])
    logger.info("Loaded %d location rows from %s", len(df), path)

    required = ["location_id", "name", "lat", "lon", "city", "region",
                "country", "type", "opened_date", "monthly_capacity", "headcount"]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"locations missing columns: {missing_cols}")

    # Drop rows missing coordinates
    null_coords = df["lat"].isna() | df["lon"].isna()
    if null_coords.any():
        logger.warning("Dropping %d location rows with null coords", null_coords.sum())
        df = df[~null_coords]

    return df.reset_index(drop=True)


def load_market_potential(path: Path | None = None) -> pd.DataFrame:
    """
    Load and validate market_potential.csv.

    Parameters
    ----------
    path : Path, optional
        Explicit path to CSV. Auto-resolved if None.

    Returns
    -------
    pd.DataFrame
        Market potential DataFrame.
    """
    cfg = _cfg()
    if path is None:
        path = _resolve_path(cfg["paths"]["raw_data"], cfg["paths"]["market_file"])

    df = pd.read_csv(path)
    logger.info("Loaded %d market rows from %s", len(df), path)

    required = ["region", "total_addressable_market", "population",
                "gdp_per_capita", "competitor_count", "market_maturity"]
    missing_cols = [c for c in required if c not in df.columns]
    if missing_cols:
        raise ValueError(f"market_potential missing columns: {missing_cols}")

    return df.reset_index(drop=True)


def load_all(
    sales_path: Path | None = None,
    locations_path: Path | None = None,
    market_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Convenience function: load and validate all three datasets.

    Returns
    -------
    tuple
        (sales_df, locations_df, market_df)
    """
    sales     = load_sales(sales_path)
    locations = load_locations(locations_path)
    market    = load_market_potential(market_path)
    return sales, locations, market


# ---------------------------------------------------------------------------
# Quality report helper
# ---------------------------------------------------------------------------

def _save_quality_report(anomalies: list[dict], cfg: dict) -> None:
    """Write anomaly records to the quality report CSV."""
    if not anomalies:
        return
    root = Path(__file__).resolve().parents[1]
    report_path = root / cfg["quality"]["quality_report_path"]
    report_path.parent.mkdir(parents=True, exist_ok=True)

    existing = []
    if report_path.exists():
        existing = pd.read_csv(report_path).to_dict("records")

    all_records = existing + anomalies
    pd.DataFrame(all_records).to_csv(report_path, index=False)
    logger.info("Quality report saved → %s", report_path)
