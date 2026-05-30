"""
src/preprocessor.py
Cleans, merges, and enriches the three input DataFrames into a single
analysis-ready dataset.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.spatial import cKDTree

logger = logging.getLogger(__name__)


def _cfg():
    root = Path(__file__).resolve().parents[1]
    with open(root / "config.yaml") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def preprocess(
    sales: pd.DataFrame,
    locations: pd.DataFrame,
    market: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Clean and enrich all three datasets.

    Steps
    -----
    1. Normalise column dtypes
    2. Merge market potential onto sales by region
    3. Compute nearest-location distance for every sales record
    4. Compute region-level aggregates used downstream by the analyzer

    Parameters
    ----------
    sales : pd.DataFrame
    locations : pd.DataFrame
    market : pd.DataFrame

    Returns
    -------
    tuple
        (sales_enriched, locations_enriched, region_summary)
    """
    sales     = _clean_sales(sales)
    locations = _clean_locations(locations)
    market    = _clean_market(market)

    sales     = _attach_market(sales, market)
    sales     = _attach_nearest_location(sales, locations)
    region_df = _build_region_summary(sales, market, locations)

    logger.info("Preprocessing complete. %d sales, %d locations, %d regions.",
                len(sales), len(locations), len(region_df))
    return sales, locations, region_df


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _clean_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise dtypes and add helper columns to sales data."""
    df = df.copy()
    df["date"]     = pd.to_datetime(df["date"], errors="coerce")
    df["revenue"]  = pd.to_numeric(df["revenue"], errors="coerce").fillna(0.0)
    df["units_sold"] = pd.to_numeric(df["units_sold"], errors="coerce").fillna(0).astype(int)
    df["lat"]      = df["lat"].astype(float)
    df["lon"]      = df["lon"].astype(float)
    df["year_month"] = df["date"].dt.to_period("M")
    df["region"]   = df["region"].str.strip()
    df["country"]  = df["country"].str.strip().str.upper()
    return df


def _clean_locations(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise dtypes for locations data."""
    df = df.copy()
    df["opened_date"]     = pd.to_datetime(df["opened_date"], errors="coerce")
    df["monthly_capacity"] = pd.to_numeric(df["monthly_capacity"], errors="coerce").fillna(0)
    df["headcount"]       = pd.to_numeric(df["headcount"], errors="coerce").fillna(0).astype(int)
    df["lat"] = df["lat"].astype(float)
    df["lon"] = df["lon"].astype(float)
    df["region"] = df["region"].str.strip()
    return df


def _clean_market(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise dtypes for market potential data."""
    df = df.copy()
    df["region"] = df["region"].str.strip()
    df["total_addressable_market"] = pd.to_numeric(
        df["total_addressable_market"], errors="coerce").fillna(0)
    df["competitor_count"] = pd.to_numeric(
        df["competitor_count"], errors="coerce").fillna(0).astype(int)
    return df


def _attach_market(sales: pd.DataFrame, market: pd.DataFrame) -> pd.DataFrame:
    """Left-join market potential columns onto sales records by region."""
    mkt_cols = ["region", "total_addressable_market", "population",
                "gdp_per_capita", "competitor_count", "market_maturity"]
    available = [c for c in mkt_cols if c in market.columns]
    merged = sales.merge(market[available], on="region", how="left")
    logger.info("Attached market data: %d/%d rows matched",
                merged["total_addressable_market"].notna().sum(), len(merged))
    return merged


def _attach_nearest_location(
    sales: pd.DataFrame, locations: pd.DataFrame
) -> pd.DataFrame:
    """
    For every sales record compute distance (km) to nearest business location
    using a k-d tree on radians (haversine approximation).
    """
    if locations.empty:
        sales["nearest_loc_km"] = np.nan
        sales["nearest_loc_name"] = ""
        return sales

    R = 6371.0  # Earth radius km
    loc_rad = np.radians(locations[["lat", "lon"]].values)
    tree    = cKDTree(loc_rad)

    sale_rad = np.radians(sales[["lat", "lon"]].values)
    dists, idxs = tree.query(sale_rad, k=1)

    # Convert radian chord distance to km (small-angle haversine approximation)
    sales = sales.copy()
    sales["nearest_loc_km"]   = dists * R
    sales["nearest_loc_name"] = locations["name"].iloc[idxs].values
    return sales


def _build_region_summary(
    sales: pd.DataFrame,
    market: pd.DataFrame,
    locations: pd.DataFrame,
) -> pd.DataFrame:
    """
    Aggregate sales to region level and merge with market potential.

    Computes per-region:
    - total_revenue, transaction_count, avg_revenue
    - revenue per last 12 months
    - monthly revenue time-series (list) for trend fitting
    - mean_nearest_loc_km (for accessibility scoring)
    """
    # Last-12-month window
    if not sales["date"].isna().all():
        cutoff = sales["date"].max() - pd.DateOffset(months=12)
        recent = sales[sales["date"] >= cutoff]
    else:
        recent = sales

    grp = sales.groupby("region", as_index=False).agg(
        total_revenue     =("revenue",           "sum"),
        transaction_count =("transaction_id",    "count"),
        avg_revenue       =("revenue",            "mean"),
        mean_lat          =("lat",                "mean"),
        mean_lon          =("lon",                "mean"),
        mean_nearest_km   =("nearest_loc_km",     "mean"),
        country           =("country",            "first"),
    )

    recent_grp = recent.groupby("region", as_index=False).agg(
        revenue_12m       =("revenue",          "sum"),
        txn_count_12m     =("transaction_id",   "count"),
    )
    grp = grp.merge(recent_grp, on="region", how="left")

    # Monthly revenue series per region (for trend fitting in analyzer)
    monthly = (
        sales.groupby(["region", "year_month"])["revenue"]
        .sum()
        .reset_index()
        .rename(columns={"revenue": "monthly_revenue"})
    )
    monthly["year_month_str"] = monthly["year_month"].astype(str)
    monthly_dict = (
        monthly.groupby("region")[["year_month_str", "monthly_revenue"]]
        .apply(lambda x: x.set_index("year_month_str")["monthly_revenue"].to_dict())
        .to_dict()
    )
    grp["monthly_revenue_series"] = grp["region"].map(monthly_dict)

    # Merge market potential
    grp = grp.merge(market, on="region", how="left")

    # Locations per region
    loc_counts = locations.groupby("region").size().rename("existing_location_count")
    grp = grp.merge(loc_counts, on="region", how="left")
    grp["existing_location_count"] = grp["existing_location_count"].fillna(0).astype(int)

    logger.info("Region summary built: %d regions", len(grp))
    return grp.reset_index(drop=True)
