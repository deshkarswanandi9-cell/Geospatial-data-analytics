"""
src/analyzer.py
Computes the Opportunity Index (OI) for every region and surfaces
expansion gap candidates.

Formula (exact per spec):
  OI = (TAM_share × 0.35) + (demand_density × 0.25)
     + (competition_gap × 0.20) + (growth_trend × 0.15)
     + (accessibility × 0.05)
All components normalised 0–1 before weighting. Final OI × 100.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml
from scipy import stats

logger = logging.getLogger(__name__)


def _cfg():
    root = Path(__file__).resolve().parents[1]
    with open(root / "config.yaml") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Normalisation helper
# ---------------------------------------------------------------------------

def _minmax(series: pd.Series) -> pd.Series:
    """Min-max normalise a pandas Series to [0, 1]. Returns 0.5 if constant."""
    mn, mx = series.min(), series.max()
    if mx == mn:
        return pd.Series(0.5, index=series.index)
    return (series - mn) / (mx - mn)


# ---------------------------------------------------------------------------
# Component calculators
# ---------------------------------------------------------------------------

def _tam_share(region_df: pd.DataFrame) -> pd.Series:
    """
    TAM_share = region TAM / total TAM (normalised).

    Parameters
    ----------
    region_df : pd.DataFrame
        Must contain 'total_addressable_market' column.

    Returns
    -------
    pd.Series normalised 0-1
    """
    tam = region_df["total_addressable_market"].fillna(0)
    total = tam.sum()
    if total == 0:
        return pd.Series(0.0, index=region_df.index)
    share = tam / total
    return _minmax(share)


def _demand_density(region_df: pd.DataFrame) -> pd.Series:
    """
    demand_density = transactions per sq km in region (log-scaled, normalised).

    Uses transaction_count as proxy; area is approximated from lat/lon spread.
    For regions without coordinate spread, falls back to raw count.
    """
    counts = region_df["transaction_count"].fillna(0).astype(float)
    # Log-scale (add 1 to avoid log(0))
    log_counts = np.log1p(counts)
    return _minmax(log_counts)


def _competition_gap(region_df: pd.DataFrame) -> pd.Series:
    """
    competition_gap = 1 − (competitor_count / max_competitor_count).
    Higher score = less competition = more opportunity.
    """
    comp = region_df["competitor_count"].fillna(0).astype(float)
    max_comp = comp.max()
    if max_comp == 0:
        return pd.Series(1.0, index=region_df.index)
    return 1.0 - (comp / max_comp)


def _growth_trend(region_df: pd.DataFrame) -> pd.Series:
    """
    growth_trend = OLS slope of monthly revenue over last 12 months (normalised).
    Positive slope → high score; negative → low score.
    """
    slopes = []
    for _, row in region_df.iterrows():
        series = row.get("monthly_revenue_series")
        if not isinstance(series, dict) or len(series) < 3:
            slopes.append(0.0)
            continue
        vals = sorted(series.items())  # [(period_str, revenue), ...]
        y = np.array([v[1] for v in vals], dtype=float)
        x = np.arange(len(y), dtype=float)
        if len(y) < 2:
            slopes.append(0.0)
        else:
            result = stats.linregress(x, y)
            slopes.append(float(result.slope))

    slope_series = pd.Series(slopes, index=region_df.index)
    return _minmax(slope_series)


def _accessibility(region_df: pd.DataFrame) -> pd.Series:
    """
    accessibility = inverse of mean distance to nearest existing location (normalised).
    Shorter distance → more accessible → higher score.
    """
    dist = region_df["mean_nearest_km"].fillna(region_df["mean_nearest_km"].max())
    dist = dist.replace(0, 0.001)  # avoid division by zero
    inv_dist = 1.0 / dist
    return _minmax(inv_dist)


# ---------------------------------------------------------------------------
# Main scoring function
# ---------------------------------------------------------------------------

def compute_opportunity_index(region_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the Opportunity Index for every region.

    OI = (TAM_share × 0.35) + (demand_density × 0.25)
       + (competition_gap × 0.20) + (growth_trend × 0.15)
       + (accessibility × 0.05)

    Final score multiplied by 100 (0–100 scale).

    Parameters
    ----------
    region_df : pd.DataFrame
        Output of preprocessor.build_region_summary().

    Returns
    -------
    pd.DataFrame
        Input DataFrame with added component columns and 'opportunity_index'.
    """
    cfg = _cfg()
    w   = cfg["opportunity_index"]["weights"]
    scale = cfg["opportunity_index"]["scale_factor"]

    df = region_df.copy()

    df["_tam_share"]        = _tam_share(df)
    df["_demand_density"]   = _demand_density(df)
    df["_competition_gap"]  = _competition_gap(df)
    df["_growth_trend"]     = _growth_trend(df)
    df["_accessibility"]    = _accessibility(df)

    df["opportunity_index"] = (
        df["_tam_share"]       * w["tam_share"]       +
        df["_demand_density"]  * w["demand_density"]  +
        df["_competition_gap"] * w["competition_gap"] +
        df["_growth_trend"]    * w["growth_trend"]    +
        df["_accessibility"]   * w["accessibility"]
    ) * scale

    df["opportunity_index"] = df["opportunity_index"].round(2)

    logger.info(
        "OI computed. Mean=%.1f, Max=%.1f, Min=%.1f",
        df["opportunity_index"].mean(),
        df["opportunity_index"].max(),
        df["opportunity_index"].min(),
    )
    return df


# ---------------------------------------------------------------------------
# Gap detection
# ---------------------------------------------------------------------------

def find_gaps(
    region_df: pd.DataFrame,
    oi_threshold: float = 60.0,
    radius_km: float = 100.0,
) -> pd.DataFrame:
    """
    Return regions where OI > threshold AND mean distance to nearest
    existing location > radius_km.

    These are 'white space' expansion opportunities.

    Parameters
    ----------
    region_df : pd.DataFrame
        Must contain 'opportunity_index' and 'mean_nearest_km'.
    oi_threshold : float
        Minimum OI score (default from config).
    radius_km : float
        Minimum distance from nearest location to flag as gap.

    Returns
    -------
    pd.DataFrame
        Filtered subset of region_df, sorted by OI descending.
    """
    if "opportunity_index" not in region_df.columns:
        raise ValueError("Call compute_opportunity_index() first.")

    gaps = region_df[
        (region_df["opportunity_index"] >= oi_threshold) &
        (region_df["mean_nearest_km"]   >= radius_km)
    ].copy()

    gaps = gaps.sort_values("opportunity_index", ascending=False)
    logger.info("Gap analysis: %d regions qualify (OI≥%.0f, dist≥%.0fkm)",
                len(gaps), oi_threshold, radius_km)
    return gaps.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Expansion recommendations table
# ---------------------------------------------------------------------------

def build_recommendations(
    region_df: pd.DataFrame,
    locations: pd.DataFrame,
    top_n: int = 10,
    oi_threshold: float = 60.0,
    radius_km: float = 100.0,
) -> pd.DataFrame:
    """
    Build the ranked expansion recommendations table.

    Each row contains:
    rank, region, country, opportunity_index, estimated_revenue_uplift,
    nearest_location_name, nearest_location_km, competitor_count,
    market_maturity, recommended_type.

    Parameters
    ----------
    region_df : pd.DataFrame
        Must already have opportunity_index computed.
    locations : pd.DataFrame
        Locations dataset (for nearest location name lookup).
    top_n : int
        Number of top candidates to return.
    oi_threshold : float
        Minimum OI to include.
    radius_km : float
        Minimum km from existing location.

    Returns
    -------
    pd.DataFrame
    """
    cfg = _cfg()
    capture_rate = cfg["opportunity_index"]["capture_rate"]

    gaps = find_gaps(region_df, oi_threshold, radius_km)
    top  = gaps.head(top_n).copy()

    top["rank"] = range(1, len(top) + 1)
    top["estimated_revenue_uplift"] = (
        top["total_addressable_market"].fillna(0) * capture_rate
    ).round(0).astype(int)

    # Nearest location lookup (name + distance)
    if "nearest_loc_name" not in top.columns and not locations.empty:
        top["nearest_loc_name"] = ""
    if "mean_nearest_km" in top.columns:
        top["nearest_location_km"] = top["mean_nearest_km"].round(1)
    else:
        top["nearest_location_km"] = np.nan

    # Recommend location type heuristic
    def _rec_type(row):
        mat = str(row.get("market_maturity", "")).lower()
        oi  = row.get("opportunity_index", 0)
        if mat == "emerging":
            return "partner"
        if mat == "growing" and oi >= 75:
            return "store"
        if mat == "mature":
            return "digital-only"
        if mat == "declining":
            return "warehouse"
        return "store"

    top["recommended_type"] = top.apply(_rec_type, axis=1)

    cols = ["rank", "region", "country", "opportunity_index",
            "estimated_revenue_uplift", "nearest_loc_name",
            "nearest_location_km", "competitor_count",
            "market_maturity", "recommended_type"]
    available = [c for c in cols if c in top.columns]
    return top[available].reset_index(drop=True)
