"""
src/clusterer.py
DBSCAN-based hotspot detection for high-density demand zones.
Uses haversine metric so eps is in true km (no projection needed).
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.cluster import DBSCAN

logger = logging.getLogger(__name__)


def _cfg():
    root = Path(__file__).resolve().parents[1]
    with open(root / "config.yaml") as f:
        return yaml.safe_load(f)


def detect_clusters(
    sales: pd.DataFrame,
    eps_km: float | None = None,
    min_samples: int | None = None,
) -> pd.DataFrame:
    """
    Run DBSCAN on sales lat/lon coordinates to detect demand hotspots.

    Uses the haversine metric so eps_km is a true kilometre radius.

    Parameters
    ----------
    sales : pd.DataFrame
        Must contain 'lat' and 'lon' columns.
    eps_km : float, optional
        Neighbourhood radius in km. Defaults to config value.
    min_samples : int, optional
        Min points to form a core point. Defaults to config value.

    Returns
    -------
    pd.DataFrame
        Sales DataFrame with added 'cluster_id' column (-1 = noise).
    """
    cfg = _cfg()["clustering"]
    eps_km      = eps_km      or cfg["eps_km"]
    min_samples = min_samples or cfg["min_samples"]

    coords = sales[["lat", "lon"]].dropna().values
    if len(coords) == 0:
        sales["cluster_id"] = -1
        return sales

    # DBSCAN with haversine expects radians
    R       = 6371.0
    eps_rad = eps_km / R

    coords_rad = np.radians(coords)
    db = DBSCAN(
        eps=eps_rad,
        min_samples=min_samples,
        algorithm="ball_tree",
        metric="haversine",
    ).fit(coords_rad)

    labels = pd.Series(-1, index=sales.index)
    valid_idx = sales[["lat", "lon"]].dropna().index
    labels.loc[valid_idx] = db.labels_

    sales = sales.copy()
    sales["cluster_id"] = labels.values

    n_clusters = len(set(db.labels_)) - (1 if -1 in db.labels_ else 0)
    n_noise    = (db.labels_ == -1).sum()
    logger.info("DBSCAN: %d clusters, %d noise points (eps=%.0fkm, min_samples=%d)",
                n_clusters, n_noise, eps_km, min_samples)
    return sales


def get_cluster_centroids(sales: pd.DataFrame) -> pd.DataFrame:
    """
    Compute centroid lat/lon and transaction count for each cluster.

    Parameters
    ----------
    sales : pd.DataFrame
        Must have 'cluster_id', 'lat', 'lon', 'revenue' columns.

    Returns
    -------
    pd.DataFrame
        One row per cluster with: cluster_id, centroid_lat, centroid_lon,
        transaction_count, total_revenue, covered_by_location.
    """
    valid = sales[sales["cluster_id"] >= 0]
    if valid.empty:
        return pd.DataFrame(columns=["cluster_id", "centroid_lat", "centroid_lon",
                                     "transaction_count", "total_revenue"])

    centroids = valid.groupby("cluster_id").agg(
        centroid_lat      =("lat",            "mean"),
        centroid_lon      =("lon",            "mean"),
        transaction_count =("transaction_id", "count"),
        total_revenue     =("revenue",        "sum"),
    ).reset_index()

    # Flag clusters with no nearby location (nearest_loc_km available)
    if "nearest_loc_km" in valid.columns:
        near = valid.groupby("cluster_id")["nearest_loc_km"].mean().rename("mean_nearest_km")
        centroids = centroids.merge(near, on="cluster_id", how="left")
        centroids["covered_by_location"] = centroids["mean_nearest_km"] < 100
    else:
        centroids["covered_by_location"] = False

    logger.info("Cluster centroids: %d clusters computed.", len(centroids))
    return centroids
