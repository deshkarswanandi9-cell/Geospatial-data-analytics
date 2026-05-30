"""
src/visualizer.py
All 7 map layers as Folium maps. Each function returns a folium.Map object
that can be embedded directly in Streamlit via streamlit-folium.
No API keys required — uses OpenStreetMap tiles only.
"""

import logging
from pathlib import Path

import branca.colormap as cm
import folium
import numpy as np
import pandas as pd
import yaml
from folium.plugins import HeatMap, MarkerCluster

logger = logging.getLogger(__name__)


def _cfg():
    root = Path(__file__).resolve().parents[1]
    with open(root / "config.yaml") as f:
        return yaml.safe_load(f)


def _base_map(cfg: dict) -> folium.Map:
    """Return a base Folium map centred on world view."""
    m_cfg = cfg["map"]
    return folium.Map(
        location=[m_cfg["center_lat"], m_cfg["center_lon"]],
        zoom_start=m_cfg["default_zoom"],
        tiles="OpenStreetMap",
        prefer_canvas=True,
    )


def _region_choropleth(
    fmap: folium.Map,
    region_df: pd.DataFrame,
    value_col: str,
    color_low: str,
    color_high: str,
    layer_name: str,
    tooltip_cols: list[str],
) -> folium.Map:
    """
    Add a circle-marker choropleth layer (region centroid circles)
    since we don't have GeoJSON boundaries.
    Color intensity encodes the value_col.
    """
    df = region_df.dropna(subset=["mean_lat", "mean_lon", value_col]).copy()
    if df.empty:
        return fmap

    colormap = cm.LinearColormap(
        colors=[color_low, color_high],
        vmin=df[value_col].min(),
        vmax=df[value_col].max(),
        caption=layer_name,
    )
    colormap.add_to(fmap)

    for _, row in df.iterrows():
        tip_parts = []
        for col in tooltip_cols:
            if col in row:
                tip_parts.append(f"<b>{col}</b>: {row[col]}")
        tooltip_html = "<br>".join(tip_parts)

        folium.CircleMarker(
            location=[row["mean_lat"], row["mean_lon"]],
            radius=max(8, min(30, row[value_col] / df[value_col].max() * 28 + 2)),
            color=colormap(row[value_col]),
            fill=True,
            fill_color=colormap(row[value_col]),
            fill_opacity=0.75,
            tooltip=folium.Tooltip(tooltip_html),
        ).add_to(fmap)

    return fmap


# ---------------------------------------------------------------------------
# MAP 1 — Revenue Heatmap
# ---------------------------------------------------------------------------

def map_revenue_heatmap(sales: pd.DataFrame, region_df: pd.DataFrame) -> folium.Map:
    """
    Map 1: Revenue choropleth by region (12-month rolling total).

    Parameters
    ----------
    sales : pd.DataFrame
    region_df : pd.DataFrame  Must contain mean_lat, mean_lon, revenue_12m.

    Returns
    -------
    folium.Map
    """
    cfg  = _cfg()
    fmap = _base_map(cfg)
    col  = cfg["colors"]

    # Raw transaction heat layer
    heat_data = sales[["lat", "lon", "revenue"]].dropna()
    heat_vals  = heat_data[["lat", "lon"]].values.tolist()
    weights    = (heat_data["revenue"] / heat_data["revenue"].max()).tolist()
    HeatMap(
        [[r[0], r[1], w] for r, w in zip(heat_vals, weights)],
        radius=15, blur=20, max_zoom=8,
        name="Revenue Heat"
    ).add_to(fmap)

    # Region circle choropleth
    _region_choropleth(
        fmap, region_df, "revenue_12m",
        col["revenue_choropleth_low"], col["revenue_choropleth_high"],
        "Revenue (12m USD)",
        ["region", "country", "revenue_12m", "transaction_count"],
    )

    folium.LayerControl().add_to(fmap)
    logger.info("Map 1 (Revenue Heatmap) built.")
    return fmap


# ---------------------------------------------------------------------------
# MAP 2 — Transaction Density
# ---------------------------------------------------------------------------

def map_transaction_density(sales: pd.DataFrame) -> folium.Map:
    """
    Map 2: Kernel density heatmap of raw transaction locations.

    Parameters
    ----------
    sales : pd.DataFrame  Must contain lat, lon, transaction_id.

    Returns
    -------
    folium.Map
    """
    cfg  = _cfg()
    fmap = _base_map(cfg)

    pts = sales[["lat", "lon"]].dropna().values.tolist()
    HeatMap(pts, radius=18, blur=25, max_zoom=10, name="Transaction Density").add_to(fmap)

    # Add cluster markers for context
    mc = MarkerCluster(name="Transaction Clusters")
    for _, row in sales.sample(min(500, len(sales))).iterrows():
        if pd.notna(row["lat"]) and pd.notna(row["lon"]):
            folium.CircleMarker(
                location=[row["lat"], row["lon"]],
                radius=3,
                color="#6366F1",
                fill=True,
                fill_opacity=0.4,
                tooltip=f"{row.get('city','?')} | ${row.get('revenue',0):,.0f}",
            ).add_to(mc)
    mc.add_to(fmap)

    folium.LayerControl().add_to(fmap)
    logger.info("Map 2 (Transaction Density) built.")
    return fmap


# ---------------------------------------------------------------------------
# MAP 3 — Existing Footprint
# ---------------------------------------------------------------------------

def map_existing_footprint(locations: pd.DataFrame) -> folium.Map:
    """
    Map 3: Marker map of existing locations, circle size = monthly_capacity.

    Parameters
    ----------
    locations : pd.DataFrame

    Returns
    -------
    folium.Map
    """
    cfg  = _cfg()
    fmap = _base_map(cfg)
    col  = cfg["colors"]

    if locations.empty:
        logger.warning("No location data to plot.")
        return fmap

    max_cap = locations["monthly_capacity"].max() or 1

    for _, row in locations.iterrows():
        if pd.isna(row["lat"]) or pd.isna(row["lon"]):
            continue
        radius = max(6, min(25, row["monthly_capacity"] / max_cap * 22 + 3))
        folium.CircleMarker(
            location=[row["lat"], row["lon"]],
            radius=radius,
            color=col["existing_location"],
            fill=True,
            fill_color=col["existing_location"],
            fill_opacity=0.8,
            tooltip=folium.Tooltip(
                f"<b>{row['name']}</b><br>"
                f"Type: {row.get('type','?')}<br>"
                f"Capacity: ${row['monthly_capacity']:,.0f}/mo<br>"
                f"Headcount: {row.get('headcount','?')}"
            ),
        ).add_to(fmap)

    logger.info("Map 3 (Existing Footprint) built — %d locations.", len(locations))
    return fmap


# ---------------------------------------------------------------------------
# MAP 4 — Opportunity Index
# ---------------------------------------------------------------------------

def map_opportunity_index(region_df: pd.DataFrame) -> folium.Map:
    """
    Map 4: Choropleth shaded 0–100 by Opportunity Index score.

    Parameters
    ----------
    region_df : pd.DataFrame  Must contain opportunity_index.

    Returns
    -------
    folium.Map
    """
    cfg  = _cfg()
    fmap = _base_map(cfg)
    col  = cfg["colors"]

    _region_choropleth(
        fmap, region_df, "opportunity_index",
        col["oi_choropleth_low"], col["oi_choropleth_high"],
        "Opportunity Index (0-100)",
        ["region", "country", "opportunity_index", "market_maturity"],
    )

    folium.LayerControl().add_to(fmap)
    logger.info("Map 4 (Opportunity Index) built.")
    return fmap


# ---------------------------------------------------------------------------
# MAP 5 — Gap Analysis Overlay
# ---------------------------------------------------------------------------

def map_gap_analysis(
    region_df: pd.DataFrame,
    oi_threshold: float = 60.0,
    radius_km: float = 100.0,
) -> folium.Map:
    """
    Map 5: Highlight regions where OI > threshold AND no location within radius_km.
    Gap zones shown in red; covered high-OI regions in orange.

    Parameters
    ----------
    region_df : pd.DataFrame
    oi_threshold : float
    radius_km : float

    Returns
    -------
    folium.Map
    """
    cfg  = _cfg()
    fmap = _base_map(cfg)
    col  = cfg["colors"]

    df = region_df.dropna(subset=["mean_lat", "mean_lon"]).copy()

    for _, row in df.iterrows():
        oi   = row.get("opportunity_index", 0)
        dist = row.get("mean_nearest_km", 0)

        if oi >= oi_threshold and dist >= radius_km:
            # TRUE GAP — red
            fill   = col["gap_fill"]
            opacity = col["gap_fill_opacity"]
            label  = "🔴 GAP"
        elif oi >= oi_threshold:
            # High OI but covered — orange
            fill    = "#F97316"
            opacity = 0.55
            label   = "🟠 High OI (Covered)"
        else:
            # Low OI — light grey
            fill    = "#D1D5DB"
            opacity = 0.30
            label   = "⬜ Low OI"

        folium.CircleMarker(
            location=[row["mean_lat"], row["mean_lon"]],
            radius=max(8, min(28, oi / 4)),
            color=fill,
            fill=True,
            fill_color=fill,
            fill_opacity=opacity,
            tooltip=folium.Tooltip(
                f"<b>{row['region']}</b> | {label}<br>"
                f"OI: {oi:.1f} | Dist: {dist:.0f}km<br>"
                f"Maturity: {row.get('market_maturity','?')}"
            ),
        ).add_to(fmap)

    folium.LayerControl().add_to(fmap)
    logger.info("Map 5 (Gap Analysis) built. Threshold=%.0f OI, %.0fkm radius.",
                oi_threshold, radius_km)
    return fmap


# ---------------------------------------------------------------------------
# MAP 6 — Cluster Map
# ---------------------------------------------------------------------------

def map_clusters(sales: pd.DataFrame) -> folium.Map:
    """
    Map 6: DBSCAN demand clusters coloured by cluster_id.
    Noise points shown as tiny grey dots.

    Parameters
    ----------
    sales : pd.DataFrame  Must contain cluster_id, lat, lon, revenue.

    Returns
    -------
    folium.Map
    """
    cfg  = _cfg()
    fmap = _base_map(cfg)

    if "cluster_id" not in sales.columns:
        logger.warning("No cluster_id column — run clusterer first.")
        return fmap

    # Colour palette for clusters
    palette = [
        "#6366F1", "#10B981", "#F59E0B", "#EF4444", "#8B5CF6",
        "#06B6D4", "#EC4899", "#84CC16", "#F97316", "#14B8A6",
    ]

    cluster_ids = sorted([c for c in sales["cluster_id"].unique() if c >= 0])

    for cid in cluster_ids:
        subset = sales[sales["cluster_id"] == cid]
        color  = palette[cid % len(palette)]
        centroid_lat = subset["lat"].mean()
        centroid_lon = subset["lon"].mean()

        # Centroid marker
        folium.CircleMarker(
            location=[centroid_lat, centroid_lon],
            radius=14,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.85,
            tooltip=folium.Tooltip(
                f"<b>Cluster {cid}</b><br>"
                f"Transactions: {len(subset)}<br>"
                f"Revenue: ${subset['revenue'].sum():,.0f}"
            ),
        ).add_to(fmap)

        # Individual points (sample for performance)
        sample = subset.sample(min(80, len(subset)))
        for _, row in sample.iterrows():
            folium.CircleMarker(
                location=[row["lat"], row["lon"]],
                radius=3,
                color=color,
                fill=True,
                fill_opacity=0.4,
            ).add_to(fmap)

    # Noise points
    noise = sales[sales["cluster_id"] == -1].sample(min(200, len(sales[sales["cluster_id"] == -1])))
    for _, row in noise.iterrows():
        if pd.notna(row["lat"]) and pd.notna(row["lon"]):
            folium.CircleMarker(
                location=[row["lat"], row["lon"]],
                radius=2,
                color="#9CA3AF",
                fill=True,
                fill_opacity=0.25,
            ).add_to(fmap)

    logger.info("Map 6 (Clusters) built — %d clusters.", len(cluster_ids))
    return fmap


# ---------------------------------------------------------------------------
# MAP 7 — Competitor Density
# ---------------------------------------------------------------------------

def map_competitor_density(region_df: pd.DataFrame, locations: pd.DataFrame) -> folium.Map:
    """
    Map 7: Choropleth of competitor_count per region with existing locations overlaid.

    Parameters
    ----------
    region_df : pd.DataFrame
    locations : pd.DataFrame

    Returns
    -------
    folium.Map
    """
    cfg  = _cfg()
    fmap = _base_map(cfg)
    col  = cfg["colors"]

    # Competitor choropleth
    _region_choropleth(
        fmap, region_df, "competitor_count",
        "#F9FAFB", "#374151",
        "Competitor Count",
        ["region", "country", "competitor_count", "market_maturity"],
    )

    # Overlay existing locations
    for _, row in locations.iterrows():
        if pd.isna(row["lat"]) or pd.isna(row["lon"]):
            continue
        folium.Marker(
            location=[row["lat"], row["lon"]],
            tooltip=f"Our location: {row['name']}",
            icon=folium.Icon(color="green", icon="home", prefix="fa"),
        ).add_to(fmap)

    folium.LayerControl().add_to(fmap)
    logger.info("Map 7 (Competitor Density) built.")
    return fmap
