"""
src/reporter.py
PDF, HTML, and CSV export for the geospatial analysis report.
Generates a full report including executive summary, methodology,
static map images (matplotlib), ranked table, and appendix.
"""

import io
import logging
import os
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import yaml
from jinja2 import Environment, FileSystemLoader, select_autoescape
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm, inch
from reportlab.platypus import (
    Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle, PageBreak,
    HRFlowable,
)

logger = logging.getLogger(__name__)


def _cfg():
    root = Path(__file__).resolve().parents[1]
    with open(root / "config.yaml") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Static map generators (matplotlib)
# ---------------------------------------------------------------------------

def _static_revenue_map(sales: pd.DataFrame, region_df: pd.DataFrame, dpi: int = 150) -> io.BytesIO:
    """Render a static revenue scatter map and return PNG bytes."""
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0F172A")

    scatter = ax.scatter(
        sales["lon"], sales["lat"],
        c=np.log1p(sales["revenue"]),
        cmap="YlOrBr", s=4, alpha=0.5, linewidths=0,
    )
    plt.colorbar(scatter, ax=ax, label="log(Revenue)")
    ax.set_title("Revenue Heatmap (Transaction Points)", color="white", fontsize=14, pad=12)
    ax.set_xlabel("Longitude", color="#94A3B8")
    ax.set_ylabel("Latitude", color="#94A3B8")
    ax.tick_params(colors="#94A3B8")
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf


def _static_oi_map(region_df: pd.DataFrame, dpi: int = 150) -> io.BytesIO:
    """Render static Opportunity Index bubble map."""
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0F172A")

    df = region_df.dropna(subset=["mean_lat", "mean_lon", "opportunity_index"])
    scatter = ax.scatter(
        df["mean_lon"], df["mean_lat"],
        c=df["opportunity_index"],
        s=df["opportunity_index"] * 5,
        cmap="Blues", alpha=0.85, linewidths=0.5, edgecolors="white",
    )
    plt.colorbar(scatter, ax=ax, label="Opportunity Index (0-100)")

    for _, row in df.nlargest(5, "opportunity_index").iterrows():
        ax.annotate(
            row["region"],
            (row["mean_lon"], row["mean_lat"]),
            color="white", fontsize=7, ha="center",
            xytext=(0, 8), textcoords="offset points",
        )

    ax.set_title("Opportunity Index by Region", color="white", fontsize=14, pad=12)
    ax.set_xlabel("Longitude", color="#94A3B8")
    ax.set_ylabel("Latitude", color="#94A3B8")
    ax.tick_params(colors="#94A3B8")
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf


def _static_gap_map(region_df: pd.DataFrame, oi_threshold: float, radius_km: float,
                    dpi: int = 150) -> io.BytesIO:
    """Render static gap analysis map."""
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0F172A")

    df = region_df.dropna(subset=["mean_lat", "mean_lon"]).copy()

    gaps    = df[(df["opportunity_index"] >= oi_threshold) & (df["mean_nearest_km"] >= radius_km)]
    covered = df[(df["opportunity_index"] >= oi_threshold) & (df["mean_nearest_km"] < radius_km)]
    other   = df[df["opportunity_index"] < oi_threshold]

    ax.scatter(other["mean_lon"],   other["mean_lat"],   c="#374151", s=30, alpha=0.4, label="Low OI")
    ax.scatter(covered["mean_lon"], covered["mean_lat"], c="#F97316", s=60, alpha=0.8, label="High OI (Covered)")
    ax.scatter(gaps["mean_lon"],    gaps["mean_lat"],    c="#DC2626", s=100, alpha=0.9, label="GAP (High OI, No Coverage)")

    ax.legend(facecolor="#1E293B", labelcolor="white", framealpha=0.8)
    ax.set_title("Gap Analysis — Underserved High-Opportunity Regions", color="white", fontsize=13, pad=12)
    ax.set_xlabel("Longitude", color="#94A3B8")
    ax.set_ylabel("Latitude", color="#94A3B8")
    ax.tick_params(colors="#94A3B8")
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf


def _static_footprint_map(locations: pd.DataFrame, dpi: int = 150) -> io.BytesIO:
    """Render static existing footprint map."""
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0F172A")

    df = locations.dropna(subset=["lat", "lon"])
    max_cap = df["monthly_capacity"].max() or 1
    sizes = (df["monthly_capacity"] / max_cap * 180 + 20).values

    ax.scatter(df["lon"], df["lat"], s=sizes, c="#0D9488", alpha=0.8,
               edgecolors="white", linewidths=0.5)
    ax.set_title("Existing Business Footprint (size = monthly capacity)",
                 color="white", fontsize=13, pad=12)
    ax.set_xlabel("Longitude", color="#94A3B8")
    ax.set_ylabel("Latitude", color="#94A3B8")
    ax.tick_params(colors="#94A3B8")
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf


def _static_cluster_map(sales: pd.DataFrame, dpi: int = 150) -> io.BytesIO:
    """Render static cluster map."""
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0F172A")

    palette = plt.cm.tab10.colors

    if "cluster_id" in sales.columns:
        noise = sales[sales["cluster_id"] == -1]
        clusters = sales[sales["cluster_id"] >= 0]

        ax.scatter(noise["lon"], noise["lat"], c="#4B5563", s=2, alpha=0.3)

        for cid in sorted(clusters["cluster_id"].unique()):
            sub = clusters[clusters["cluster_id"] == cid]
            color = palette[cid % len(palette)]
            ax.scatter(sub["lon"], sub["lat"], c=[color], s=6, alpha=0.7)
            ax.scatter(sub["lon"].mean(), sub["lat"].mean(),
                       c=[color], s=120, marker="*", edgecolors="white", linewidths=0.5)
    else:
        ax.scatter(sales["lon"], sales["lat"], c="#6366F1", s=3, alpha=0.4)

    ax.set_title("Demand Cluster Map (DBSCAN)", color="white", fontsize=13, pad=12)
    ax.set_xlabel("Longitude", color="#94A3B8")
    ax.set_ylabel("Latitude", color="#94A3B8")
    ax.tick_params(colors="#94A3B8")
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf


def _static_competitor_map(region_df: pd.DataFrame, locations: pd.DataFrame,
                            dpi: int = 150) -> io.BytesIO:
    """Render static competitor density map."""
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0F172A")

    df = region_df.dropna(subset=["mean_lat", "mean_lon", "competitor_count"])
    sc = ax.scatter(df["mean_lon"], df["mean_lat"],
                    c=df["competitor_count"], cmap="Greys",
                    s=80, alpha=0.7, edgecolors="#6B7280", linewidths=0.5)
    plt.colorbar(sc, ax=ax, label="Competitor Count")

    ldf = locations.dropna(subset=["lat", "lon"])
    ax.scatter(ldf["lon"], ldf["lat"], c="#0D9488", marker="o", s=60,
               alpha=0.9, label="Our Locations", zorder=5, edgecolors="white")

    ax.legend(facecolor="#1E293B", labelcolor="white")
    ax.set_title("Competitor Density with Our Locations", color="white", fontsize=13, pad=12)
    ax.set_xlabel("Longitude", color="#94A3B8")
    ax.set_ylabel("Latitude", color="#94A3B8")
    ax.tick_params(colors="#94A3B8")
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf


def _static_density_map(sales: pd.DataFrame, dpi: int = 150) -> io.BytesIO:
    """Render static transaction density scatter."""
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0F172A")

    ax.scatter(sales["lon"], sales["lat"], c="#818CF8", s=3, alpha=0.35)
    ax.set_title("Transaction Density", color="white", fontsize=13, pad=12)
    ax.set_xlabel("Longitude", color="#94A3B8")
    ax.set_ylabel("Latitude", color="#94A3B8")
    ax.tick_params(colors="#94A3B8")
    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf


# ---------------------------------------------------------------------------
# CSV Export
# ---------------------------------------------------------------------------

def export_csv(recommendations: pd.DataFrame, output_dir: Path) -> Path:
    """
    Export ranked recommendations to CSV.

    Parameters
    ----------
    recommendations : pd.DataFrame
    output_dir : Path

    Returns
    -------
    Path  Path to the written CSV file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = output_dir / f"expansion_recommendations_{ts}.csv"
    recommendations.to_csv(path, index=False)
    logger.info("CSV exported → %s", path)
    return path


# ---------------------------------------------------------------------------
# PDF Export
# ---------------------------------------------------------------------------

def export_pdf(
    recommendations: pd.DataFrame,
    region_df: pd.DataFrame,
    sales: pd.DataFrame,
    locations: pd.DataFrame,
    quality_report: pd.DataFrame | None = None,
    oi_threshold: float = 60.0,
    radius_km: float = 100.0,
    output_dir: Path | None = None,
) -> Path:
    """
    Generate a full PDF report.

    Parameters
    ----------
    recommendations : pd.DataFrame
    region_df : pd.DataFrame
    sales : pd.DataFrame
    locations : pd.DataFrame
    quality_report : pd.DataFrame, optional
    oi_threshold : float
    radius_km : float
    output_dir : Path, optional

    Returns
    -------
    Path  Path to the written PDF file.
    """
    cfg = _cfg()
    if output_dir is None:
        output_dir = Path(__file__).resolve().parents[1] / cfg["paths"]["reports_output"]
    output_dir.mkdir(parents=True, exist_ok=True)

    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = output_dir / f"geospatial_report_{ts}.pdf"

    doc    = SimpleDocTemplate(str(path), pagesize=A4,
                               leftMargin=2*cm, rightMargin=2*cm,
                               topMargin=2*cm, bottomMargin=2*cm)
    styles = getSampleStyleSheet()
    story  = []

    # --- Title ---
    title_style = ParagraphStyle(
        "Title2", parent=styles["Title"],
        textColor=colors.HexColor("#1E3A8A"),
        fontSize=22, spaceAfter=6,
    )
    sub_style = ParagraphStyle(
        "Sub", parent=styles["Normal"],
        textColor=colors.HexColor("#64748B"),
        fontSize=10, spaceAfter=20,
    )
    story.append(Paragraph("Geospatial Data Analysis Report", title_style))
    story.append(Paragraph(
        f"Generated: {datetime.now().strftime('%B %d, %Y %H:%M')} &nbsp;|&nbsp; "
        f"Regions Analysed: {len(region_df)} &nbsp;|&nbsp; "
        f"Transactions: {len(sales):,}", sub_style))
    story.append(HRFlowable(width="100%", color=colors.HexColor("#CBD5E1"), thickness=1))
    story.append(Spacer(1, 0.3*cm))

    # --- Executive Summary ---
    h1 = ParagraphStyle("H1", parent=styles["Heading1"],
                         textColor=colors.HexColor("#1E3A8A"), fontSize=14)
    body = ParagraphStyle("Body", parent=styles["Normal"], fontSize=10, leading=16)

    story.append(Paragraph("Executive Summary", h1))

    top3 = recommendations.head(3)
    bullets = []
    for _, row in top3.iterrows():
        uplift = f"${row.get('estimated_revenue_uplift', 0):,.0f}"
        bullets.append(
            f"• <b>{row['region']}, {row.get('country','')}</b> — "
            f"OI {row['opportunity_index']:.1f}/100, "
            f"est. revenue uplift {uplift} USD, "
            f"recommended type: <i>{row.get('recommended_type','store')}</i>."
        )

    # Auto-generated insight narrative
    if not top3.empty:
        top = top3.iloc[0]
        tam_pct = 0.0
        if "total_addressable_market" in region_df.columns and region_df["total_addressable_market"].sum() > 0:
            tam_pct = (top.get("total_addressable_market", 0) /
                       region_df["total_addressable_market"].sum() * 100)
        rev_pct = 0.0
        if region_df["total_revenue"].sum() > 0:
            match = region_df[region_df["region"] == top["region"]]
            if not match.empty:
                rev_pct = match.iloc[0]["total_revenue"] / region_df["total_revenue"].sum() * 100

        narrative = (
            f"The <b>{top['region']}</b> region shows an Opportunity Index of "
            f"<b>{top['opportunity_index']:.0f}/100</b>. "
            f"Despite representing {tam_pct:.1f}% of total TAM, it contributes only "
            f"{rev_pct:.1f}% of current revenue. "
            f"Competitor density is {top.get('competitor_count', '?')} vs global average "
            f"{region_df['competitor_count'].mean():.1f}. "
            f"Recommended action: {top.get('recommended_type', 'store')} with estimated "
            f"Year-1 uplift of ${top.get('estimated_revenue_uplift', 0):,.0f}."
        )
        story.append(Paragraph(narrative, body))
        story.append(Spacer(1, 0.3*cm))

    for b in bullets:
        story.append(Paragraph(b, body))
    story.append(Spacer(1, 0.5*cm))

    # --- Methodology ---
    story.append(Paragraph("Methodology", h1))
    story.append(Paragraph(
        "The Opportunity Index (OI) is a composite 0–100 score calculated per region using "
        "five normalised components: TAM Share (35%), Demand Density (25%), Competition Gap (20%), "
        "Growth Trend (15%), and Accessibility (5%). All components are min-max normalised to [0,1] "
        "before weighting. Gap regions are those with OI ≥ threshold AND no existing location "
        "within the specified radius. Clustering uses DBSCAN with haversine metric.",
        body,
    ))
    story.append(Spacer(1, 0.5*cm))

    # --- Static Map Images ---
    story.append(Paragraph("Map Visualisations", h1))
    dpi_val = 96  # lower dpi for PDF size balance

    map_generators = [
        ("Revenue Heatmap",        lambda: _static_revenue_map(sales, region_df, dpi_val)),
        ("Transaction Density",    lambda: _static_density_map(sales, dpi_val)),
        ("Existing Footprint",     lambda: _static_footprint_map(locations, dpi_val)),
        ("Opportunity Index Map",  lambda: _static_oi_map(region_df, dpi_val)),
        ("Gap Analysis",           lambda: _static_gap_map(region_df, oi_threshold, radius_km, dpi_val)),
        ("Cluster Map",            lambda: _static_cluster_map(sales, dpi_val)),
        ("Competitor Density",     lambda: _static_competitor_map(region_df, locations, dpi_val)),
    ]

    for title, generator in map_generators:
        story.append(Paragraph(title, ParagraphStyle(
            "MapTitle", parent=styles["Heading2"],
            textColor=colors.HexColor("#334155"), fontSize=11, spaceBefore=8)))
        try:
            buf = generator()
            img = Image(buf, width=16*cm, height=8*cm)
            story.append(img)
        except Exception as e:
            story.append(Paragraph(f"[Map rendering error: {e}]", body))
        story.append(Spacer(1, 0.4*cm))

    story.append(PageBreak())

    # --- Ranked Table ---
    story.append(Paragraph("Ranked Expansion Candidates", h1))
    story.append(Paragraph(
        f"All regions with OI ≥ 40, ranked by Opportunity Index descending.", body))
    story.append(Spacer(1, 0.3*cm))

    table_data_df = region_df[region_df.get("opportunity_index", pd.Series(0)) >= 40].copy() \
        if "opportunity_index" in region_df.columns else recommendations
    display_df = recommendations if not recommendations.empty else table_data_df

    if not display_df.empty:
        cols_show = ["rank", "region", "country", "opportunity_index",
                     "estimated_revenue_uplift", "competitor_count",
                     "market_maturity", "recommended_type"]
        cols_show = [c for c in cols_show if c in display_df.columns]
        headers   = [c.replace("_", " ").title() for c in cols_show]
        rows = [headers]
        for _, row in display_df.iterrows():
            r = []
            for c in cols_show:
                val = row.get(c, "")
                if c == "estimated_revenue_uplift" and isinstance(val, (int, float)):
                    val = f"${val:,.0f}"
                elif c == "opportunity_index" and isinstance(val, (int, float)):
                    val = f"{val:.1f}"
                r.append(str(val))
            rows.append(r)

        tbl = Table(rows, repeatRows=1)
        tbl.setStyle(TableStyle([
            ("BACKGROUND",  (0, 0), (-1, 0),  colors.HexColor("#1E3A8A")),
            ("TEXTCOLOR",   (0, 0), (-1, 0),  colors.white),
            ("FONTSIZE",    (0, 0), (-1, -1), 8),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#F8FAFC"), colors.white]),
            ("GRID",        (0, 0), (-1, -1), 0.25, colors.HexColor("#CBD5E1")),
            ("ALIGN",       (0, 0), (-1, -1), "CENTER"),
            ("VALIGN",      (0, 0), (-1, -1), "MIDDLE"),
            ("PADDING",     (0, 0), (-1, -1), 4),
        ]))
        story.append(tbl)

    story.append(PageBreak())

    # --- Appendix ---
    story.append(Paragraph("Appendix — Data Quality Report", h1))
    if quality_report is not None and not quality_report.empty:
        qrows = [list(quality_report.columns)]
        for _, row in quality_report.iterrows():
            qrows.append([str(v) for v in row.values])
        qtbl = Table(qrows, repeatRows=1)
        qtbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
            ("TEXTCOLOR",  (0, 0), (-1, 0), colors.white),
            ("FONTSIZE",   (0, 0), (-1, -1), 9),
            ("GRID",       (0, 0), (-1, -1), 0.25, colors.HexColor("#CBD5E1")),
            ("ALIGN",      (0, 0), (-1, -1), "CENTER"),
        ]))
        story.append(qtbl)
    else:
        story.append(Paragraph("No quality anomalies detected.", body))

    story.append(Spacer(1, 0.5*cm))
    story.append(Paragraph(
        f"Coverage Statistics: {len(sales):,} transactions | "
        f"{len(locations)} locations | {len(region_df)} regions analysed.",
        body))

    doc.build(story)
    logger.info("PDF report exported → %s", path)
    return path


# ---------------------------------------------------------------------------
# HTML Export
# ---------------------------------------------------------------------------

def export_html(
    recommendations: pd.DataFrame,
    region_df: pd.DataFrame,
    sales: pd.DataFrame,
    output_dir: Path | None = None,
) -> Path:
    """
    Generate a standalone HTML report.

    Parameters
    ----------
    recommendations : pd.DataFrame
    region_df : pd.DataFrame
    sales : pd.DataFrame
    output_dir : Path, optional

    Returns
    -------
    Path
    """
    cfg = _cfg()
    if output_dir is None:
        output_dir = Path(__file__).resolve().parents[1] / cfg["paths"]["reports_output"]
    output_dir.mkdir(parents=True, exist_ok=True)

    ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = output_dir / f"geospatial_report_{ts}.html"

    top3 = recommendations.head(3)
    table_html = recommendations.to_html(
        index=False, classes="rec-table", border=0,
        float_format=lambda x: f"{x:,.2f}" if isinstance(x, float) else x,
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Geospatial Analysis Report</title>
<style>
  body {{ font-family: 'Segoe UI', sans-serif; background:#0F172A; color:#E2E8F0; margin:0; padding:0; }}
  .container {{ max-width:1100px; margin:auto; padding:40px 24px; }}
  h1 {{ color:#60A5FA; font-size:2em; margin-bottom:4px; }}
  h2 {{ color:#93C5FD; border-bottom:1px solid #334155; padding-bottom:8px; margin-top:40px; }}
  .meta {{ color:#64748B; font-size:0.9em; margin-bottom:32px; }}
  .kpi-row {{ display:flex; gap:16px; margin:24px 0; flex-wrap:wrap; }}
  .kpi {{ background:#1E293B; border-radius:12px; padding:20px 28px; flex:1; min-width:160px; }}
  .kpi .val {{ font-size:2em; font-weight:700; color:#38BDF8; }}
  .kpi .lbl {{ font-size:0.8em; color:#94A3B8; margin-top:4px; }}
  .rec-table {{ width:100%; border-collapse:collapse; margin-top:16px; }}
  .rec-table th {{ background:#1E3A8A; color:#fff; padding:10px 12px; font-size:0.85em; }}
  .rec-table td {{ padding:8px 12px; font-size:0.85em; border-bottom:1px solid #1E293B; }}
  .rec-table tr:nth-child(even) {{ background:#1E293B; }}
  .insight {{ background:#172554; border-left:4px solid #3B82F6; padding:16px 20px;
               border-radius:0 8px 8px 0; margin:20px 0; }}
  .footer {{ text-align:center; color:#475569; font-size:0.8em; margin-top:48px; padding-top:16px;
             border-top:1px solid #1E293B; }}
</style>
</head>
<body>
<div class="container">
  <h1>📍 Geospatial Data Analysis Report</h1>
  <div class="meta">Generated: {datetime.now().strftime('%B %d, %Y %H:%M')}</div>

  <div class="kpi-row">
    <div class="kpi"><div class="val">{len(sales):,}</div><div class="lbl">Transactions</div></div>
    <div class="kpi"><div class="val">{len(region_df)}</div><div class="lbl">Regions Analysed</div></div>
    <div class="kpi"><div class="val">{len(recommendations)}</div><div class="lbl">Expansion Candidates</div></div>
    <div class="kpi"><div class="val">${sales['revenue'].sum()/1e6:.1f}M</div><div class="lbl">Total Revenue (USD)</div></div>
  </div>

  <h2>Executive Summary</h2>
  {''.join(f'<div class="insight"><b>#{i+1}: {row["region"]}, {row.get("country","")}</b> — OI {row["opportunity_index"]:.1f}/100 | Est. Uplift ${row.get("estimated_revenue_uplift",0):,.0f}</div>' for i, (_, row) in enumerate(top3.iterrows()))}

  <h2>Methodology</h2>
  <p>The Opportunity Index (OI) is a composite 0–100 score: TAM Share (35%), Demand Density (25%),
  Competition Gap (20%), Growth Trend (15%), Accessibility (5%). Gap regions have OI ≥ threshold
  and no existing location within the specified radius. Clustering uses DBSCAN (haversine metric).</p>

  <h2>Ranked Expansion Candidates</h2>
  {table_html}

  <div class="footer">Geospatial Analysis System · {datetime.now().year}</div>
</div>
</body>
</html>"""

    path.write_text(html, encoding="utf-8")
    logger.info("HTML report exported → %s", path)
    return path
