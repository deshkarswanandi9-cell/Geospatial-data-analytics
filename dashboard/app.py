"""
dashboard/app.py
Streamlit dashboard — single command entry point.
Run: streamlit run dashboard/app.py
"""

import logging
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit_folium import st_folium

# Make src importable from dashboard/ subdirectory
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analyzer import build_recommendations, compute_opportunity_index, find_gaps
from src.clusterer import detect_clusters, get_cluster_centroids
from src.data_loader import load_all
from src.preprocessor import preprocess
from src.reporter import export_csv, export_html, export_pdf
from src.visualizer import (
    map_clusters,
    map_competitor_density,
    map_existing_footprint,
    map_gap_analysis,
    map_opportunity_index,
    map_revenue_heatmap,
    map_transaction_density,
)

logging.basicConfig(level=logging.WARNING)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="GeoExpand — Business Expansion Intelligence",
    page_icon="📍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;900&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp { background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%); }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0F172A 0%, #1A2744 100%);
    border-right: 1px solid #1E3A5F;
}
section[data-testid="stSidebar"] * { color: #CBD5E1 !important; }

/* KPI cards */
.kpi-card {
    background: linear-gradient(135deg, #1E293B, #0F172A);
    border: 1px solid #1E3A5F;
    border-radius: 14px;
    padding: 20px 24px;
    text-align: center;
    box-shadow: 0 4px 20px rgba(0,0,0,0.4);
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}
.kpi-card:hover { transform: translateY(-2px); box-shadow: 0 8px 30px rgba(59,130,246,0.2); }
.kpi-value { font-size: 2.2em; font-weight: 900; color: #38BDF8;
             background: linear-gradient(90deg, #38BDF8, #818CF8);
             -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.kpi-label { font-size: 0.78em; color: #64748B; text-transform: uppercase;
             letter-spacing: 0.08em; margin-top: 4px; }

/* Section headers */
.section-header {
    font-size: 1.4em; font-weight: 700; color: #E2E8F0;
    margin: 24px 0 12px 0;
    border-left: 4px solid #3B82F6;
    padding-left: 12px;
}

/* Map container */
.map-container { border-radius: 12px; overflow: hidden;
                  border: 1px solid #1E3A5F;
                  box-shadow: 0 8px 32px rgba(0,0,0,0.5); }

/* Insight box */
.insight-box {
    background: linear-gradient(135deg, #172554, #1E3A8A20);
    border: 1px solid #3B82F6;
    border-radius: 12px;
    padding: 18px 22px;
    margin: 16px 0;
    color: #BAE6FD;
    line-height: 1.7;
}

/* Table */
.dataframe { background: #1E293B !important; color: #E2E8F0 !important; }
.dataframe th { background: #1E3A8A !important; color: white !important; }

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #1D4ED8, #7C3AED) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    padding: 10px 24px !important;
    font-weight: 600 !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(29,78,216,0.5) !important;
}

/* Title */
.hero-title {
    font-size: 2.6em; font-weight: 900;
    background: linear-gradient(90deg, #60A5FA, #818CF8, #C084FC);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 4px;
}
.hero-sub { color: #64748B; font-size: 1em; margin-bottom: 32px; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner="Loading and processing data …", ttl=600)
def load_and_process():
    """Load all CSVs, preprocess, compute OI, cluster."""
    sales, locations, market = load_all()
    sales, locations, region_df = preprocess(sales, locations, market)
    region_df = compute_opportunity_index(region_df)
    sales     = detect_clusters(sales)
    return sales, locations, region_df


# ---------------------------------------------------------------------------
# Sidebar — Filters & Controls
# ---------------------------------------------------------------------------

def render_sidebar(sales: pd.DataFrame, region_df: pd.DataFrame) -> dict:
    """Render sidebar filters and return selected values as dict."""
    st.sidebar.markdown("""
    <div style="text-align:center; padding: 12px 0 20px 0;">
      <span style="font-size:2em;">📍</span>
      <div style="font-size:1.1em; font-weight:700; color:#60A5FA;">GeoExpand</div>
      <div style="font-size:0.75em; color:#475569;">Business Expansion Intelligence</div>
    </div>
    """, unsafe_allow_html=True)

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🎛️ Filters & Controls")

    # Date range
    if not sales["date"].isna().all():
        min_date = sales["date"].min().date()
        max_date = sales["date"].max().date()
        date_range = st.sidebar.date_input(
            "📅 Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
            key="date_range",
        )
        if isinstance(date_range, tuple) and len(date_range) == 2:
            date_start, date_end = date_range
        else:
            date_start, date_end = min_date, max_date
    else:
        date_start = date_end = None

    # Product category
    cats = sorted(sales["product_category"].dropna().unique().tolist())
    sel_cats = st.sidebar.multiselect(
        "🏷️ Product Categories", cats, default=cats, key="categories"
    )

    # Customer segment
    segs = sorted(sales["customer_segment"].dropna().unique().tolist())
    sel_seg = st.sidebar.selectbox(
        "👥 Customer Segment", ["All"] + segs, index=0, key="segment"
    )

    # Country / Region
    countries = sorted(sales["country"].dropna().unique().tolist())
    sel_country = st.sidebar.selectbox(
        "🌍 Country", ["All"] + countries, index=0, key="country"
    )

    regions = sorted(sales["region"].dropna().unique().tolist())
    sel_region = st.sidebar.selectbox(
        "📌 Region", ["All"] + regions, index=0, key="region"
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🎯 Opportunity Controls")

    oi_threshold = st.sidebar.slider(
        "Opportunity Threshold (OI ≥)", 0, 100, 60, 5, key="oi_threshold"
    )
    radius_km = st.sidebar.slider(
        "Gap Radius (km from nearest location)", 10, 500, 100, 10, key="radius_km"
    )
    top_n = st.sidebar.slider(
        "Top-N Candidates", 3, 30, 10, 1, key="top_n"
    )

    return dict(
        date_start=date_start, date_end=date_end,
        sel_cats=sel_cats, sel_seg=sel_seg,
        sel_country=sel_country, sel_region=sel_region,
        oi_threshold=oi_threshold, radius_km=radius_km, top_n=top_n,
    )


# ---------------------------------------------------------------------------
# Apply filters
# ---------------------------------------------------------------------------

def apply_filters(sales: pd.DataFrame, region_df: pd.DataFrame, filters: dict):
    """Return filtered sales and region_df based on sidebar selections."""
    s = sales.copy()
    r = region_df.copy()

    if filters["date_start"] and filters["date_end"]:
        s = s[(s["date"].dt.date >= filters["date_start"]) &
              (s["date"].dt.date <= filters["date_end"])]

    if filters["sel_cats"]:
        s = s[s["product_category"].isin(filters["sel_cats"])]

    if filters["sel_seg"] != "All":
        s = s[s["customer_segment"] == filters["sel_seg"]]

    if filters["sel_country"] != "All":
        s = s[s["country"] == filters["sel_country"]]
        r = r[r["country"] == filters["sel_country"]]

    if filters["sel_region"] != "All":
        s = s[s["region"] == filters["sel_region"]]
        r = r[r["region"] == filters["sel_region"]]

    return s, r


# ---------------------------------------------------------------------------
# KPI row
# ---------------------------------------------------------------------------

def render_kpis(sales: pd.DataFrame, region_df: pd.DataFrame,
                recommendations: pd.DataFrame) -> None:
    """Render top-row KPI metric cards."""
    cols = st.columns(5)
    kpis = [
        ("Total Revenue", f"${sales['revenue'].sum()/1e6:.2f}M"),
        ("Transactions",  f"{len(sales):,}"),
        ("Regions",       f"{len(region_df)}"),
        ("Avg OI Score",  f"{region_df['opportunity_index'].mean():.1f}" if "opportunity_index" in region_df.columns else "—"),
        ("Gap Candidates", f"{len(recommendations)}"),
    ]
    for col, (label, val) in zip(cols, kpis):
        with col:
            st.markdown(f"""
            <div class="kpi-card">
              <div class="kpi-value">{val}</div>
              <div class="kpi-label">{label}</div>
            </div>
            """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Map view selector
# ---------------------------------------------------------------------------

MAP_OPTIONS = [
    "1. Revenue Heatmap",
    "2. Transaction Density",
    "3. Existing Footprint",
    "4. Opportunity Index",
    "5. Gap Analysis Overlay",
    "6. Cluster Map",
    "7. Competitor Density",
]


def render_map(
    selected_map: str,
    sales: pd.DataFrame,
    locations: pd.DataFrame,
    region_df: pd.DataFrame,
    filters: dict,
) -> None:
    """Render the selected map inside a styled container."""
    oi_threshold = filters["oi_threshold"]
    radius_km    = filters["radius_km"]

    with st.spinner("Rendering map …"):
        if selected_map.startswith("1"):
            fmap = map_revenue_heatmap(sales, region_df)
        elif selected_map.startswith("2"):
            fmap = map_transaction_density(sales)
        elif selected_map.startswith("3"):
            fmap = map_existing_footprint(locations)
        elif selected_map.startswith("4"):
            fmap = map_opportunity_index(region_df)
        elif selected_map.startswith("5"):
            fmap = map_gap_analysis(region_df, oi_threshold, radius_km)
        elif selected_map.startswith("6"):
            fmap = map_clusters(sales)
        elif selected_map.startswith("7"):
            fmap = map_competitor_density(region_df, locations)
        else:
            st.error("Unknown map type.")
            return

    st.markdown('<div class="map-container">', unsafe_allow_html=True)
    st_folium(fmap, width="100%", height=520, returned_objects=[])
    st.markdown('</div>', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Auto-generated insight narrative
# ---------------------------------------------------------------------------

def render_insight(recommendations: pd.DataFrame, region_df: pd.DataFrame) -> None:
    """Generate and display the top-region narrative insight."""
    if recommendations.empty:
        st.info("No gap candidates found with current filters. Try lowering the OI threshold or radius.")
        return

    top = recommendations.iloc[0]
    tam_total = region_df.get("total_addressable_market", pd.Series([0])).sum()
    tam_pct = (top.get("total_addressable_market", 0) / tam_total * 100) if tam_total > 0 else 0
    rev_total = region_df["total_revenue"].sum()
    match = region_df[region_df["region"] == top["region"]]
    rev_pct = (match.iloc[0]["total_revenue"] / rev_total * 100) if (not match.empty and rev_total > 0) else 0

    st.markdown(f"""
    <div class="insight-box">
      📊 <b>AI Insight:</b> The <b>{top['region']}</b> region shows an Opportunity Index of
      <b>{top['opportunity_index']:.0f}/100</b> — the highest in your filtered view.
      Despite representing <b>{tam_pct:.1f}%</b> of total TAM, it contributes only
      <b>{rev_pct:.1f}%</b> of current revenue. Competitor density is
      <b>{top.get('competitor_count', '?')}</b> vs. global average
      <b>{region_df['competitor_count'].mean():.1f}</b>.
      <br><br>
      🎯 <b>Recommended action:</b> Open a <i>{top.get('recommended_type', 'store')}</i> in
      <b>{top['region']}, {top.get('country','')}</b> with an estimated Year-1 revenue uplift of
      <b>${top.get('estimated_revenue_uplift', 0):,.0f}</b>.
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Recommendations table
# ---------------------------------------------------------------------------

def render_recommendations(recommendations: pd.DataFrame) -> None:
    """Display the styled ranked recommendations table."""
    if recommendations.empty:
        st.warning("No expansion candidates match the current criteria.")
        return

    display = recommendations.copy()
    if "estimated_revenue_uplift" in display.columns:
        display["estimated_revenue_uplift"] = display["estimated_revenue_uplift"].apply(
            lambda x: f"${x:,.0f}" if pd.notna(x) else "—"
        )
    if "opportunity_index" in display.columns:
        display["opportunity_index"] = display["opportunity_index"].apply(
            lambda x: f"{x:.1f}" if pd.notna(x) else "—"
        )
    if "nearest_location_km" in display.columns:
        display["nearest_location_km"] = display["nearest_location_km"].apply(
            lambda x: f"{x:.0f} km" if pd.notna(x) else "—"
        )
    display.columns = [c.replace("_", " ").title() for c in display.columns]
    st.dataframe(display, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# Export handler
# ---------------------------------------------------------------------------

def handle_export(
    recommendations: pd.DataFrame,
    region_df: pd.DataFrame,
    sales: pd.DataFrame,
    locations: pd.DataFrame,
    filters: dict,
) -> None:
    """Handle Export Report button — generate PDF, HTML, and CSV."""
    output_dir = ROOT / "data" / "reports"

    with st.spinner("Generating reports …"):
        try:
            quality_path = ROOT / "data" / "processed" / "quality_report.csv"
            quality_df   = pd.read_csv(quality_path) if quality_path.exists() else None

            pdf_path = export_pdf(
                recommendations, region_df, sales, locations,
                quality_report=quality_df,
                oi_threshold=filters["oi_threshold"],
                radius_km=filters["radius_km"],
                output_dir=output_dir,
            )
            html_path = export_html(recommendations, region_df, sales, output_dir=output_dir)
            csv_path  = export_csv(recommendations, output_dir)

            st.success("✅ Reports generated!")
            col1, col2, col3 = st.columns(3)
            with col1:
                with open(pdf_path, "rb") as f:
                    st.download_button("📄 Download PDF", f.read(),
                                       file_name=pdf_path.name, mime="application/pdf")
            with col2:
                with open(html_path, "r", encoding="utf-8") as f:
                    st.download_button("🌐 Download HTML", f.read(),
                                       file_name=html_path.name, mime="text/html")
            with col3:
                with open(csv_path, "rb") as f:
                    st.download_button("📊 Download CSV", f.read(),
                                       file_name=csv_path.name, mime="text/csv")
        except Exception as e:
            st.error(f"Export failed: {e}")
            st.exception(e)


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------

def main():
    """Main Streamlit application entry point."""
    # Header
    st.markdown("""
    <div style="padding: 8px 0 4px 0;">
      <div class="hero-title">📍 GeoExpand</div>
      <div class="hero-sub">Business Expansion Intelligence · Powered by Geospatial Analysis</div>
    </div>
    """, unsafe_allow_html=True)

    # Load data
    try:
        sales, locations, region_df = load_and_process()
    except FileNotFoundError as e:
        st.error(f"Data not found: {e}")
        st.info("Run `python generate_synthetic_data.py` from the project root to generate sample data.")
        st.stop()

    # Sidebar filters
    filters = render_sidebar(sales, region_df)

    # Apply filters
    filtered_sales, filtered_regions = apply_filters(sales, region_df, filters)

    # Recompute OI on filtered subset (for accuracy)
    if len(filtered_regions) > 1:
        from src.analyzer import compute_opportunity_index as _oi
        filtered_regions = _oi(filtered_regions)

    # Build recommendations
    recommendations = build_recommendations(
        filtered_regions, locations,
        top_n=filters["top_n"],
        oi_threshold=filters["oi_threshold"],
        radius_km=filters["radius_km"],
    )

    # KPI Row
    st.markdown('<div style="margin: 24px 0 8px 0;">', unsafe_allow_html=True)
    render_kpis(filtered_sales, filtered_regions, recommendations)
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")

    # Main layout: map left, insights right
    map_col, insight_col = st.columns([3, 2])

    with map_col:
        st.markdown('<div class="section-header">🗺️ Map Explorer</div>', unsafe_allow_html=True)
        selected_map = st.selectbox(
            "Select Map Layer", MAP_OPTIONS, index=3, key="map_select",
            label_visibility="collapsed",
        )
        render_map(selected_map, filtered_sales, locations, filtered_regions, filters)

    with insight_col:
        st.markdown('<div class="section-header">🎯 Top Opportunity</div>', unsafe_allow_html=True)
        render_insight(recommendations, filtered_regions)

        # Cluster summary
        if "cluster_id" in filtered_sales.columns:
            n_clusters = filtered_sales[filtered_sales["cluster_id"] >= 0]["cluster_id"].nunique()
            n_uncovered = filtered_sales[
                (filtered_sales["cluster_id"] >= 0) &
                (filtered_sales.get("nearest_loc_km", pd.Series(999)) > filters["radius_km"])
            ]["cluster_id"].nunique() if "nearest_loc_km" in filtered_sales.columns else "—"

            st.markdown(f"""
            <div style="background:#1E293B; border-radius:10px; padding:14px 18px;
                        border:1px solid #334155; margin-top:16px; font-size:0.9em; color:#CBD5E1;">
              🔵 <b>{n_clusters}</b> demand clusters detected &nbsp;|&nbsp;
              🔴 <b>{n_uncovered}</b> without nearby coverage
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")

    # Expansion Recommendations Table
    st.markdown('<div class="section-header">🏆 Ranked Expansion Candidates</div>',
                unsafe_allow_html=True)
    render_recommendations(recommendations)

    # Export
    st.markdown("---")
    st.markdown('<div class="section-header">📤 Export Report</div>', unsafe_allow_html=True)
    st.markdown(
        "Generate a full PDF + HTML + CSV report with executive summary, "
        "all 7 map views, ranked recommendations, and data quality appendix."
    )
    if st.button("🚀 Generate & Export Report", key="export_btn"):
        handle_export(recommendations, filtered_regions, filtered_sales, locations, filters)

    # Footer
    st.markdown("""
    <div style="text-align:center; color:#334155; font-size:0.78em; margin-top:48px;
                padding-top:16px; border-top:1px solid #1E293B;">
      GeoExpand · Geospatial Data Analysis System · Built with Streamlit + Folium
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
