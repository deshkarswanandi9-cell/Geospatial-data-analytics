# Geospatial Data Analysis for Business Expansion

> **End-to-end geospatial intelligence system** — identify opportunity gaps, visualise sales geography, and rank expansion candidates.

---

## 🚀 Quick Start (3 commands)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate synthetic data
python generate_synthetic_data.py

# 3. Launch dashboard
streamlit run dashboard/app.py
```

Open your browser at **http://localhost:8501** — the dashboard loads automatically.

---

## 📁 Project Structure

```
geospatial_analysis/
├── README.md                    # This file
├── requirements.txt             # All pinned dependencies
├── Dockerfile                   # Container deployment
├── config.yaml                  # All tunable parameters (no magic numbers in code)
├── generate_synthetic_data.py   # One-shot synthetic data generator
│
├── data/
│   ├── raw/                     # Drop your real CSVs here
│   ├── processed/               # Cleaned datasets + quality_report.csv
│   ├── synthetic/               # Auto-generated sample data
│   └── reports/                 # Exported PDF/HTML/CSV reports
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py           # CSV ingestion + validation
│   ├── preprocessor.py          # Cleaning, merging, nearest-location distance
│   ├── analyzer.py              # Opportunity Index formula + gap detection
│   ├── visualizer.py            # 7 Folium map layer generators
│   ├── clusterer.py             # DBSCAN hotspot detection (haversine)
│   └── reporter.py              # PDF/HTML/CSV export engine
│
├── dashboard/
│   └── app.py                   # Streamlit dashboard (single entry point)
│
└── tests/
    └── test_analyzer.py         # Unit tests for scoring logic
```

---

## 📊 Dashboard Features

### 7 Interactive Map Layers
| # | Layer | Description |
|---|-------|-------------|
| 1 | **Revenue Heatmap** | Choropleth by region shaded by 12-month rolling revenue |
| 2 | **Transaction Density** | KDE heatmap of individual transaction locations |
| 3 | **Existing Footprint** | Circle markers sized by monthly capacity |
| 4 | **Opportunity Index** | Choropleth 0–100 OI score per region |
| 5 | **Gap Analysis Overlay** | Red = OI > threshold AND no location within radius |
| 6 | **Cluster Map** | DBSCAN demand clusters, each a distinct colour |
| 7 | **Competitor Density** | Competitor count choropleth + our locations |

### Filters & Controls
- 📅 **Date range slider** — filter to any time window
- 🏷️ **Product category** multi-select
- 👥 **Customer segment** (B2B / B2C / Enterprise / All)
- 🌍 **Country / Region** dropdown
- 🎯 **Opportunity threshold** slider (default OI ≥ 60)
- 📏 **Gap radius** slider (default 100km from nearest location)
- 🔢 **Top-N** expansion candidates (default 10)

---

## 🔢 Opportunity Index Formula

```
OI = (TAM_share × 0.35) + (demand_density × 0.25)
   + (competition_gap × 0.20) + (growth_trend × 0.15)
   + (accessibility × 0.05)

All components normalised 0–1 before weighting. Final OI × 100 → range 0–100.
```

| Component | Weight | Definition |
|-----------|--------|------------|
| TAM Share | 35% | Region TAM ÷ total TAM (normalised) |
| Demand Density | 25% | Log-scaled transactions per region (normalised) |
| Competition Gap | 20% | 1 − (competitor_count / max_competitors) |
| Growth Trend | 15% | OLS slope of 12-month monthly revenue (normalised) |
| Accessibility | 5% | Inverse of mean distance to nearest location (normalised) |

---

## 📂 Using Your Own Data

Drop your CSVs into `data/raw/` following these schemas:

### `sales_data.csv`
| Column | Type | Notes |
|--------|------|-------|
| transaction_id | STRING | Unique ID |
| date | DATE (YYYY-MM-DD) | |
| lat / lon | FLOAT | WGS84, decimal degrees |
| city / region / country | STRING | ISO 3166-1 alpha-2 country |
| revenue | FLOAT | USD |
| units_sold | INTEGER | |
| product_category | STRING | |
| channel | STRING | online / retail / partner / direct |
| customer_segment | STRING | B2B / B2C / Enterprise |

### `locations.csv`
| Column | Type | Notes |
|--------|------|-------|
| location_id | STRING | Unique ID |
| name | STRING | Human-readable name |
| lat / lon | FLOAT | WGS84 |
| city / region / country | STRING | |
| type | STRING | store / warehouse / office / partner |
| opened_date | DATE | |
| monthly_capacity | FLOAT | USD/month |
| headcount | INTEGER | |

### `market_potential.csv`
| Column | Type | Notes |
|--------|------|-------|
| region | STRING | Must match `region` in sales_data |
| total_addressable_market | FLOAT | USD |
| population | INTEGER | |
| gdp_per_capita | FLOAT | USD |
| competitor_count | INTEGER | |
| market_maturity | STRING | emerging / growing / mature / declining |
| data_year | INTEGER | |

---

## ⚙️ Configuration

All tunable parameters live in [`config.yaml`](config.yaml) — no magic numbers in code:

```yaml
opportunity_index:
  weights:
    tam_share: 0.35
    demand_density: 0.25
    competition_gap: 0.20
    growth_trend: 0.15
    accessibility: 0.05
  gap_threshold: 60
  gap_radius_km: 100
  capture_rate: 0.03      # 3% TAM capture for revenue uplift estimate

clustering:
  eps_km: 50              # DBSCAN neighbourhood radius
  min_samples: 10         # Min points to form a cluster
```

---

## 🧪 Running Tests

```bash
python -m pytest tests/ -v
```

Expected output:
```
tests/test_analyzer.py::TestMinmax::test_normal_range         PASSED
tests/test_analyzer.py::TestTamShare::test_highest_tam_...    PASSED
tests/test_analyzer.py::TestComputeOpportunityIndex::...      PASSED
... (25+ tests)
```

---

## 🐳 Docker Deployment

```bash
docker build -t geoexpand .
docker run -p 8501:8501 geoexpand
```

---

## 📤 Export Report

Click **Generate & Export Report** in the dashboard to produce:
- 📄 **PDF** — executive summary, all 7 map images, ranked table, quality appendix
- 🌐 **HTML** — standalone dark-themed report
- 📊 **CSV** — ranked expansion candidates table

Reports are saved to `data/reports/` with timestamps.

---

## 🔧 Troubleshooting

| Issue | Fix |
|-------|-----|
| `FileNotFoundError: Cannot find sales_data.csv` | Run `python generate_synthetic_data.py` |
| `ModuleNotFoundError: geopandas` | Run `pip install -r requirements.txt` |
| Map tiles not loading | Check internet; tiles use OpenStreetMap (no API key needed) |
| Dashboard slow on large dataset | Reduce `n_sales` in `config.yaml` > `synthetic` section |
| PDF export fails | Ensure `reportlab` is installed: `pip install reportlab` |

---

## 📋 Key Constraints (as per spec)

- ✅ All coordinates use **WGS84 (EPSG:4326)**
- ✅ Maps work **offline** — OpenStreetMap tiles, no API keys
- ✅ Launch with single command: `streamlit run dashboard/app.py`
- ✅ All monetary values in **USD** with locale-aware formatting
- ✅ All config values in **config.yaml** — no magic numbers in code
- ✅ Missing lat/lon handled gracefully — dropped with logged warning
- ✅ Code is **PEP8-compliant** with docstrings on every function

---

*Built with Python 3.11 · Streamlit · Folium · Pandas · GeoPandas · Scikit-learn · ReportLab*
