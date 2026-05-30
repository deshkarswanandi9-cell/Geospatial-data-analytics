"""
generate_synthetic_data.py
Generates realistic synthetic CSV data for the geospatial analysis system.
Run once: python generate_synthetic_data.py
"""

import os
import numpy as np
import pandas as pd
import yaml
from pathlib import Path


def load_config():
    """Load master configuration from config.yaml."""
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Metro cluster definitions — (lat, lon, city, region, country, weight)
# ---------------------------------------------------------------------------
METRO_CLUSTERS = [
    # North America
    (40.71,  -74.01,  "New York",        "New York",        "US", 0.08),
    (34.05,  -118.24, "Los Angeles",     "California",      "US", 0.07),
    (41.85,  -87.65,  "Chicago",         "Illinois",        "US", 0.05),
    (29.76,  -95.37,  "Houston",         "Texas",           "US", 0.04),
    (33.45,  -112.07, "Phoenix",         "Arizona",         "US", 0.03),
    (19.43,  -99.13,  "Mexico City",     "CDMX",            "MX", 0.03),
    (43.65,  -79.38,  "Toronto",         "Ontario",         "CA", 0.03),
    # South America
    (-23.55, -46.63,  "Sao Paulo",       "Sao Paulo",       "BR", 0.05),
    (-34.61, -58.38,  "Buenos Aires",    "Buenos Aires",    "AR", 0.02),
    (-12.04, -77.03,  "Lima",            "Lima",            "PE", 0.02),
    # Europe
    (51.51,   -0.13,  "London",          "England",         "GB", 0.05),
    (48.85,    2.35,  "Paris",           "Île-de-France",   "FR", 0.04),
    (52.52,   13.41,  "Berlin",          "Berlin",          "DE", 0.03),
    (40.42,   -3.70,  "Madrid",          "Madrid",          "ES", 0.02),
    (45.46,    9.19,  "Milan",           "Lombardy",        "IT", 0.02),
    (59.33,   18.07,  "Stockholm",       "Stockholm",       "SE", 0.01),
    (52.37,    4.90,  "Amsterdam",       "North Holland",   "NL", 0.01),
    # Asia
    (35.69,  139.69,  "Tokyo",           "Kanto",           "JP", 0.06),
    (31.23,  121.47,  "Shanghai",        "Shanghai",        "CN", 0.06),
    (39.91,  116.39,  "Beijing",         "Beijing",         "CN", 0.05),
    (28.61,   77.21,  "New Delhi",       "Delhi",           "IN", 0.04),
    (19.08,   72.88,  "Mumbai",          "Maharashtra",     "IN", 0.04),
    (1.35,   103.82,  "Singapore",       "Singapore",       "SG", 0.02),
    (10.82,  106.63,  "Ho Chi Minh",     "Southeast Asia",  "VN", 0.02),
    (3.14,   101.69,  "Kuala Lumpur",    "Southeast Asia",  "MY", 0.01),
    (13.75,  100.52,  "Bangkok",         "Southeast Asia",  "TH", 0.02),
    (-6.21,  106.85,  "Jakarta",         "Southeast Asia",  "ID", 0.02),
    # Middle East & Africa
    (25.20,   55.27,  "Dubai",           "UAE",             "AE", 0.02),
    (-26.20,  28.04,  "Johannesburg",    "Gauteng",         "ZA", 0.01),
    (-33.87,  151.21, "Sydney",          "New South Wales", "AU", 0.02),
]

PRODUCT_CATEGORIES = ["Electronics", "Apparel", "Home & Garden", "Health & Beauty",
                       "Food & Beverage", "Industrial", "Software", "Professional Services"]
CHANNELS  = ["online", "retail", "partner", "direct"]
SEGMENTS  = ["B2B", "B2C", "Enterprise"]
LOC_TYPES = ["store", "warehouse", "office", "partner"]
MATURITIES = ["emerging", "growing", "mature", "declining"]


def _cluster_weights(clusters):
    weights = np.array([c[5] for c in clusters])
    return weights / weights.sum()


def generate_sales(n: int, rng: np.random.Generator, date_start: str, date_end: str) -> pd.DataFrame:
    """Generate n synthetic sales transaction records with realistic clustering."""
    clusters = METRO_CLUSTERS
    w = _cluster_weights(clusters)
    chosen = rng.choice(len(clusters), size=n, p=w)

    dates = pd.date_range(date_start, date_end, freq="D")
    # Add monthly seasonality: Q4 boost
    month_weights = np.array([0.6, 0.6, 0.8, 0.8, 0.9, 0.9, 0.9, 1.0, 1.0, 1.1, 1.3, 1.5])
    date_pool = []
    for d in dates:
        date_pool.extend([d] * int(month_weights[d.month - 1] * 10))
    date_idx = rng.integers(0, len(date_pool), n)
    sale_dates = [date_pool[i].strftime("%Y-%m-%d") for i in date_idx]

    records = []
    for i, ci in enumerate(chosen):
        c = clusters[ci]
        lat  = c[0] + rng.normal(0, 1.5)
        lon  = c[1] + rng.normal(0, 1.5)
        lat  = float(np.clip(lat, -89.9, 89.9))
        lon  = float(np.clip(lon, -179.9, 179.9))
        rev  = float(np.abs(rng.lognormal(mean=6.5, sigma=1.2)))
        units = int(max(1, rng.integers(1, 30)))
        records.append({
            "transaction_id":    f"TXN-{i+1:06d}",
            "date":              sale_dates[i],
            "lat":               round(lat, 6),
            "lon":               round(lon, 6),
            "city":              c[2],
            "region":            c[3],
            "country":           c[4],
            "revenue":           round(rev, 2),
            "units_sold":        units,
            "product_category":  rng.choice(PRODUCT_CATEGORIES),
            "channel":           rng.choice(CHANNELS),
            "customer_segment":  rng.choice(SEGMENTS),
        })
    return pd.DataFrame(records)


def generate_locations(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Generate n synthetic existing business locations."""
    clusters = METRO_CLUSTERS
    w = _cluster_weights(clusters)
    chosen = rng.choice(len(clusters), size=n, p=w)
    records = []
    for i, ci in enumerate(chosen):
        c = clusters[ci]
        lat = c[0] + rng.normal(0, 0.5)
        lon = c[1] + rng.normal(0, 0.5)
        opened = pd.Timestamp("2018-01-01") + pd.Timedelta(days=int(rng.integers(0, 2000)))
        records.append({
            "location_id":      f"LOC-{i+1:04d}",
            "name":             f"{c[2]} {rng.choice(['Hub', 'Centre', 'Branch', 'Office', 'Store'])} {i+1}",
            "lat":              round(float(np.clip(lat, -89.9, 89.9)), 6),
            "lon":              round(float(np.clip(lon, -179.9, 179.9)), 6),
            "city":             c[2],
            "region":           c[3],
            "country":          c[4],
            "type":             rng.choice(LOC_TYPES),
            "opened_date":      opened.strftime("%Y-%m-%d"),
            "monthly_capacity": int(rng.integers(50_000, 2_000_000)),
            "headcount":        int(rng.integers(5, 500)),
        })
    return pd.DataFrame(records)


def generate_market_potential(rng: np.random.Generator) -> pd.DataFrame:
    """Generate market potential rows for every unique region."""
    region_data = {(c[3], c[4]) for c in METRO_CLUSTERS}
    records = []
    for region, country in sorted(region_data):
        records.append({
            "region":                  region,
            "country":                 country,
            "total_addressable_market": int(rng.integers(50_000_000, 5_000_000_000)),
            "population":              int(rng.integers(500_000, 35_000_000)),
            "gdp_per_capita":          int(rng.integers(3_000, 80_000)),
            "competitor_count":        int(rng.integers(0, 25)),
            "market_maturity":         rng.choice(MATURITIES, p=[0.2, 0.35, 0.35, 0.10]),
            "data_year":               2023,
        })
    return pd.DataFrame(records)


def main():
    cfg = load_config()
    s   = cfg["synthetic"]
    rng = np.random.default_rng(s["random_state"])

    out_dir = Path(cfg["paths"]["synthetic_data"])
    out_dir.mkdir(parents=True, exist_ok=True)
    Path("data/raw").mkdir(parents=True, exist_ok=True)
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("data/reports").mkdir(parents=True, exist_ok=True)

    print(f"Generating {s['n_sales']} sales records...")
    sales = generate_sales(s["n_sales"], rng, s["date_start"], s["date_end"])
    sales.to_csv(out_dir / "sales_data.csv", index=False)
    print(f"  [OK] {len(sales)} rows -> {out_dir}/sales_data.csv")

    print(f"Generating {s['n_locations']} location records...")
    locs = generate_locations(s["n_locations"], rng)
    locs.to_csv(out_dir / "locations.csv", index=False)
    print(f"  [OK] {len(locs)} rows -> {out_dir}/locations.csv")

    print("Generating market potential records...")
    mkt = generate_market_potential(rng)
    mkt.to_csv(out_dir / "market_potential.csv", index=False)
    print(f"  [OK] {len(mkt)} rows -> {out_dir}/market_potential.csv")

    print("\n[DONE] Synthetic data generation complete.")


if __name__ == "__main__":
    main()
