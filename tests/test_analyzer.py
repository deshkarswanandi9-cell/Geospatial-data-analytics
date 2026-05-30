"""
tests/test_analyzer.py
Unit tests for the Opportunity Index scoring logic.
Run: python -m pytest tests/ -v
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Make src importable
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.analyzer import (
    _accessibility,
    _competition_gap,
    _demand_density,
    _growth_trend,
    _minmax,
    _tam_share,
    build_recommendations,
    compute_opportunity_index,
    find_gaps,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_region_df():
    """Minimal region DataFrame for testing."""
    return pd.DataFrame({
        "region": ["Alpha", "Beta", "Gamma", "Delta"],
        "country": ["US", "US", "GB", "JP"],
        "total_addressable_market": [1_000_000, 5_000_000, 2_500_000, 500_000],
        "transaction_count":        [100,        800,        300,        20],
        "competitor_count":         [2,          10,         5,          1],
        "mean_nearest_km":          [50.0,       200.0,      120.0,      350.0],
        "total_revenue":            [50_000,     400_000,    150_000,    10_000],
        "revenue_12m":              [50_000,     400_000,    150_000,    10_000],
        "mean_lat":                 [40.0,       34.0,       51.5,       35.7],
        "mean_lon":                 [-74.0,      -118.0,     -0.1,       139.7],
        "existing_location_count":  [1,          3,          1,          0],
        "market_maturity":          ["growing", "mature", "growing", "emerging"],
        "nearest_loc_name":         ["NYC Hub", "LA Hub", "London Hub", "—"],
        "monthly_revenue_series": [
            {"2023-01": 4000, "2023-02": 4500, "2023-03": 5000, "2023-04": 5200},
            {"2023-01": 30000, "2023-02": 32000, "2023-03": 35000, "2023-04": 38000},
            {"2023-01": 12000, "2023-02": 11000, "2023-03": 13000, "2023-04": 12500},
            {"2023-01": 800, "2023-02": 900, "2023-03": 750},
        ],
    })


@pytest.fixture
def sample_locations():
    """Minimal locations DataFrame for testing."""
    return pd.DataFrame({
        "location_id": ["LOC-001", "LOC-002"],
        "name": ["NYC Hub", "LA Hub"],
        "lat": [40.71, 34.05],
        "lon": [-74.01, -118.24],
        "city": ["New York", "Los Angeles"],
        "region": ["Alpha", "Beta"],
        "country": ["US", "US"],
        "type": ["store", "store"],
        "opened_date": ["2020-01-01", "2019-06-01"],
        "monthly_capacity": [500_000, 800_000],
        "headcount": [50, 80],
    })


# ---------------------------------------------------------------------------
# _minmax tests
# ---------------------------------------------------------------------------

class TestMinmax:
    def test_normal_range(self):
        s = pd.Series([0.0, 5.0, 10.0])
        result = _minmax(s)
        assert result.min() == pytest.approx(0.0)
        assert result.max() == pytest.approx(1.0)

    def test_constant_returns_half(self):
        s = pd.Series([7.0, 7.0, 7.0])
        result = _minmax(s)
        assert (result == 0.5).all()

    def test_single_element(self):
        s = pd.Series([42.0])
        result = _minmax(s)
        assert result.iloc[0] == 0.5

    def test_negative_values(self):
        s = pd.Series([-10.0, 0.0, 10.0])
        result = _minmax(s)
        assert result.min() == pytest.approx(0.0)
        assert result.max() == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Component tests
# ---------------------------------------------------------------------------

class TestTamShare:
    def test_returns_series_length(self, sample_region_df):
        result = _tam_share(sample_region_df)
        assert len(result) == len(sample_region_df)

    def test_values_between_0_and_1(self, sample_region_df):
        result = _tam_share(sample_region_df)
        assert (result >= 0).all() and (result <= 1).all()

    def test_highest_tam_gets_highest_score(self, sample_region_df):
        result = _tam_share(sample_region_df)
        # Beta has highest TAM (5M) → should have highest score
        beta_idx = sample_region_df[sample_region_df["region"] == "Beta"].index[0]
        assert result.iloc[beta_idx] == result.max()

    def test_zero_tam_returns_zero(self):
        df = pd.DataFrame({"total_addressable_market": [0, 0, 0]})
        result = _tam_share(df)
        assert (result == 0).all()


class TestDemandDensity:
    def test_values_between_0_and_1(self, sample_region_df):
        result = _demand_density(sample_region_df)
        assert (result >= 0).all() and (result <= 1).all()

    def test_higher_count_higher_score(self, sample_region_df):
        result = _demand_density(sample_region_df)
        beta_idx  = sample_region_df[sample_region_df["region"] == "Beta"].index[0]
        delta_idx = sample_region_df[sample_region_df["region"] == "Delta"].index[0]
        assert result.iloc[beta_idx] > result.iloc[delta_idx]


class TestCompetitionGap:
    def test_values_between_0_and_1(self, sample_region_df):
        result = _competition_gap(sample_region_df)
        assert (result >= 0).all() and (result <= 1).all()

    def test_lowest_competition_highest_score(self, sample_region_df):
        result = _competition_gap(sample_region_df)
        # Delta has only 1 competitor → should have highest gap score
        delta_idx = sample_region_df[sample_region_df["region"] == "Delta"].index[0]
        assert result.iloc[delta_idx] == result.max()

    def test_zero_competitors_all_regions(self):
        df = pd.DataFrame({"competitor_count": [0, 0, 0]})
        result = _competition_gap(df)
        assert (result == 1.0).all()


class TestGrowthTrend:
    def test_values_between_0_and_1(self, sample_region_df):
        result = _growth_trend(sample_region_df)
        assert (result >= 0).all() and (result <= 1).all()

    def test_positive_trend_higher_than_flat(self):
        df = pd.DataFrame({
            "monthly_revenue_series": [
                {"2023-01": 1000, "2023-02": 2000, "2023-03": 3000},  # strong uptrend
                {"2023-01": 2000, "2023-02": 2000, "2023-03": 2000},  # flat
            ]
        })
        result = _growth_trend(df)
        assert result.iloc[0] > result.iloc[1]

    def test_missing_series_returns_neutral(self):
        df = pd.DataFrame({"monthly_revenue_series": [None, None]})
        result = _growth_trend(df)
        assert len(result) == 2


class TestAccessibility:
    def test_values_between_0_and_1(self, sample_region_df):
        result = _accessibility(sample_region_df)
        assert (result >= 0).all() and (result <= 1).all()

    def test_shorter_distance_higher_score(self, sample_region_df):
        result = _accessibility(sample_region_df)
        # Alpha (50km) should score higher than Delta (350km)
        alpha_idx = sample_region_df[sample_region_df["region"] == "Alpha"].index[0]
        delta_idx = sample_region_df[sample_region_df["region"] == "Delta"].index[0]
        assert result.iloc[alpha_idx] > result.iloc[delta_idx]


# ---------------------------------------------------------------------------
# compute_opportunity_index tests
# ---------------------------------------------------------------------------

class TestComputeOpportunityIndex:
    def test_adds_oi_column(self, sample_region_df):
        result = compute_opportunity_index(sample_region_df)
        assert "opportunity_index" in result.columns

    def test_oi_range_0_to_100(self, sample_region_df):
        result = compute_opportunity_index(sample_region_df)
        assert (result["opportunity_index"] >= 0).all()
        assert (result["opportunity_index"] <= 100).all()

    def test_does_not_modify_input(self, sample_region_df):
        original_cols = list(sample_region_df.columns)
        compute_opportunity_index(sample_region_df)
        assert list(sample_region_df.columns) == original_cols

    def test_component_columns_added(self, sample_region_df):
        result = compute_opportunity_index(sample_region_df)
        for col in ["_tam_share", "_demand_density", "_competition_gap",
                    "_growth_trend", "_accessibility"]:
            assert col in result.columns

    def test_weighted_sum_correct(self, sample_region_df):
        """Verify OI = weighted sum of components × 100."""
        result = compute_opportunity_index(sample_region_df)
        expected = (
            result["_tam_share"]       * 0.35 +
            result["_demand_density"]  * 0.25 +
            result["_competition_gap"] * 0.20 +
            result["_growth_trend"]    * 0.15 +
            result["_accessibility"]   * 0.05
        ) * 100
        pd.testing.assert_series_equal(
            result["opportunity_index"],
            expected.round(2),
            check_names=False,
        )

    def test_single_region(self):
        """Single region should get OI = 50 (all components normalised to 0.5)."""
        df = pd.DataFrame({
            "region": ["Only"], "country": ["US"],
            "total_addressable_market": [1_000_000],
            "transaction_count": [100],
            "competitor_count": [5],
            "mean_nearest_km": [50.0],
            "total_revenue": [50_000],
            "revenue_12m": [50_000],
            "mean_lat": [40.0], "mean_lon": [-74.0],
            "existing_location_count": [1],
            "market_maturity": ["growing"],
            "nearest_loc_name": ["Hub"],
            "monthly_revenue_series": [{"2023-01": 1000}],
        })
        result = compute_opportunity_index(df)
        assert result["opportunity_index"].iloc[0] == pytest.approx(50.0, abs=0.1)


# ---------------------------------------------------------------------------
# find_gaps tests
# ---------------------------------------------------------------------------

class TestFindGaps:
    def test_requires_oi_column(self, sample_region_df):
        with pytest.raises(ValueError, match="compute_opportunity_index"):
            find_gaps(sample_region_df)

    def test_returns_subset(self, sample_region_df):
        df = compute_opportunity_index(sample_region_df)
        gaps = find_gaps(df, oi_threshold=0, radius_km=0)
        assert len(gaps) <= len(df)

    def test_all_meet_threshold_at_zero(self, sample_region_df):
        df = compute_opportunity_index(sample_region_df)
        gaps = find_gaps(df, oi_threshold=0, radius_km=0)
        assert len(gaps) == len(df)

    def test_sorted_descending(self, sample_region_df):
        df = compute_opportunity_index(sample_region_df)
        gaps = find_gaps(df, oi_threshold=0, radius_km=0)
        ois = gaps["opportunity_index"].tolist()
        assert ois == sorted(ois, reverse=True)

    def test_high_threshold_returns_empty(self, sample_region_df):
        df = compute_opportunity_index(sample_region_df)
        gaps = find_gaps(df, oi_threshold=101, radius_km=0)
        assert gaps.empty


# ---------------------------------------------------------------------------
# build_recommendations tests
# ---------------------------------------------------------------------------

class TestBuildRecommendations:
    def test_has_rank_column(self, sample_region_df, sample_locations):
        df   = compute_opportunity_index(sample_region_df)
        recs = build_recommendations(df, sample_locations, top_n=3,
                                     oi_threshold=0, radius_km=0)
        assert "rank" in recs.columns

    def test_top_n_respected(self, sample_region_df, sample_locations):
        df   = compute_opportunity_index(sample_region_df)
        recs = build_recommendations(df, sample_locations, top_n=2,
                                     oi_threshold=0, radius_km=0)
        assert len(recs) <= 2

    def test_rank_starts_at_1(self, sample_region_df, sample_locations):
        df   = compute_opportunity_index(sample_region_df)
        recs = build_recommendations(df, sample_locations, top_n=4,
                                     oi_threshold=0, radius_km=0)
        if not recs.empty:
            assert recs["rank"].iloc[0] == 1

    def test_recommended_type_present(self, sample_region_df, sample_locations):
        df   = compute_opportunity_index(sample_region_df)
        recs = build_recommendations(df, sample_locations, top_n=4,
                                     oi_threshold=0, radius_km=0)
        assert "recommended_type" in recs.columns

    def test_revenue_uplift_calculated(self, sample_region_df, sample_locations):
        df   = compute_opportunity_index(sample_region_df)
        recs = build_recommendations(df, sample_locations, top_n=4,
                                     oi_threshold=0, radius_km=0)
        if "estimated_revenue_uplift" in recs.columns and not recs.empty:
            # Should be ~3% of TAM
            top_region = recs.iloc[0]["region"]
            tam = sample_region_df.loc[
                sample_region_df["region"] == top_region, "total_addressable_market"
            ].iloc[0]
            expected = tam * 0.03
            actual   = recs.iloc[0]["estimated_revenue_uplift"]
            assert actual == pytest.approx(expected, rel=0.01)
