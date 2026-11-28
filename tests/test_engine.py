"""End-to-end unit and API integration tests for the Resale Engine."""

from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from resale_engine.api.main import app, set_engine
from resale_engine.data.schema import ListingInput
from resale_engine.data.simulator import (
    augment_mercari_dataframe,
    generate_marketplace_dataset,
)
from resale_engine.models.pipeline import ResaleEngine


@pytest.fixture(scope="module")
def trained_engine() -> ResaleEngine:
    listings_df, events_df = generate_marketplace_dataset(n_listings=2000, seed=7)
    engine = ResaleEngine(random_state=7)
    engine.fit_and_evaluate(listings_df, events_df, test_size=0.2)
    return engine


def test_simulator_has_right_censoring_and_events() -> None:
    listings_df, events_df = generate_marketplace_dataset(n_listings=400, seed=11)
    assert len(listings_df) == 400
    assert len(events_df) > 400
    # Ensure meaningful right-censoring (both sold and unsold listings present)
    sell_rate = listings_df["sold"].mean()
    assert 0.35 < sell_rate < 0.95


def test_mercari_adapter_schema() -> None:
    sample_mercari = pd.DataFrame(
        {
            "category_name": [
                "Electronics/Cell Phones & Accessories/Cell Phones & Smartphones",
                "Men/Shoes/Athletic",
                "Women/Women's Handbags/Totes & Shoppers",
            ],
            "brand_name": ["Apple", "Nike", "Louis Vuitton"],
            "item_condition_id": [2, 3, 2],
            "price": [420.0, 115.0, 950.0],
            "shipping": [1, 0, 1],
            "item_description": ["Great condition unlocked", "Worn twice", "Authentic with dustbag"],
        }
    )
    listings_df, events_df = augment_mercari_dataframe(sample_mercari, seed=123)
    assert len(listings_df) == 3
    assert set(["duration_days", "sold", "final_price", "category"]).issubset(listings_df.columns)
    assert len(events_df) >= 3


def test_model_evaluation_quality(trained_engine: ResaleEngine) -> None:
    m = trained_engine.metrics_
    assert m["fmv_log_r2"] > 0.85
    assert m["fmv_mape_pct"] < 25.0
    assert m["survival_c_index"] > 0.63
    assert 0.0 < m["integrated_brier_score"] < 0.23


def test_price_elasticity_and_bellman_monotonicity(trained_engine: ResaleEngine) -> None:
    base = ListingInput(
        category="Electronics / Smartphones",
        brand="Apple",
        condition="Like New",
        msrp=999.0,
        item_age_months=12.0,
        list_price=550.0,
    )
    cheap = ListingInput(**{**base.to_dict(), "list_price": 420.0})
    expensive = ListingInput(**{**base.to_dict(), "list_price": 850.0})

    res_cheap = trained_engine.analyze_listing(cheap, horizon_days=30)
    res_exp = trained_engine.analyze_listing(expensive, horizon_days=30)

    # Lower price must yield higher 14-day sell probability and higher liquidity score
    assert res_cheap["liquidity"]["prob_sell_14d"] > res_exp["liquidity"]["prob_sell_14d"]
    assert res_cheap["liquidity"]["liquidity_score"] > res_exp["liquidity"]["liquidity_score"]

    # Dynamic markdown schedule must be non-increasing and beat or match static optimal EV
    opt = trained_engine.optimize_listing(base, horizon_days=30)["optimization"]
    path = opt["dynamic_markdown_policy"]["daily_price_path"]
    assert all(path[i] >= path[i + 1] for i in range(len(path) - 1))
    assert opt["dynamic_markdown_policy"]["expected_net_revenue"] >= (
        opt["static_optimal_policy"]["expected_net_revenue"] - 1e-6
    )


def test_fastapi_endpoints(trained_engine: ResaleEngine) -> None:
    set_engine(trained_engine)
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["model_ready"] is True

    r_meta = client.get("/metadata")
    assert r_meta.status_code == 200
    assert "Electronics / Smartphones" in r_meta.json()["categories"]

    r_metrics = client.get("/metrics")
    assert r_metrics.status_code == 200
    assert "survival_c_index" in r_metrics.json()["metrics"]

    payload = {
        "listing": {
            "category": "Sneakers & Streetwear",
            "brand": "Jordan",
            "condition": "Like New",
            "msrp": 220.0,
            "item_age_months": 8.0,
            "list_price": 195.0,
        },
        "horizon_days": 30,
    }
    r_analyze = client.post("/analyze", json=payload)
    assert r_analyze.status_code == 200
    body = r_analyze.json()
    assert body["valuation"]["fmv"] > 0
    assert len(body["liquidity"]["curve"]) == 30

    r_opt = client.post("/optimize", json=payload)
    assert r_opt.status_code == 200
    opt_body = r_opt.json()["optimization"]
    assert len(opt_body["dynamic_markdown_policy"]["markdown_schedule"]) >= 1
