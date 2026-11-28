"""Feature engineering for FMV/Price-Decay and Discrete-Time Survival models."""

from __future__ import annotations

import numpy as np
import pandas as pd

from resale_engine.data.schema import ListingInput
from resale_engine.data.simulator import get_brand_tier

FMV_CATEGORICAL_COLS = ["category", "brand_tier", "condition"]
FMV_NUMERIC_COLS = [
    "log_msrp",
    "item_age_months",
    "log_age_months",
    "has_original_box",
    "seasonality_index",
]

SURVIVAL_CATEGORICAL_COLS = ["category", "brand_tier", "condition"]
SURVIVAL_NUMERIC_COLS = [
    "day",
    "log_day",
    "price_to_fmv",
    "log_price_to_fmv",
    "price_premium_pct",
    "log_fmv",
    "item_age_months",
    "markdown_count",
    "free_shipping",
    "seller_rating",
    "log_seller_sales",
    "photo_count",
    "log_desc_len",
    "has_original_box",
    "seasonality_index",
]


def listing_to_dataframe(listing: ListingInput) -> pd.DataFrame:
    """Convert a single ListingInput into a 1-row DataFrame."""
    row = listing.to_dict()
    row["brand_tier"] = get_brand_tier(listing.brand)
    return pd.DataFrame([row])


def build_fmv_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build feature matrix for Fair Market Value & Price-Decay estimation."""
    out = pd.DataFrame(index=df.index)
    out["category"] = df["category"].astype(str)
    out["brand_tier"] = df["brand_tier"].astype(str)
    out["condition"] = df["condition"].astype(str)
    out["log_msrp"] = np.log1p(np.maximum(df["msrp"].astype(float), 1.0))
    out["item_age_months"] = np.maximum(df["item_age_months"].astype(float), 0.0)
    out["log_age_months"] = np.log1p(out["item_age_months"])
    out["has_original_box"] = df["has_original_box"].astype(int)
    out["seasonality_index"] = df["seasonality_index"].astype(float)
    return out[FMV_CATEGORICAL_COLS + FMV_NUMERIC_COLS]


def build_person_period_dataset(
    listings_df: pd.DataFrame,
    events_df: pd.DataFrame,
    predicted_fmv: np.ndarray,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Join listing attributes onto daily person-period event rows for discrete-time survival.

    Each row represents (listing_id, day t) while the listing is at risk of selling,
    with target y = 1 if sold on day t else 0. Right-censored listings contribute
    y = 0 rows up through their censoring day without biasing toward sold items.
    """
    static_cols = [
        "listing_id",
        "category",
        "brand_tier",
        "condition",
        "item_age_months",
        "free_shipping",
        "seller_rating",
        "seller_completed_sales",
        "photo_count",
        "description_length",
        "has_original_box",
        "seasonality_index",
    ]
    static = listings_df[static_cols].copy()
    static["pred_fmv"] = np.maximum(predicted_fmv, 5.0)

    merged = events_df.merge(static, on="listing_id", how="inner")
    X = _extract_survival_features(
        merged,
        active_price=merged["active_price"].to_numpy(dtype=float),
        day=merged["day"].to_numpy(dtype=float),
        markdown_count=merged["markdown_count"].to_numpy(dtype=float),
        fmv=merged["pred_fmv"].to_numpy(dtype=float),
    )
    y = merged["sold_today"].to_numpy(dtype=int)
    return X, y


def build_survival_grid_for_listing(
    listing_df: pd.DataFrame,
    pred_fmv: float,
    prices: np.ndarray,
    days: np.ndarray,
    markdown_counts: np.ndarray | None = None,
) -> pd.DataFrame:
    """Build a vectorized (len(prices) * len(days)) feature grid for fast batch hazard scoring."""
    n_p = len(prices)
    n_d = len(days)
    total = n_p * n_d

    # Repeat listing static row `total` times
    repeated = pd.concat([listing_df.iloc[[0]]] * total, ignore_index=True)
    price_grid = np.repeat(prices, n_d)
    day_grid = np.tile(days, n_p)
    if markdown_counts is None:
        md_grid = np.zeros(total, dtype=float)
    else:
        md_grid = np.asarray(markdown_counts, dtype=float)

    fmv_arr = np.full(total, max(float(pred_fmv), 5.0), dtype=float)
    return _extract_survival_features(
        repeated,
        active_price=price_grid,
        day=day_grid,
        markdown_count=md_grid,
        fmv=fmv_arr,
    )


def _extract_survival_features(
    df: pd.DataFrame,
    active_price: np.ndarray,
    day: np.ndarray,
    markdown_count: np.ndarray,
    fmv: np.ndarray,
) -> pd.DataFrame:
    ratio = np.clip(active_price / np.maximum(fmv, 5.0), 0.25, 3.0)
    out = pd.DataFrame(index=df.index)
    out["category"] = df["category"].astype(str)
    out["brand_tier"] = df["brand_tier"].astype(str)
    out["condition"] = df["condition"].astype(str)
    out["day"] = day
    out["log_day"] = np.log1p(day)
    out["price_to_fmv"] = ratio
    out["log_price_to_fmv"] = np.log(ratio)
    out["price_premium_pct"] = ratio - 1.0
    out["log_fmv"] = np.log1p(fmv)
    out["item_age_months"] = np.maximum(df["item_age_months"].astype(float), 0.0)
    out["markdown_count"] = markdown_count
    out["free_shipping"] = df["free_shipping"].astype(int)
    out["seller_rating"] = df["seller_rating"].astype(float)
    out["log_seller_sales"] = np.log1p(np.maximum(df["seller_completed_sales"].astype(float), 0.0))
    out["photo_count"] = df["photo_count"].astype(float)
    out["log_desc_len"] = np.log1p(np.maximum(df["description_length"].astype(float), 1.0))
    out["has_original_box"] = df["has_original_box"].astype(int)
    out["seasonality_index"] = df["seasonality_index"].astype(float)
    return out[SURVIVAL_CATEGORICAL_COLS + SURVIVAL_NUMERIC_COLS]
