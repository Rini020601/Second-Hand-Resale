"""Unified ResaleEngine pipeline combining valuation, price-decay, survival, and optimization."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from resale_engine.config import (
    DEFAULT_BUNDLE_PATH,
    DEFAULT_MAX_HORIZON_DAYS,
    DEFAULT_METRICS_PATH,
    DEFAULT_PLATFORM_FEE_RATE,
)
from resale_engine.data.schema import ListingInput
from resale_engine.models.optimizer import DynamicMarkdownOptimizer
from resale_engine.models.price_decay import PriceDecayModel
from resale_engine.models.survival import LiquiditySurvivalModel


class ResaleEngine:
    """End-to-end Second-Hand Resale Liquidity & Price-Decay Engine."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.price_decay_model = PriceDecayModel(random_state=random_state)
        self.survival_model = LiquiditySurvivalModel(
            max_horizon_days=DEFAULT_MAX_HORIZON_DAYS,
            random_state=random_state,
        )
        self.optimizer = DynamicMarkdownOptimizer(self.survival_model)
        self.metrics_: dict[str, float] = {}
        self.category_benchmarks_: list[dict] = []

    def fit_and_evaluate(
        self,
        listings_df: pd.DataFrame,
        events_df: pd.DataFrame,
        test_size: float = 0.2,
    ) -> dict[str, float]:
        """Split listings, train FMV + survival models, evaluate, and compute benchmarks."""
        train_ids, test_ids = train_test_split(
            listings_df["listing_id"].to_numpy(),
            test_size=test_size,
            random_state=self.random_state,
            stratify=listings_df["category"],
        )
        train_id_set = set(train_ids.tolist())
        test_id_set = set(test_ids.tolist())

        train_listings = listings_df[listings_df["listing_id"].isin(train_id_set)].reset_index(drop=True)
        test_listings = listings_df[listings_df["listing_id"].isin(test_id_set)].reset_index(drop=True)
        train_events = events_df[events_df["listing_id"].isin(train_id_set)].reset_index(drop=True)

        # 1. Train Fair Market Value & Price-Decay Model
        self.price_decay_model.fit(train_listings)
        train_pred_fmv = self.price_decay_model.predict_fmv(train_listings)
        test_pred_fmv = self.price_decay_model.predict_fmv(test_listings)

        # 2. Train Right-Censored Discrete-Time Survival Model
        self.survival_model.fit(train_listings, train_events, train_pred_fmv)

        # 3. Evaluate on held-out test set
        fmv_metrics = self.price_decay_model.evaluate(test_listings)
        surv_metrics = self.survival_model.evaluate(test_listings, test_pred_fmv)

        self.metrics_ = {
            **fmv_metrics,
            **surv_metrics,
            "train_listings": int(len(train_listings)),
            "test_listings": int(len(test_listings)),
            "train_person_period_rows": int(len(train_events)),
            "censoring_rate_pct": round(float((1.0 - listings_df["sold"].mean()) * 100.0), 2),
        }

        self._compute_category_benchmarks(listings_df)
        return self.metrics_

    def _compute_category_benchmarks(self, listings_df: pd.DataFrame) -> None:
        """Summarize per-category liquidity, median days to sell, and depreciation half-life."""
        rows = []
        for cat, grp in listings_df.groupby("category"):
            sold_grp = grp[grp["sold"] == 1]
            decay_params = self.price_decay_model.category_decay_params_.get(str(cat))
            rows.append(
                {
                    "category": str(cat),
                    "listing_count": int(len(grp)),
                    "sell_through_rate_pct": round(float(grp["sold"].mean() * 100.0), 1),
                    "median_days_to_sell": round(float(sold_grp["duration_days"].median()), 1)
                    if len(sold_grp) > 0
                    else None,
                    "avg_sold_price_usd": round(float(sold_grp["final_price"].mean()), 2)
                    if len(sold_grp) > 0
                    else 0.0,
                    "monthly_decay_rate_pct": round(decay_params.monthly_decay_rate * 100.0, 2)
                    if decay_params
                    else 2.0,
                    "value_half_life_months": decay_params.half_life_months if decay_params else 34.0,
                    "residual_floor_pct": round(decay_params.floor_ratio * 100.0, 1)
                    if decay_params
                    else 25.0,
                }
            )
        self.category_benchmarks_ = sorted(rows, key=lambda r: r["sell_through_rate_pct"], reverse=True)

    def analyze_listing(
        self,
        listing: ListingInput,
        horizon_days: int = 30,
        decay_months_ahead: int = 24,
    ) -> dict:
        """Full valuation, price-decay projection, and survival/liquidity profile for a listing."""
        valuation = self.price_decay_model.predict_fmv_with_interval(listing)
        survival = self.survival_model.predict_survival_profile(
            listing=listing,
            pred_fmv=valuation["fmv"],
            price=listing.list_price,
            horizon_days=horizon_days,
        )
        decay_projection = self.price_decay_model.project_value_decay(
            listing=listing,
            months_ahead=decay_months_ahead,
        )
        cat_decay = self.price_decay_model.category_decay_params_.get(listing.category)

        return {
            "valuation": valuation,
            "liquidity": survival,
            "price_decay_projection": decay_projection,
            "category_decay_params": asdict(cat_decay) if cat_decay else None,
        }

    def optimize_listing(
        self,
        listing: ListingInput,
        horizon_days: int = 30,
        platform_fee_rate: float = DEFAULT_PLATFORM_FEE_RATE,
        shipping_cost: float | None = None,
        daily_holding_cost: float | None = None,
        salvage_ratio: float = 0.55,
        max_markdowns: int = 3,
        markdown_step_days: int = 5,
        target_sell_prob_14d: float = 0.80,
    ) -> dict:
        """Run valuation + Bellman dynamic markdown optimization for a listing."""
        valuation = self.price_decay_model.predict_fmv_with_interval(listing)
        opt = self.optimizer.optimize(
            listing=listing,
            pred_fmv=valuation["fmv"],
            horizon_days=horizon_days,
            platform_fee_rate=platform_fee_rate,
            shipping_cost=shipping_cost,
            daily_holding_cost=daily_holding_cost,
            salvage_ratio=salvage_ratio,
            max_markdowns=max_markdowns,
            markdown_step_days=markdown_step_days,
            target_sell_prob_14d=target_sell_prob_14d,
        )
        return {"valuation": valuation, "optimization": opt}

    def save(
        self,
        bundle_path: Path = DEFAULT_BUNDLE_PATH,
        metrics_path: Path = DEFAULT_METRICS_PATH,
    ) -> None:
        """Persist trained engine bundle and JSON metrics report."""
        bundle_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, bundle_path, compress=3)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        with open(metrics_path, "w", encoding="utf-8") as f:
            json.dump(
                {"metrics": self.metrics_, "category_benchmarks": self.category_benchmarks_},
                f,
                indent=2,
            )

    @classmethod
    def load(cls, bundle_path: Path = DEFAULT_BUNDLE_PATH) -> "ResaleEngine":
        """Load a previously trained ResaleEngine bundle."""
        if not bundle_path.exists():
            raise FileNotFoundError(
                f"Model bundle not found at {bundle_path}. Run `python -m resale_engine.scripts.train` first."
            )
        return joblib.load(bundle_path)
