"""Fair Market Value (FMV) estimator and parametric age-based price-decay model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_percentage_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from resale_engine.config import CATEGORY_PROFILES, CONDITION_MULTIPLIERS
from resale_engine.data.features import (
    FMV_CATEGORICAL_COLS,
    FMV_NUMERIC_COLS,
    build_fmv_features,
    listing_to_dataframe,
)
from resale_engine.data.schema import ListingInput


def _exp_decay_curve(age_months: np.ndarray, floor_ratio: float, decay_rate: float) -> np.ndarray:
    """Parametric value retention curve: R(a) = floor + (1 - floor) * exp(-lambda * a)."""
    return floor_ratio + (1.0 - floor_ratio) * np.exp(-decay_rate * age_months)


@dataclass
class CategoryDecayParams:
    category: str
    floor_ratio: float
    monthly_decay_rate: float
    half_life_months: float
    sample_size: int


class PriceDecayModel:
    """Estimates Fair Market Value (FMV) with uncertainty bands and category decay curves."""

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.pipeline: Pipeline | None = None
        self.residual_log_std_: float = 0.12
        self.category_decay_params_: dict[str, CategoryDecayParams] = {}

    def fit(self, listings_df: pd.DataFrame) -> "PriceDecayModel":
        """Fit FMV model on realized sold transactions and estimate category decay curves."""
        sold_df = listings_df[listings_df["sold"] == 1].copy()
        if len(sold_df) < 50:
            raise ValueError("Need at least 50 sold listings to train PriceDecayModel.")

        X = build_fmv_features(sold_df)
        y_log = np.log(np.maximum(sold_df["final_price"].to_numpy(dtype=float), 1.0))

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "cat",
                    OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                    FMV_CATEGORICAL_COLS,
                ),
                ("num", "passthrough", FMV_NUMERIC_COLS),
            ]
        )

        reg = HistGradientBoostingRegressor(
            max_iter=250,
            learning_rate=0.05,
            max_depth=6,
            min_samples_leaf=20,
            l2_regularization=1.0,
            categorical_features=list(range(len(FMV_CATEGORICAL_COLS))),
            random_state=self.random_state,
        )

        self.pipeline = Pipeline([("prep", preprocessor), ("reg", reg)])
        self.pipeline.fit(X, y_log)

        preds_log = self.pipeline.predict(X)
        self.residual_log_std_ = float(np.std(y_log - preds_log))

        self._fit_category_decay_curves(sold_df)
        return self

    def _fit_category_decay_curves(self, sold_df: pd.DataFrame) -> None:
        """Fit parametric exponential depreciation curves per category."""
        self.category_decay_params_ = {}
        cond_mult = sold_df["condition"].map(CONDITION_MULTIPLIERS).fillna(0.72).to_numpy(dtype=float)
        retention = sold_df["final_price"].to_numpy(dtype=float) / np.maximum(
            sold_df["msrp"].to_numpy(dtype=float) * cond_mult, 1.0
        )
        retention = np.clip(retention, 0.05, 1.35)

        work = sold_df[["category", "item_age_months"]].copy()
        work["retention"] = retention

        for cat, grp in work.groupby("category"):
            ages = grp["item_age_months"].to_numpy(dtype=float)
            rets = grp["retention"].to_numpy(dtype=float)
            prof = CATEGORY_PROFILES.get(str(cat))
            default_floor = prof.floor_ratio if prof else 0.25
            default_rate = prof.monthly_decay_rate if prof else 0.02

            try:
                popt, _ = curve_fit(
                    _exp_decay_curve,
                    ages,
                    rets,
                    p0=[default_floor, default_rate],
                    bounds=([0.05, 0.001], [0.85, 0.15]),
                    maxfev=3000,
                )
                floor_est, rate_est = float(popt[0]), float(popt[1])
            except Exception:
                floor_est, rate_est = default_floor, default_rate

            # Time for the depreciable portion (1 - floor) to lose half its value
            half_life = float(np.log(2.0) / max(rate_est, 1e-4))
            self.category_decay_params_[str(cat)] = CategoryDecayParams(
                category=str(cat),
                floor_ratio=round(floor_est, 4),
                monthly_decay_rate=round(rate_est, 5),
                half_life_months=round(half_life, 1),
                sample_size=int(len(grp)),
            )

    def predict_fmv(self, df: pd.DataFrame) -> np.ndarray:
        """Predict Fair Market Value in dollars for a DataFrame of listings."""
        if self.pipeline is None:
            raise RuntimeError("PriceDecayModel must be fitted before calling predict_fmv.")
        X = build_fmv_features(df)
        log_pred = self.pipeline.predict(X)
        # Bias correction for log-normal retransformation (smearing factor)
        smearing = np.exp(0.5 * (self.residual_log_std_ ** 2))
        return np.maximum(np.exp(log_pred) * smearing, 5.0)

    def predict_fmv_with_interval(self, listing: ListingInput) -> dict[str, float]:
        """Predict FMV and 80% valuation interval for a single listing."""
        df = listing_to_dataframe(listing)
        if self.pipeline is None:
            raise RuntimeError("PriceDecayModel must be fitted first.")
        X = build_fmv_features(df)
        log_pred = float(self.pipeline.predict(X)[0])
        z = 1.2816  # 80% prediction band
        smearing = float(np.exp(0.5 * (self.residual_log_std_ ** 2)))
        fmv = max(float(np.exp(log_pred)) * smearing, 5.0)
        low = max(float(np.exp(log_pred - z * self.residual_log_std_)), 4.0)
        high = max(float(np.exp(log_pred + z * self.residual_log_std_)), fmv)
        return {
            "fmv": round(fmv, 2),
            "fmv_low": round(low, 2),
            "fmv_high": round(high, 2),
        }

    def project_value_decay(
        self,
        listing: ListingInput,
        months_ahead: int = 24,
        step_months: int = 2,
    ) -> list[dict[str, float]]:
        """Project how the item's FMV decays over future holding months."""
        base_fmv = self.predict_fmv_with_interval(listing)["fmv"]
        params = self.category_decay_params_.get(listing.category)
        if params is None:
            floor_r, rate = 0.25, 0.02
        else:
            floor_r, rate = params.floor_ratio, params.monthly_decay_rate

        cur_age = float(listing.item_age_months)
        cur_ret = float(_exp_decay_curve(np.array([cur_age]), floor_r, rate)[0])

        curve: list[dict[str, float]] = []
        for m in range(0, months_ahead + 1, step_months):
            fut_age = cur_age + m
            fut_ret = float(_exp_decay_curve(np.array([fut_age]), floor_r, rate)[0])
            ratio = fut_ret / max(cur_ret, 1e-4)
            projected_val = round(base_fmv * ratio, 2)
            curve.append(
                {
                    "months_ahead": int(m),
                    "total_age_months": round(fut_age, 1),
                    "projected_fmv": projected_val,
                    "retention_vs_today_pct": round(ratio * 100.0, 2),
                }
            )
        return curve

    def evaluate(self, test_df: pd.DataFrame) -> dict[str, float]:
        """Evaluate FMV accuracy on held-out sold listings."""
        sold_test = test_df[test_df["sold"] == 1]
        y_true = sold_test["final_price"].to_numpy(dtype=float)
        y_pred = self.predict_fmv(sold_test)
        mape = float(mean_absolute_percentage_error(y_true, y_pred))
        r2 = float(r2_score(np.log(y_true), np.log(y_pred)))
        mae = float(np.mean(np.abs(y_true - y_pred)))
        return {
            "fmv_mape_pct": round(mape * 100.0, 2),
            "fmv_log_r2": round(r2, 4),
            "fmv_mae_usd": round(mae, 2),
        }
