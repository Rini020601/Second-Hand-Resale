"""Right-censored Discrete-Time Survival & Liquidity Model.

Models the daily sale hazard h(t | price, X) using person-period expansion so that
unsold/active right-censored listings contribute unbiased exposure without selection bias.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from resale_engine.config import DEFAULT_MAX_HORIZON_DAYS
from resale_engine.data.features import (
    SURVIVAL_CATEGORICAL_COLS,
    SURVIVAL_NUMERIC_COLS,
    build_person_period_dataset,
    build_survival_grid_for_listing,
    listing_to_dataframe,
)
from resale_engine.data.schema import ListingInput


def compute_concordance_index(
    durations: np.ndarray,
    events: np.ndarray,
    risk_scores: np.ndarray,
) -> float:
    """Compute Harrell's Concordance Index (C-index) for right-censored survival data.

    Higher `risk_scores` should correspond to faster sales (shorter duration).
    """
    n = len(durations)
    concordant = 0.0
    permissible = 0.0

    # Vectorized over event indices for fast exact calculation
    event_indices = np.where(events == 1)[0]
    for i in event_indices:
        t_i = durations[i]
        r_i = risk_scores[i]
        # Comparable j: observed duration strictly greater than t_i
        mask = durations > t_i
        if not np.any(mask):
            continue
        r_j = risk_scores[mask]
        permissible += float(len(r_j))
        concordant += float(np.sum(r_i > r_j)) + 0.5 * float(np.sum(r_i == r_j))

    if permissible == 0:
        return 0.5
    return float(concordant / permissible)


def compute_brier_score_at_day(
    durations: np.ndarray,
    events: np.ndarray,
    pred_sale_prob_at_t: np.ndarray,
    horizon_day: int,
) -> float:
    """Compute Brier score at `horizon_day` over listings with known status by `horizon_day`."""
    # Known sold by horizon_day: event == 1 and duration <= horizon_day
    # Known unsold by horizon_day: duration > horizon_day
    known_sold = (events == 1) & (durations <= horizon_day)
    known_unsold = durations > horizon_day
    valid = known_sold | known_unsold
    if not np.any(valid):
        return float("nan")
    y_true = known_sold[valid].astype(float)
    y_prob = pred_sale_prob_at_t[valid]
    return float(np.mean((y_prob - y_true) ** 2))


class LiquiditySurvivalModel:
    """Discrete-time hazard model predicting daily sale probabilities and liquidity curves."""

    def __init__(
        self,
        max_horizon_days: int = DEFAULT_MAX_HORIZON_DAYS,
        random_state: int = 42,
    ) -> None:
        self.max_horizon_days = max_horizon_days
        self.random_state = random_state
        self.pipeline: Pipeline | None = None

    def fit(
        self,
        listings_df: pd.DataFrame,
        events_df: pd.DataFrame,
        predicted_fmv: np.ndarray,
    ) -> "LiquiditySurvivalModel":
        """Fit daily hazard classifier on person-period survival records."""
        X, y = build_person_period_dataset(listings_df, events_df, predicted_fmv)

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "cat",
                    OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                    SURVIVAL_CATEGORICAL_COLS,
                ),
                ("num", "passthrough", SURVIVAL_NUMERIC_COLS),
            ]
        )

        clf = HistGradientBoostingClassifier(
            max_iter=220,
            learning_rate=0.05,
            max_depth=6,
            min_samples_leaf=40,
            l2_regularization=1.5,
            categorical_features=list(range(len(SURVIVAL_CATEGORICAL_COLS))),
            random_state=self.random_state,
        )

        self.pipeline = Pipeline([("prep", preprocessor), ("clf", clf)])
        self.pipeline.fit(X, y)
        return self

    def predict_hazard_matrix(
        self,
        listing: ListingInput,
        pred_fmv: float,
        prices: np.ndarray,
        horizon_days: int = 30,
        markdown_count: int = 0,
    ) -> np.ndarray:
        """Predict hazard matrix of shape (len(prices), horizon_days).

        Entry [i, t-1] is P(sell on day t | unsold through day t-1, price=prices[i], X).
        """
        if self.pipeline is None:
            raise RuntimeError("LiquiditySurvivalModel must be fitted first.")

        listing_df = listing_to_dataframe(listing)
        days = np.arange(1, horizon_days + 1, dtype=float)
        md_grid = np.full(len(prices) * len(days), float(markdown_count), dtype=float)
        X_grid = build_survival_grid_for_listing(
            listing_df=listing_df,
            pred_fmv=pred_fmv,
            prices=np.asarray(prices, dtype=float),
            days=days,
            markdown_counts=md_grid,
        )
        probs = self.pipeline.predict_proba(X_grid)[:, 1]
        probs = np.clip(probs, 1e-4, 0.85)
        return probs.reshape(len(prices), horizon_days)

    def predict_survival_profile(
        self,
        listing: ListingInput,
        pred_fmv: float,
        price: float | None = None,
        horizon_days: int = 30,
    ) -> dict:
        """Compute full survival curve, cumulative sell probabilities, and Liquidity Score."""
        target_price = float(listing.list_price if price is None else price)
        hazards = self.predict_hazard_matrix(
            listing=listing,
            pred_fmv=pred_fmv,
            prices=np.array([target_price]),
            horizon_days=horizon_days,
        )[0]

        survival = np.cumprod(1.0 - hazards)
        cum_sale = 1.0 - survival

        # Restricted mean time to sell (RMST) over [1..horizon_days]
        # E[min(T, H)] = sum_{t=0}^{H-1} S(t) where S(0) = 1.0
        s_with_zero = np.concatenate(([1.0], survival[:-1]))
        rmst_days = float(np.sum(s_with_zero))

        # Median days to sell (first day where cumulative sale prob >= 0.5)
        crossed = np.where(cum_sale >= 0.5)[0]
        median_days = int(crossed[0] + 1) if len(crossed) > 0 else None

        p7 = float(cum_sale[min(6, horizon_days - 1)])
        p14 = float(cum_sale[min(13, horizon_days - 1)])
        p30 = float(cum_sale[min(29, horizon_days - 1)])

        # Composite Liquidity Score (0-100): emphasizes fast turnover + 30d clearance
        liquidity_score = round(float(np.clip((0.40 * p7 + 0.35 * p14 + 0.25 * p30) * 100.0, 0.0, 100.0)), 1)

        if liquidity_score >= 70:
            tier = "High Liquidity"
        elif liquidity_score >= 42:
            tier = "Moderate Liquidity"
        else:
            tier = "Low Liquidity (Stale Risk)"

        curve = [
            {
                "day": int(d + 1),
                "daily_hazard": round(float(hazards[d]), 4),
                "survival_prob": round(float(survival[d]), 4),
                "cumulative_sale_prob": round(float(cum_sale[d]), 4),
            }
            for d in range(horizon_days)
        ]

        return {
            "price": round(target_price, 2),
            "price_to_fmv_ratio": round(target_price / max(pred_fmv, 5.0), 3),
            "liquidity_score": liquidity_score,
            "liquidity_tier": tier,
            "prob_sell_7d": round(p7, 4),
            "prob_sell_14d": round(p14, 4),
            "prob_sell_30d": round(p30, 4),
            "expected_days_to_sell_rmst": round(rmst_days, 1),
            "median_days_to_sell": median_days,
            "curve": curve,
        }

    def evaluate(
        self,
        test_listings_df: pd.DataFrame,
        test_pred_fmv: np.ndarray,
        eval_days: tuple[int, ...] = (7, 14, 30),
    ) -> dict[str, float]:
        """Evaluate survival calibration and discrimination on held-out right-censored listings."""
        if self.pipeline is None:
            raise RuntimeError("LiquiditySurvivalModel must be fitted first.")

        max_d = max(eval_days)
        n = len(test_listings_df)
        days = np.arange(1, max_d + 1, dtype=float)

        # Build batched feature matrix for all test listings across days 1..max_d at initial list_price
        rep_idx = np.repeat(np.arange(n), max_d)
        expanded = test_listings_df.iloc[rep_idx].reset_index(drop=True)
        day_col = np.tile(days, n)
        fmv_col = np.repeat(test_pred_fmv, max_d)
        price_col = expanded["list_price"].to_numpy(dtype=float)
        md_col = np.zeros(len(expanded), dtype=float)

        from resale_engine.data.features import _extract_survival_features

        X_eval = _extract_survival_features(
            expanded,
            active_price=price_col,
            day=day_col,
            markdown_count=md_col,
            fmv=fmv_col,
        )
        hazards = np.clip(self.pipeline.predict_proba(X_eval)[:, 1], 1e-4, 0.85).reshape(n, max_d)
        survival = np.cumprod(1.0 - hazards, axis=1)
        cum_sale = 1.0 - survival

        durations = test_listings_df["duration_days"].to_numpy(dtype=float)
        events = test_listings_df["sold"].to_numpy(dtype=int)

        # Risk score = predicted 14-day sale probability (higher = faster expected sale)
        risk_scores = cum_sale[:, min(13, max_d - 1)]
        c_index = compute_concordance_index(durations, events, risk_scores)

        metrics: dict[str, float] = {"survival_c_index": round(c_index, 4)}
        brier_values = []
        for d in eval_days:
            bs = compute_brier_score_at_day(durations, events, cum_sale[:, d - 1], d)
            metrics[f"brier_day_{d}"] = round(bs, 4)
            if not np.isnan(bs):
                brier_values.append(bs)
        metrics["integrated_brier_score"] = round(float(np.mean(brier_values)), 4)
        return metrics
