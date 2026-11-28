"""Multi-category second-hand marketplace & right-censored survival event simulator.

Also provides `augment_mercari_dataframe` to attach a realistic survival/markdown event
layer onto a public Kaggle Mercari Price Suggestion CSV/TSV dataset.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from resale_engine.config import (
    BRAND_TIERS,
    CATEGORY_PROFILES,
    CONDITION_MULTIPLIERS,
    DEFAULT_MAX_HORIZON_DAYS,
)

CONDITION_LIST = list(CONDITION_MULTIPLIERS.keys())
CONDITION_PROBS = np.array([0.12, 0.28, 0.36, 0.18, 0.06])


def get_brand_tier(brand: str) -> str:
    """Return demand tier for a brand name."""
    return BRAND_TIERS.get(brand, "tier_3_long_tail")


def _brand_multipliers(brand_tier: str) -> tuple[float, float]:
    """Return (fmv_multiplier, liquidity_multiplier) for a brand tier."""
    if brand_tier == "tier_1_high_demand":
        return 1.12, 1.32
    if brand_tier == "tier_2_mainstream":
        return 1.00, 1.05
    return 0.86, 0.76


def _simulate_survival_outcomes(
    df: pd.DataFrame,
    true_fmv: np.ndarray,
    rng: np.random.Generator,
    max_horizon_days: int = DEFAULT_MAX_HORIZON_DAYS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate day-by-day listing lifecycle with markdowns and right-censoring.

    Returns:
        listings_df: One row per listing with observed `duration_days`, `sold` (event=1/0),
            `final_price`, `num_markdowns`, and `true_fmv`.
        events_df: Person-period / markdown event log with columns
            `listing_id`, `day`, `active_price`, `markdown_count`, `sold_today`.
    """
    n = len(df)
    duration_days = np.zeros(n, dtype=int)
    sold_flags = np.zeros(n, dtype=int)
    final_prices = np.zeros(n, dtype=float)
    num_markdowns = np.zeros(n, dtype=int)
    censor_reasons = np.empty(n, dtype=object)

    categories = df["category"].to_numpy()
    brand_tiers = df["brand_tier"].to_numpy()
    list_prices = df["list_price"].to_numpy()
    free_shipping = df["free_shipping"].to_numpy()
    seller_rating = df["seller_rating"].to_numpy()
    photo_count = df["photo_count"].to_numpy()
    has_box = df["has_original_box"].to_numpy()
    seasonality = df["seasonality_index"].to_numpy()

    # Right-censoring window: some listings were posted recently (administrative censoring)
    # or sellers delist early if impatient.
    obs_windows = rng.choice(
        [14, 21, 30, 45, max_horizon_days],
        size=n,
        p=[0.08, 0.10, 0.14, 0.16, 0.52],
    )
    seller_markdown_propensity = rng.beta(2.0, 4.5, size=n)

    event_rows: list[tuple[int, int, float, int, int]] = []

    for i in range(n):
        prof = CATEGORY_PROFILES[categories[i]]
        _, brand_liq = _brand_multipliers(brand_tiers[i])
        fmv = max(true_fmv[i], 5.0)
        cur_price = float(list_prices[i])
        md_count = 0
        obs_limit = int(obs_windows[i])

        # Listing-quality liquidity multiplier
        quality_mult = (
            (1.14 if free_shipping[i] else 0.90)
            * (0.82 + 0.04 * (seller_rating[i] - 3.5) * 2.0)
            * (0.86 + 0.035 * min(photo_count[i], 10))
            * (1.07 if has_box[i] else 0.97)
            * seasonality[i]
            * brand_liq
        )
        quality_mult = float(np.clip(quality_mult, 0.45, 2.2))

        sold_day = 0
        for day in range(1, obs_limit + 1):
            # Optional seller markdown on day 8, 16, 28 if still unsold
            if day in (8, 16, 28) and rng.random() < seller_markdown_propensity[i]:
                cut = rng.uniform(0.06, 0.14)
                cur_price = max(round(cur_price * (1.0 - cut), 2), round(fmv * 0.45, 2))
                md_count += 1

            price_ratio = cur_price / fmv
            # Exponential price-elasticity around fair market value (ratio = 1.0)
            price_effect = np.exp(-prof.price_elasticity * (price_ratio - 1.0))
            # Fresh-listing boost + staleness decay + small bump after a markdown
            staleness = np.exp(-prof.staleness_decay * (day - 1))
            markdown_boost = 1.0 + 0.12 * min(md_count, 2)

            daily_hazard = prof.base_daily_hazard * quality_mult * price_effect * staleness * markdown_boost
            daily_hazard = float(np.clip(daily_hazard, 0.001, 0.72))

            did_sell = 1 if rng.random() < daily_hazard else 0
            event_rows.append((i, day, cur_price, md_count, did_sell))

            if did_sell:
                sold_day = day
                break

        if sold_day > 0:
            duration_days[i] = sold_day
            sold_flags[i] = 1
            final_prices[i] = cur_price
            num_markdowns[i] = md_count
            censor_reasons[i] = "sold"
        else:
            duration_days[i] = obs_limit
            sold_flags[i] = 0
            final_prices[i] = cur_price
            num_markdowns[i] = md_count
            censor_reasons[i] = "active_censored" if obs_limit < max_horizon_days else "expired_unsold"

    out = df.copy()
    out["listing_id"] = np.arange(n, dtype=int)
    out["true_fmv"] = np.round(true_fmv, 2)
    out["duration_days"] = duration_days
    out["sold"] = sold_flags
    out["final_price"] = np.round(final_prices, 2)
    out["num_markdowns"] = num_markdowns
    out["censor_reason"] = censor_reasons

    events_df = pd.DataFrame(
        event_rows,
        columns=["listing_id", "day", "active_price", "markdown_count", "sold_today"],
    )
    return out, events_df


def generate_marketplace_dataset(
    n_listings: int = 8000,
    seed: int = 42,
    max_horizon_days: int = DEFAULT_MAX_HORIZON_DAYS,
    save_path: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate a realistic multi-category resale dataset with price decay & survival events."""
    rng = np.random.default_rng(seed)
    cat_names = list(CATEGORY_PROFILES.keys())
    cat_weights = np.array([0.23, 0.18, 0.21, 0.12, 0.13, 0.13])

    categories = rng.choice(cat_names, size=n_listings, p=cat_weights)
    conditions = rng.choice(CONDITION_LIST, size=n_listings, p=CONDITION_PROBS)

    brands = np.empty(n_listings, dtype=object)
    brand_tiers = np.empty(n_listings, dtype=object)
    msrp = np.zeros(n_listings, dtype=float)
    item_age_months = np.zeros(n_listings, dtype=float)
    true_fmv = np.zeros(n_listings, dtype=float)

    free_shipping = rng.random(n_listings) < 0.58
    seller_rating = np.round(np.clip(rng.normal(4.78, 0.24, size=n_listings), 3.4, 5.0), 2)
    seller_sales = rng.negative_binomial(2, 0.05, size=n_listings)
    photo_count = np.clip(rng.poisson(5.2, size=n_listings) + 1, 1, 12)
    description_length = np.clip(rng.lognormal(mean=5.1, sigma=0.65, size=n_listings), 25, 1500).astype(int)
    has_original_box = rng.random(n_listings) < 0.44
    seasonality_index = np.round(rng.uniform(0.86, 1.18, size=n_listings), 3)

    for i in range(n_listings):
        prof = CATEGORY_PROFILES[categories[i]]
        # 82% known brand, 18% long-tail unbranded
        if rng.random() < 0.82:
            b = str(rng.choice(prof.typical_brands))
        else:
            b = "Other / Independent"
        brands[i] = b
        bt = get_brand_tier(b)
        brand_tiers[i] = bt

        lo, hi = prof.msrp_range
        # Log-uniform MSRP distribution across category range
        item_msrp = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        msrp[i] = round(item_msrp, 2)

        age = float(np.clip(rng.exponential(scale=18.0), 0.5, 96.0))
        item_age_months[i] = round(age, 1)

        cond_mult = CONDITION_MULTIPLIERS[conditions[i]]
        brand_fmv_mult, _ = _brand_multipliers(bt)

        # Exponential depreciation toward category floor
        age_factor = prof.floor_ratio + (1.0 - prof.floor_ratio) * np.exp(-prof.monthly_decay_rate * age)
        box_bonus = 1.05 if has_original_box[i] else 0.98
        noise = float(rng.lognormal(mean=0.0, sigma=0.09))

        fmv = item_msrp * age_factor * cond_mult * brand_fmv_mult * box_bonus * noise
        true_fmv[i] = max(round(fmv, 2), 8.0)

    # Sellers typically anchor slightly above FMV (overpricing bias ~ +6%) with wide variance
    pricing_ratio = np.clip(rng.normal(loc=1.06, scale=0.22, size=n_listings), 0.55, 1.85)
    list_price = np.round(np.maximum(true_fmv * pricing_ratio, 6.0), 2)

    base_df = pd.DataFrame(
        {
            "category": categories,
            "brand": brands,
            "brand_tier": brand_tiers,
            "condition": conditions,
            "msrp": msrp,
            "item_age_months": item_age_months,
            "list_price": list_price,
            "free_shipping": free_shipping,
            "seller_rating": seller_rating,
            "seller_completed_sales": seller_sales,
            "photo_count": photo_count,
            "description_length": description_length,
            "has_original_box": has_original_box,
            "seasonality_index": seasonality_index,
        }
    )

    listings_df, events_df = _simulate_survival_outcomes(
        base_df, true_fmv=true_fmv, rng=rng, max_horizon_days=max_horizon_days
    )

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        listings_df.to_csv(save_path, index=False)

    return listings_df, events_df


def augment_mercari_dataframe(
    mercari_df: pd.DataFrame,
    seed: int = 42,
    max_horizon_days: int = DEFAULT_MAX_HORIZON_DAYS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Adapt a Kaggle Mercari Price Suggestion DataFrame into the engine's survival schema.

    Expected Mercari columns: `category_name`, `brand_name`, `item_condition_id` (1-5),
    `price`, `shipping` (0/1), `item_description`.
    """
    rng = np.random.default_rng(seed)
    n = len(mercari_df)
    cond_map = {
        1: "New / Sealed",
        2: "Like New",
        3: "Good",
        4: "Fair",
        5: "Poor / Parts",
    }

    def _map_category(raw: object) -> str:
        text = str(raw).lower()
        if any(k in text for k in ("phone", "cell", "camera", "video game")):
            return "Electronics / Smartphones"
        if any(k in text for k in ("computer", "laptop", "tablet", "pc")):
            return "Laptops & GPUs"
        if any(k in text for k in ("shoe", "sneaker", "athletic", "men/shoes", "women/shoes")):
            return "Sneakers & Streetwear"
        if any(k in text for k in ("handbag", "watch", "luxury", "jewelry")):
            return "Luxury Handbags & Watches"
        if any(k in text for k in ("vintage", "collectible", "toy", "antique")):
            return "Vintage & Collectibles"
        return "Home & Audio Gear"

    categories = mercari_df["category_name"].map(_map_category).to_numpy()
    brands = mercari_df["brand_name"].fillna("Other / Independent").astype(str).to_numpy()
    brand_tiers = np.array([get_brand_tier(b) for b in brands], dtype=object)
    conditions = mercari_df["item_condition_id"].map(cond_map).fillna("Good").to_numpy()
    prices = np.maximum(mercari_df["price"].astype(float).to_numpy(), 6.0)
    free_shipping = mercari_df["shipping"].astype(int).to_numpy() == 1
    desc_len = mercari_df.get("item_description", pd.Series([""] * n)).fillna("").astype(str).str.len().to_numpy()

    item_age_months = np.round(np.clip(rng.exponential(15.0, size=n), 1.0, 84.0), 1)
    cond_mults = np.array([CONDITION_MULTIPLIERS[c] for c in conditions])
    msrp = np.round(prices / np.clip(cond_mults * 0.72, 0.25, 0.95), 2)

    # Treat observed Mercari sold price as noisy FMV and generate initial list price around it
    true_fmv = prices
    list_price = np.round(np.maximum(true_fmv * np.clip(rng.normal(1.07, 0.18, size=n), 0.65, 1.75), 6.0), 2)

    base_df = pd.DataFrame(
        {
            "category": categories,
            "brand": brands,
            "brand_tier": brand_tiers,
            "condition": conditions,
            "msrp": msrp,
            "item_age_months": item_age_months,
            "list_price": list_price,
            "free_shipping": free_shipping,
            "seller_rating": np.round(np.clip(rng.normal(4.8, 0.2, size=n), 3.5, 5.0), 2),
            "seller_completed_sales": rng.negative_binomial(2, 0.05, size=n),
            "photo_count": np.clip(rng.poisson(5, size=n) + 1, 1, 12),
            "description_length": np.clip(desc_len, 20, 1500),
            "has_original_box": rng.random(n) < 0.4,
            "seasonality_index": np.round(rng.uniform(0.9, 1.15, size=n), 3),
        }
    )

    return _simulate_survival_outcomes(base_df, true_fmv=true_fmv, rng=rng, max_horizon_days=max_horizon_days)
