"""Global configuration, category economics, and domain constants."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DEFAULT_BUNDLE_PATH = ARTIFACTS_DIR / "resale_engine_bundle.joblib"
DEFAULT_DATASET_PATH = DATA_DIR / "marketplace_listings.csv"
DEFAULT_METRICS_PATH = ARTIFACTS_DIR / "metrics.json"


@dataclass(frozen=True)
class CategoryProfile:
    """Economic and liquidity parameters for a resale category."""

    name: str
    msrp_range: tuple[float, float]
    monthly_decay_rate: float      # Exponential depreciation rate per month of item age
    floor_ratio: float             # Residual value floor as fraction of MSRP
    base_daily_hazard: float       # Baseline daily sale hazard at fair market value (ratio = 1.0)
    price_elasticity: float        # Sensitivity of hazard to price/FMV ratio
    staleness_decay: float         # Attention decay rate per day on market
    typical_brands: tuple[str, ...]
    holding_cost_daily_pct: float  # Daily capital + storage + obsolescence cost (% of FMV)


CATEGORY_PROFILES: dict[str, CategoryProfile] = {
    "Electronics / Smartphones": CategoryProfile(
        name="Electronics / Smartphones",
        msrp_range=(280.0, 1450.0),
        monthly_decay_rate=0.032,
        floor_ratio=0.18,
        base_daily_hazard=0.095,
        price_elasticity=4.4,
        staleness_decay=0.035,
        typical_brands=("Apple", "Samsung", "Google", "Sony", "OnePlus"),
        holding_cost_daily_pct=0.0020,
    ),
    "Laptops & GPUs": CategoryProfile(
        name="Laptops & GPUs",
        msrp_range=(450.0, 2800.0),
        monthly_decay_rate=0.028,
        floor_ratio=0.22,
        base_daily_hazard=0.075,
        price_elasticity=4.1,
        staleness_decay=0.030,
        typical_brands=("Apple", "NVIDIA", "ASUS", "Lenovo", "Dell", "AMD"),
        holding_cost_daily_pct=0.0018,
    ),
    "Sneakers & Streetwear": CategoryProfile(
        name="Sneakers & Streetwear",
        msrp_range=(95.0, 650.0),
        monthly_decay_rate=0.015,
        floor_ratio=0.35,
        base_daily_hazard=0.082,
        price_elasticity=3.6,
        staleness_decay=0.028,
        typical_brands=("Nike", "Jordan", "Adidas", "New Balance", "Supreme"),
        holding_cost_daily_pct=0.0012,
    ),
    "Luxury Handbags & Watches": CategoryProfile(
        name="Luxury Handbags & Watches",
        msrp_range=(600.0, 6500.0),
        monthly_decay_rate=0.007,
        floor_ratio=0.52,
        base_daily_hazard=0.038,
        price_elasticity=3.2,
        staleness_decay=0.018,
        typical_brands=("Louis Vuitton", "Gucci", "Omega", "Rolex", "Prada", "Chanel"),
        holding_cost_daily_pct=0.0010,
    ),
    "Vintage & Collectibles": CategoryProfile(
        name="Vintage & Collectibles",
        msrp_range=(40.0, 900.0),
        monthly_decay_rate=0.004,
        floor_ratio=0.45,
        base_daily_hazard=0.044,
        price_elasticity=2.7,
        staleness_decay=0.016,
        typical_brands=("Nintendo", "Pokemon", "Lego", "Leica", "Unbranded Vintage"),
        holding_cost_daily_pct=0.0008,
    ),
    "Home & Audio Gear": CategoryProfile(
        name="Home & Audio Gear",
        msrp_range=(120.0, 1200.0),
        monthly_decay_rate=0.018,
        floor_ratio=0.28,
        base_daily_hazard=0.058,
        price_elasticity=3.5,
        staleness_decay=0.024,
        typical_brands=("Bose", "Sonos", "Dyson", "Sony", "Sennheiser", "Breville"),
        holding_cost_daily_pct=0.0013,
    ),
}

CONDITION_MULTIPLIERS: dict[str, float] = {
    "New / Sealed": 0.94,
    "Like New": 0.84,
    "Good": 0.72,
    "Fair": 0.57,
    "Poor / Parts": 0.36,
}

BRAND_TIERS: dict[str, str] = {
    "Apple": "tier_1_high_demand",
    "Rolex": "tier_1_high_demand",
    "Chanel": "tier_1_high_demand",
    "Louis Vuitton": "tier_1_high_demand",
    "NVIDIA": "tier_1_high_demand",
    "Jordan": "tier_1_high_demand",
    "Pokemon": "tier_1_high_demand",
    "Lego": "tier_1_high_demand",
    "Nike": "tier_2_mainstream",
    "Samsung": "tier_2_mainstream",
    "Sony": "tier_2_mainstream",
    "Google": "tier_2_mainstream",
    "Gucci": "tier_2_mainstream",
    "Omega": "tier_2_mainstream",
    "Dyson": "tier_2_mainstream",
    "Nintendo": "tier_2_mainstream",
    "Bose": "tier_2_mainstream",
    "Sonos": "tier_2_mainstream",
    "Prada": "tier_2_mainstream",
    "New Balance": "tier_2_mainstream",
    "Supreme": "tier_2_mainstream",
    "Leica": "tier_2_mainstream",
}

DEFAULT_MAX_HORIZON_DAYS = 60
DEFAULT_PLATFORM_FEE_RATE = 0.10
DEFAULT_SHIPPING_COST = 8.0
