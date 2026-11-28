"""Core domain dataclasses for listings and engine inputs."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class ListingInput:
    """Represents a single second-hand item listing for valuation and liquidity inference."""

    category: str
    brand: str
    condition: str
    msrp: float
    item_age_months: float
    list_price: float
    free_shipping: bool = True
    seller_rating: float = 4.85
    seller_completed_sales: int = 25
    photo_count: int = 6
    description_length: int = 240
    has_original_box: bool = True
    seasonality_index: float = 1.0  # 0.85 (slow) to 1.25 (holiday/peak)

    def to_dict(self) -> dict:
        return asdict(self)
