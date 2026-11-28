"""Pydantic request and response schemas for the Resale Engine API."""

from __future__ import annotations

from pydantic import BaseModel, Field

from resale_engine.config import DEFAULT_PLATFORM_FEE_RATE
from resale_engine.data.schema import ListingInput


class ListingPayload(BaseModel):
    category: str = Field(
        default="Electronics / Smartphones",
        examples=["Electronics / Smartphones"],
    )
    brand: str = Field(default="Apple", examples=["Apple"])
    condition: str = Field(default="Like New", examples=["Like New"])
    msrp: float = Field(default=999.0, gt=1.0)
    item_age_months: float = Field(default=14.0, ge=0.0, le=180.0)
    list_price: float = Field(default=620.0, gt=1.0)
    free_shipping: bool = Field(default=True)
    seller_rating: float = Field(default=4.85, ge=1.0, le=5.0)
    seller_completed_sales: int = Field(default=30, ge=0)
    photo_count: int = Field(default=6, ge=1, le=20)
    description_length: int = Field(default=260, ge=10, le=5000)
    has_original_box: bool = Field(default=True)
    seasonality_index: float = Field(default=1.0, ge=0.5, le=1.5)

    def to_listing_input(self) -> ListingInput:
        return ListingInput(**self.model_dump())


class AnalyzeRequest(BaseModel):
    listing: ListingPayload
    horizon_days: int = Field(default=30, ge=7, le=60)
    decay_months_ahead: int = Field(default=24, ge=6, le=60)


class OptimizeRequest(BaseModel):
    listing: ListingPayload
    horizon_days: int = Field(default=30, ge=7, le=60)
    platform_fee_rate: float = Field(default=DEFAULT_PLATFORM_FEE_RATE, ge=0.0, le=0.4)
    shipping_cost: float | None = Field(default=None, ge=0.0, le=200.0)
    daily_holding_cost: float | None = Field(default=None, ge=0.0, le=100.0)
    salvage_ratio: float = Field(default=0.55, ge=0.1, le=0.95)
    max_markdowns: int = Field(default=3, ge=1, le=6)
    markdown_step_days: int = Field(default=5, ge=1, le=15)
    target_sell_prob_14d: float = Field(default=0.80, ge=0.2, le=0.99)
