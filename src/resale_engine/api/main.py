"""FastAPI application serving valuation, liquidity survival curves, and Bellman optimization."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from resale_engine.api.schemas import AnalyzeRequest, OptimizeRequest
from resale_engine.config import CATEGORY_PROFILES, CONDITION_MULTIPLIERS, DEFAULT_BUNDLE_PATH
from resale_engine.models.pipeline import ResaleEngine

_engine: ResaleEngine | None = None


def get_engine() -> ResaleEngine:
    global _engine
    if _engine is None:
        if not DEFAULT_BUNDLE_PATH.exists():
            raise HTTPException(
                status_code=503,
                detail="Model bundle not trained yet. Run `python -m resale_engine.scripts.train`.",
            )
        _engine = ResaleEngine.load(DEFAULT_BUNDLE_PATH)
    return _engine


def set_engine(engine: ResaleEngine) -> None:
    """Inject a pre-loaded engine instance (useful for testing)."""
    global _engine
    _engine = engine


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if DEFAULT_BUNDLE_PATH.exists():
        set_engine(ResaleEngine.load(DEFAULT_BUNDLE_PATH))
    yield


app = FastAPI(
    title="Second-Hand Resale Liquidity & Price-Decay Engine",
    description=(
        "Predicts Fair Market Value, age-based price decay, right-censored time-to-sell "
        "survival curves, and Bellman-optimal dynamic markdown schedules."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    loaded = _engine is not None or DEFAULT_BUNDLE_PATH.exists()
    return {"status": "ok", "model_ready": loaded}


@app.get("/metadata")
def metadata() -> dict:
    return {
        "categories": {
            name: {
                "typical_brands": list(prof.typical_brands),
                "msrp_range": list(prof.msrp_range),
            }
            for name, prof in CATEGORY_PROFILES.items()
        },
        "conditions": list(CONDITION_MULTIPLIERS.keys()),
    }


@app.get("/metrics")
def metrics() -> dict:
    engine = get_engine()
    return {
        "metrics": engine.metrics_,
        "category_benchmarks": engine.category_benchmarks_,
    }


@app.post("/analyze")
def analyze(req: AnalyzeRequest) -> dict:
    engine = get_engine()
    return engine.analyze_listing(
        listing=req.listing.to_listing_input(),
        horizon_days=req.horizon_days,
        decay_months_ahead=req.decay_months_ahead,
    )


@app.post("/optimize")
def optimize(req: OptimizeRequest) -> dict:
    engine = get_engine()
    return engine.optimize_listing(
        listing=req.listing.to_listing_input(),
        horizon_days=req.horizon_days,
        platform_fee_rate=req.platform_fee_rate,
        shipping_cost=req.shipping_cost,
        daily_holding_cost=req.daily_holding_cost,
        salvage_ratio=req.salvage_ratio,
        max_markdowns=req.max_markdowns,
        markdown_step_days=req.markdown_step_days,
        target_sell_prob_14d=req.target_sell_prob_14d,
    )
