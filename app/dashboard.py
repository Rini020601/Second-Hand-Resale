"""Interactive Streamlit dashboard for the Second-Hand Resale Liquidity & Price-Decay Engine."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st

# Ensure `src` is importable when launched via `streamlit run app/dashboard.py`
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from resale_engine.config import (
    CATEGORY_PROFILES,
    CONDITION_MULTIPLIERS,
    DEFAULT_BUNDLE_PATH,
)
from resale_engine.data.schema import ListingInput
from resale_engine.models.pipeline import ResaleEngine

st.set_page_config(
    page_title="Resale Liquidity & Price-Decay Engine",
    page_icon="📉",
    layout="wide",
)


@st.cache_resource
def load_local_engine() -> ResaleEngine:
    return ResaleEngine.load(DEFAULT_BUNDLE_PATH)


def main() -> None:
    st.title("Second-Hand Resale Liquidity & Price-Decay Engine")
    st.caption(
        "Right-censored discrete-time survival modeling + exponential depreciation curves "
        "+ Bellman dynamic markdown optimization."
    )

    with st.sidebar:
        st.header("Engine Mode")
        use_api = st.toggle("Call FastAPI backend (localhost:8000)", value=False)
        api_url = st.text_input("API Base URL", value="http://127.0.0.1:8000", disabled=not use_api)

        st.divider()
        st.header("Listing Attributes")
        category = st.selectbox("Category", list(CATEGORY_PROFILES.keys()), index=0)
        prof = CATEGORY_PROFILES[category]
        brand_options = list(prof.typical_brands) + ["Other / Independent"]
        brand = st.selectbox("Brand", brand_options, index=0)
        condition = st.selectbox("Condition", list(CONDITION_MULTIPLIERS.keys()), index=1)

        default_msrp = round((prof.msrp_range[0] + prof.msrp_range[1]) * 0.45, 0)
        msrp = st.number_input("Original MSRP ($)", min_value=20.0, max_value=15000.0, value=float(default_msrp), step=10.0)
        item_age = st.slider("Item Age (months)", min_value=0, max_value=72, value=14)
        suggested_start = round(msrp * 0.62, 0)
        list_price = st.number_input("Your List Price ($)", min_value=5.0, max_value=15000.0, value=float(suggested_start), step=5.0)

        with st.expander("Listing Quality & Market Signals", expanded=False):
            free_shipping = st.checkbox("Free Shipping Included", value=True)
            has_box = st.checkbox("Original Box / Receipts", value=True)
            seller_rating = st.slider("Seller Rating", 3.5, 5.0, 4.85, 0.05)
            seller_sales = st.number_input("Seller Completed Sales", min_value=0, max_value=5000, value=35)
            photo_count = st.slider("Listing Photos", 1, 12, 6)
            seasonality = st.slider("Demand Seasonality Index", 0.85, 1.25, 1.0, 0.02)

        with st.expander("Optimization Economics", expanded=True):
            horizon_days = st.slider("Selling Horizon (days)", 14, 60, 30)
            fee_rate = st.slider("Platform Fee (%)", 0, 25, 10) / 100.0
            salvage_ratio = st.slider("Unsold Salvage Value (% of FMV)", 30, 80, 55) / 100.0
            max_markdowns = st.slider("Max Allowed Markdowns", 1, 5, 3)
            target_prob_14d = st.slider("Fast-Sale Target (14d Sell Prob)", 50, 95, 80) / 100.0

    listing = ListingInput(
        category=category,
        brand=brand,
        condition=condition,
        msrp=float(msrp),
        item_age_months=float(item_age),
        list_price=float(list_price),
        free_shipping=free_shipping,
        seller_rating=float(seller_rating),
        seller_completed_sales=int(seller_sales),
        photo_count=int(photo_count),
        description_length=260,
        has_original_box=has_box,
        seasonality_index=float(seasonality),
    )

    try:
        if use_api:
            analyze_resp = requests.post(
                f"{api_url}/analyze",
                json={"listing": listing.to_dict(), "horizon_days": horizon_days, "decay_months_ahead": 24},
                timeout=10,
            )
            analyze_resp.raise_for_status()
            analysis = analyze_resp.json()

            opt_resp = requests.post(
                f"{api_url}/optimize",
                json={
                    "listing": listing.to_dict(),
                    "horizon_days": horizon_days,
                    "platform_fee_rate": fee_rate,
                    "salvage_ratio": salvage_ratio,
                    "max_markdowns": max_markdowns,
                    "target_sell_prob_14d": target_prob_14d,
                },
                timeout=10,
            )
            opt_resp.raise_for_status()
            opt_result = opt_resp.json()["optimization"]

            meta_resp = requests.get(f"{api_url}/metrics", timeout=10)
            meta_resp.raise_for_status()
            meta_payload = meta_resp.json()
            metrics = meta_payload["metrics"]
            benchmarks = meta_payload["category_benchmarks"]
        else:
            if not DEFAULT_BUNDLE_PATH.exists():
                st.error(
                    "Trained model bundle not found. Run `PYTHONPATH=src .venv/bin/python -m resale_engine.scripts.train` first."
                )
                return
            engine = load_local_engine()
            analysis = engine.analyze_listing(listing, horizon_days=horizon_days, decay_months_ahead=24)
            opt_result = engine.optimize_listing(
                listing,
                horizon_days=horizon_days,
                platform_fee_rate=fee_rate,
                salvage_ratio=salvage_ratio,
                max_markdowns=max_markdowns,
                target_sell_prob_14d=target_prob_14d,
            )["optimization"]
            metrics = engine.metrics_
            benchmarks = engine.category_benchmarks_
    except Exception as exc:
        st.error(f"Error running engine: {exc}")
        return

    val = analysis["valuation"]
    liq = analysis["liquidity"]
    dyn = opt_result["dynamic_markdown_policy"]
    stat = opt_result["static_optimal_policy"]
    cur = opt_result["current_policy"]
    fast = opt_result["fast_liquidity_policy"]

    # --- Top KPI Strip ---
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Estimated Fair Market Value",
        f"${val['fmv']:,.2f}",
        delta=f"80% band: ${val['fmv_low']:,.0f}–${val['fmv_high']:,.0f}",
        delta_color="off",
    )
    k2.metric(
        "Liquidity Score",
        f"{liq['liquidity_score']} / 100",
        delta=liq["liquidity_tier"],
        delta_color="normal" if liq["liquidity_score"] >= 50 else "inverse",
    )
    k3.metric(
        "14-Day Sell Probability",
        f"{liq['prob_sell_14d'] * 100:.1f}%",
        delta=f"30d: {liq['prob_sell_30d'] * 100:.1f}%",
        delta_color="off",
    )
    k4.metric(
        "Expected Days to Sell",
        f"{liq['expected_days_to_sell_rmst']:.1f} d",
        delta=f"Median: {liq['median_days_to_sell']} d" if liq["median_days_to_sell"] else f"Median: >{horizon_days} d",
        delta_color="off",
    )
    k5.metric(
        "Dynamic Markdown EV",
        f"${dyn['expected_net_revenue']:,.2f}",
        delta=f"+${dyn['lift_vs_current_usd']:,.2f} ({dyn['lift_vs_current_pct']:+.1f}%) vs current",
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Survival & Liquidity Curve",
            "Bellman Markdown Optimizer",
            "Price-Decay Depreciation",
            "Market Benchmarks & Model Health",
        ]
    )

    # --- Tab 1: Survival & Hazard Curves ---
    with tab1:
        curve_df = pd.DataFrame(liq["curve"])
        c_left, c_right = st.columns(2)

        with c_left:
            fig_cum = go.Figure()
            fig_cum.add_trace(
                go.Scatter(
                    x=curve_df["day"],
                    y=curve_df["cumulative_sale_prob"] * 100,
                    mode="lines+markers",
                    name="Cumulative Sale Prob (%)",
                    line=dict(color="#2563eb", width=3),
                    fill="tozeroy",
                    fillcolor="rgba(37,99,235,0.12)",
                )
            )
            fig_cum.add_trace(
                go.Scatter(
                    x=curve_df["day"],
                    y=curve_df["survival_prob"] * 100,
                    mode="lines",
                    name="Still Unsold S(t) (%)",
                    line=dict(color="#64748b", width=2, dash="dash"),
                )
            )
            fig_cum.update_layout(
                title=f"Sell-Through & Survival Curve at ${listing.list_price:,.2f} ({liq['price_to_fmv_ratio']:.2f}x FMV)",
                xaxis_title="Days Listed",
                yaxis_title="Probability (%)",
                yaxis_range=[0, 102],
                height=390,
            )
            st.plotly_chart(fig_cum, use_container_width=True)

        with c_right:
            fig_haz = go.Figure()
            fig_haz.add_trace(
                go.Bar(
                    x=curve_df["day"],
                    y=curve_df["daily_hazard"] * 100,
                    name="Daily Hazard h(t)",
                    marker_color="#0ea5e9",
                )
            )
            fig_haz.update_layout(
                title="Daily Sale Hazard Rate h(t) — Listing Staleness Decay",
                xaxis_title="Day on Market",
                yaxis_title="Conditional Daily Sale Prob (%)",
                height=390,
            )
            st.plotly_chart(fig_haz, use_container_width=True)

    # --- Tab 2: Bellman Dynamic Markdown Optimizer ---
    with tab2:
        p1, p2, p3 = st.columns(3)
        p1.info(
            f"**Static Optimal Price:** `${stat['recommended_price']:,.2f}` ({stat['price_to_fmv']:.2f}x FMV)\n\n"
            f"Expected Net Revenue: `${stat['expected_net_revenue']:,.2f}` | "
            f"Sell Prob ({horizon_days}d): `{stat['prob_sell_horizon']*100:.1f}%`"
        )
        p2.success(
            f"**Bellman Dynamic Schedule:** Start `${dyn['initial_price']:,.2f}`\n\n"
            f"Expected Net Revenue: `${dyn['expected_net_revenue']:,.2f}` | "
            f"Lift vs Static: `{dyn['lift_vs_static_pct']:+.2f}%`"
        )
        p3.warning(
            f"**Fast-Liquidity Target ({int(target_prob_14d*100)}% in 14d):** `${fast['recommended_price']:,.2f}` "
            f"({fast['price_to_fmv']:.2f}x FMV)\n\n"
            f"Status: {'Achievable' if fast['target_achievable'] else 'Max liquidity at floor price'}"
        )

        o_left, o_right = st.columns(2)
        with o_left:
            frontier_df = pd.DataFrame(opt_result["price_frontier"])
            fig_front = go.Figure()
            fig_front.add_trace(
                go.Scatter(
                    x=frontier_df["price"],
                    y=frontier_df["expected_net_revenue"],
                    mode="lines+markers",
                    name="Expected Net Revenue ($)",
                    line=dict(color="#16a34a", width=3),
                )
            )
            fig_front.add_vline(
                x=listing.list_price,
                line_dash="dot",
                line_color="#dc2626",
                annotation_text="Your Price",
            )
            fig_front.add_vline(
                x=stat["recommended_price"],
                line_dash="dash",
                line_color="#16a34a",
                annotation_text="Static Optimal",
            )
            fig_front.update_layout(
                title="Price–Revenue Frontier (Expected Net Proceeds)",
                xaxis_title="Listing Price ($)",
                yaxis_title="Expected Net Revenue ($)",
                height=390,
            )
            st.plotly_chart(fig_front, use_container_width=True)

        with o_right:
            daily_path = dyn["daily_price_path"]
            fig_sched = go.Figure()
            fig_sched.add_trace(
                go.Scatter(
                    x=list(range(1, len(daily_path) + 1)),
                    y=daily_path,
                    mode="lines",
                    line_shape="hv",
                    name="Bellman Optimal Price Path",
                    line=dict(color="#7c3aed", width=3),
                )
            )
            fig_sched.add_hline(
                y=val["fmv"],
                line_dash="dot",
                line_color="#64748b",
                annotation_text=f"FMV (${val['fmv']:,.0f})",
            )
            fig_sched.update_layout(
                title="Recommended Dynamic Markdown Schedule",
                xaxis_title="Day on Market",
                yaxis_title="Active List Price ($)",
                height=390,
            )
            st.plotly_chart(fig_sched, use_container_width=True)

        st.subheader("Actionable Markdown Schedule")
        st.dataframe(pd.DataFrame(dyn["markdown_schedule"]), use_container_width=True, hide_index=True)

    # --- Tab 3: Price-Decay Projection ---
    with tab3:
        decay_df = pd.DataFrame(analysis["price_decay_projection"])
        cat_decay = analysis["category_decay_params"]
        if cat_decay:
            st.markdown(
                f"**{listing.category} Empirical Depreciation:** "
                f"`{cat_decay['monthly_decay_rate']*100:.2f}% / month` | "
                f"**Value Half-Life:** `{cat_decay['half_life_months']} months` | "
                f"**Residual Floor:** `{cat_decay['floor_ratio']*100:.1f}%` of condition-adjusted MSRP"
            )
        fig_dec = go.Figure()
        fig_dec.add_trace(
            go.Scatter(
                x=decay_df["months_ahead"],
                y=decay_df["projected_fmv"],
                mode="lines+markers",
                name="Projected FMV ($)",
                line=dict(color="#ea580c", width=3),
                fill="tozeroy",
                fillcolor="rgba(234,88,12,0.12)",
            )
        )
        fig_dec.update_layout(
            title="24-Month Holding Value Decay Forecast (Cost of Waiting)",
            xaxis_title="Additional Months Held",
            yaxis_title="Projected Fair Market Value ($)",
            height=400,
        )
        st.plotly_chart(fig_dec, use_container_width=True)

    # --- Tab 4: Benchmarks & Model Health ---
    with tab4:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Survival C-Index", f"{metrics.get('survival_c_index', 0):.4f}")
        m2.metric("Integrated Brier Score", f"{metrics.get('integrated_brier_score', 0):.4f}")
        m3.metric("FMV MAPE", f"{metrics.get('fmv_mape_pct', 0):.2f}%")
        m4.metric("Right-Censoring Rate", f"{metrics.get('censoring_rate_pct', 0):.1f}%")

        st.subheader("Category Liquidity & Depreciation Benchmarks")
        st.dataframe(pd.DataFrame(benchmarks), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
