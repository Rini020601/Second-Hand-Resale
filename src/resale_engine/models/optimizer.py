"""Bellman Dynamic Programming Optimal Markdown & Pricing Policy Engine.

Finds the revenue-maximizing non-increasing price schedule p_1 >= p_2 >= ... >= p_H
accounting for platform fees, shipping costs, daily holding/depreciation costs,
salvage value, and listing staleness.
"""

from __future__ import annotations

import numpy as np

from resale_engine.config import (
    CATEGORY_PROFILES,
    DEFAULT_PLATFORM_FEE_RATE,
    DEFAULT_SHIPPING_COST,
)
from resale_engine.data.schema import ListingInput
from resale_engine.models.survival import LiquiditySurvivalModel


class DynamicMarkdownOptimizer:
    """Solves finite-horizon dynamic pricing and markdown schedules via backward induction."""

    def __init__(self, survival_model: LiquiditySurvivalModel) -> None:
        self.survival_model = survival_model

    def optimize(
        self,
        listing: ListingInput,
        pred_fmv: float,
        horizon_days: int = 30,
        platform_fee_rate: float = DEFAULT_PLATFORM_FEE_RATE,
        shipping_cost: float | None = None,
        daily_holding_cost: float | None = None,
        salvage_ratio: float = 0.55,
        max_markdowns: int = 3,
        markdown_step_days: int = 5,
        target_sell_prob_14d: float = 0.80,
        n_price_grid: int = 25,
    ) -> dict:
        """Compute optimal dynamic markdown schedule, static optimal price, and fast-sale price."""
        prof = CATEGORY_PROFILES.get(listing.category)
        if shipping_cost is None:
            shipping_cost = DEFAULT_SHIPPING_COST if listing.free_shipping else 0.0
        if daily_holding_cost is None:
            pct = prof.holding_cost_daily_pct if prof else 0.0015
            daily_holding_cost = round(pred_fmv * pct, 3)

        # Candidate price ladder from 0.60 * FMV to 1.35 * FMV
        min_price = max(round(pred_fmv * 0.60, 2), 6.0)
        max_price = max(round(pred_fmv * 1.35, 2), min_price + 10.0)
        prices = np.round(np.linspace(min_price, max_price, n_price_grid), 2)

        # Predict hazards for each markdown tier (0, 1, >=2) so markdown freshness boost is captured
        hazards_by_md = np.zeros((max_markdowns + 1, n_price_grid, horizon_days), dtype=float)
        for m in range(max_markdowns + 1):
            hazards_by_md[m] = self.survival_model.predict_hazard_matrix(
                listing=listing,
                pred_fmv=pred_fmv,
                prices=prices,
                horizon_days=horizon_days,
                markdown_count=min(m, 2),
            )

        # Net proceeds upon sale at each price point
        net_proceeds = np.maximum(prices * (1.0 - platform_fee_rate) - shipping_cost, 0.0)
        # Terminal salvage value if unsold after horizon_days
        terminal_value = max(pred_fmv * salvage_ratio * (1.0 - platform_fee_rate) - shipping_cost, 0.0)

        # --- 1. Static Policy Evaluation across Price Grid ---
        static_frontier = []
        best_static_idx = 0
        best_static_ev = -1e9
        fast_sale_price = float(prices[0])
        fast_sale_found = False

        for j in range(n_price_grid):
            h_curve = hazards_by_md[0, j, :]
            ev, p_sell_h, p_sell_14, rmst = self._evaluate_static_price(
                h_curve=h_curve,
                net_proceeds=float(net_proceeds[j]),
                daily_holding_cost=daily_holding_cost,
                terminal_value=terminal_value,
            )
            if ev > best_static_ev:
                best_static_ev = ev
                best_static_idx = j
            if p_sell_14 >= target_sell_prob_14d:
                # Prices are ascending, so keep updating to find HIGHEST price meeting target
                fast_sale_price = float(prices[j])
                fast_sale_found = True

            static_frontier.append(
                {
                    "price": float(prices[j]),
                    "price_to_fmv": round(float(prices[j] / pred_fmv), 3),
                    "expected_net_revenue": round(ev, 2),
                    "prob_sell_14d": round(p_sell_14, 4),
                    "prob_sell_horizon": round(p_sell_h, 4),
                    "expected_days_to_sell": round(rmst, 1),
                }
            )

        # Evaluate user's current list price as baseline
        cur_h = self.survival_model.predict_hazard_matrix(
            listing=listing,
            pred_fmv=pred_fmv,
            prices=np.array([listing.list_price]),
            horizon_days=horizon_days,
            markdown_count=0,
        )[0]
        cur_net = max(listing.list_price * (1.0 - platform_fee_rate) - shipping_cost, 0.0)
        current_ev, current_p_h, current_p_14, current_rmst = self._evaluate_static_price(
            h_curve=cur_h,
            net_proceeds=cur_net,
            daily_holding_cost=daily_holding_cost,
            terminal_value=terminal_value,
        )

        # --- 2. Bellman Backward Induction for Optimal Dynamic Markdown Schedule ---
        # V[t, j, m] = max expected value from day t+1..H given current price index j and m markdowns used
        V = np.zeros((horizon_days + 1, n_price_grid, max_markdowns + 1), dtype=float)
        V[horizon_days, :, :] = terminal_value
        policy = np.zeros((horizon_days, n_price_grid, max_markdowns + 1), dtype=int)

        # Small menu-cost penalty per markdown avoids trivial $1 cuts
        markdown_friction = max(0.004 * pred_fmv, 0.5)

        for t in range(horizon_days - 1, -1, -1):
            can_markdown_today = (t > 0) and (t % markdown_step_days == 0)
            for m in range(max_markdowns + 1):
                for j in range(n_price_grid):
                    # Option A: keep current price j
                    h_keep = hazards_by_md[m, j, t]
                    val_keep = h_keep * net_proceeds[j] + (1.0 - h_keep) * (V[t + 1, j, m] - daily_holding_cost)
                    best_val = val_keep
                    best_action = j

                    # Option B: mark down to k < j (if allowed today and markdown budget remains)
                    if can_markdown_today and m < max_markdowns and j > 0:
                        for k in range(0, j):
                            h_cut = hazards_by_md[m + 1, k, t]
                            val_cut = (
                                h_cut * net_proceeds[k]
                                + (1.0 - h_cut) * (V[t + 1, k, m + 1] - daily_holding_cost)
                                - markdown_friction
                            )
                            if val_cut > best_val:
                                best_val = val_cut
                                best_action = k

                    V[t, j, m] = best_val
                    policy[t, j, m] = best_action

        # Optimal initial listing price on day 1 (m=0)
        best_start_j = int(np.argmax(V[0, :, 0]))
        dynamic_ev = float(V[0, best_start_j, 0])

        # Forward roll-out of the optimal markdown schedule
        schedule = []
        daily_prices = []
        daily_hazards = []
        cur_j = best_start_j
        cur_m = 0
        cum_surv = 1.0

        for t in range(horizon_days):
            next_j = int(policy[t, cur_j, cur_m])
            action = "initial_list" if t == 0 else "hold"
            if t > 0 and next_j < cur_j:
                cur_m += 1
                action = "markdown"
            cur_j = next_j
            p_t = float(prices[cur_j])
            h_t = float(hazards_by_md[cur_m, cur_j, t])
            cum_surv *= 1.0 - h_t

            daily_prices.append(p_t)
            daily_hazards.append(h_t)

            if action in ("initial_list", "markdown"):
                schedule.append(
                    {
                        "day": int(t + 1),
                        "action": action,
                        "recommended_price": round(p_t, 2),
                        "price_to_fmv": round(p_t / pred_fmv, 3),
                        "cumulative_sale_prob_by_day": round(1.0 - cum_surv, 4),
                    }
                )

        dyn_p_sell_h = round(1.0 - cum_surv, 4)
        lift_vs_current_usd = round(dynamic_ev - current_ev, 2)
        lift_vs_current_pct = round(((dynamic_ev - current_ev) / max(current_ev, 1.0)) * 100.0, 2)
        lift_vs_static_usd = round(dynamic_ev - best_static_ev, 2)
        lift_vs_static_pct = round(((dynamic_ev - best_static_ev) / max(best_static_ev, 1.0)) * 100.0, 2)

        return {
            "horizon_days": horizon_days,
            "platform_fee_rate": platform_fee_rate,
            "shipping_cost": round(float(shipping_cost), 2),
            "daily_holding_cost": round(float(daily_holding_cost), 2),
            "terminal_salvage_value": round(float(terminal_value), 2),
            "current_policy": {
                "list_price": round(float(listing.list_price), 2),
                "expected_net_revenue": round(current_ev, 2),
                "prob_sell_14d": round(current_p_14, 4),
                "prob_sell_horizon": round(current_p_h, 4),
                "expected_days_to_sell": round(current_rmst, 1),
            },
            "static_optimal_policy": {
                "recommended_price": float(prices[best_static_idx]),
                "price_to_fmv": round(float(prices[best_static_idx] / pred_fmv), 3),
                "expected_net_revenue": round(best_static_ev, 2),
                "prob_sell_horizon": static_frontier[best_static_idx]["prob_sell_horizon"],
                "expected_days_to_sell": static_frontier[best_static_idx]["expected_days_to_sell"],
            },
            "fast_liquidity_policy": {
                "target_prob_14d": target_sell_prob_14d,
                "target_achievable": fast_sale_found,
                "recommended_price": round(fast_sale_price, 2),
                "price_to_fmv": round(fast_sale_price / pred_fmv, 3),
            },
            "dynamic_markdown_policy": {
                "initial_price": round(float(prices[best_start_j]), 2),
                "expected_net_revenue": round(dynamic_ev, 2),
                "prob_sell_horizon": dyn_p_sell_h,
                "lift_vs_current_usd": lift_vs_current_usd,
                "lift_vs_current_pct": lift_vs_current_pct,
                "lift_vs_static_usd": lift_vs_static_usd,
                "lift_vs_static_pct": lift_vs_static_pct,
                "markdown_schedule": schedule,
                "daily_price_path": [round(p, 2) for p in daily_prices],
            },
            "price_frontier": static_frontier,
        }

    @staticmethod
    def _evaluate_static_price(
        h_curve: np.ndarray,
        net_proceeds: float,
        daily_holding_cost: float,
        terminal_value: float,
    ) -> tuple[float, float, float, float]:
        """Compute exact expected net revenue, sell probs, and RMST for a fixed price."""
        horizon = len(h_curve)
        surv = 1.0
        ev = 0.0
        rmst = 0.0
        p14 = 0.0
        for t in range(horizon):
            h = float(h_curve[t])
            rmst += surv
            ev += surv * h * net_proceeds
            surv_next = surv * (1.0 - h)
            ev -= surv_next * daily_holding_cost
            surv = surv_next
            if t == min(13, horizon - 1):
                p14 = 1.0 - surv
        ev += surv * terminal_value
        return ev, 1.0 - surv, p14, rmst
