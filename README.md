# Second-Hand Resale Liquidity & Price-Decay Engine

An end-to-end machine learning and stochastic optimization system for second-hand marketplaces (e.g., Mercari, eBay, Depop, Grailed). Rather than treating resale pricing as a naive static regression on sold items, this engine models **how fast items lose value over time**, **how likely they are to sell on each day (accounting for right-censored unsold listings)**, and **the mathematically optimal dynamic markdown schedule**.

---

## Why This Architecture Stands Out

Most resale pricing projects train a single price regressor on *sold* listings—ignoring survivorship bias (unsold overpriced listings), listing staleness, and the tradeoff between **price** and **time-to-sell (liquidity)**.

This project combines three coupled components:

1. **Fair Market Value (FMV) & Exponential Price-Decay Model** ([`price_decay.py`](src/resale_engine/models/price_decay.py))
   - Estimates log-FMV with smearing bias correction and 80% prediction intervals via `HistGradientBoostingRegressor`.
   - Fits per-category parametric depreciation curves $R(a) = f_c + (1 - f_c) e^{-\lambda_c a}$ to quantify each category's **monthly decay rate**, **value half-life (months)**, and **residual floor**.
2. **Right-Censored Discrete-Time Survival & Liquidity Engine** ([`survival.py`](src/resale_engine/models/survival.py))
   - Expands listing lifecycles into daily person-period records so unsold/active right-censored listings contribute unbiased exposure.
   - Predicts daily sale hazards $h(t \mid p, X)$, survival curves $S(t)$, cumulative sell-through $F(t)$, restricted mean time-to-sell (RMST), and a **0–100 Liquidity Score**.
   - Evaluated with proper survival metrics: **Harrell's Concordance Index (C-index)** and **Integrated Brier Score (IBS)** at days 7, 14, and 30.
3. **Bellman Dynamic Programming Optimal Markdown Optimizer** ([`optimizer.py`](src/resale_engine/models/optimizer.py))
   - Solves a finite-horizon Bellman equation backward from day $H$ to day $1$ over `(day, price_tier, markdowns_used)` to find the **non-increasing markdown schedule** $p_1 \ge p_2 \ge \dots \ge p_H$ maximizing expected net revenue after platform fees, shipping, daily holding/depreciation cost, and terminal salvage value.
   - Compares **Current List Price**, **Static Optimal Price**, **Bellman Dynamic Markdown Schedule**, and **Fast-Liquidity Target Price** (e.g., 80% chance to sell within 14 days).

---

## Project Structure

```text
├── app/
│   └── dashboard.py                    # Interactive Streamlit + Plotly UI
├── src/resale_engine/
│   ├── config.py                       # Category economics & depreciation defaults
│   ├── data/
│   │   ├── schema.py                   # ListingInput dataclass
│   │   ├── simulator.py                # Multi-category survival simulator + Mercari CSV adapter
│   │   └── features.py                 # FMV & person-period survival feature pipelines
│   ├── models/
│   │   ├── price_decay.py              # FMV estimator & parametric decay curves
│   │   ├── survival.py                 # Discrete-time survival model + C-index / Brier metrics
│   │   ├── optimizer.py                # Bellman backward-induction markdown optimizer
│   │   └── pipeline.py                 # Unified ResaleEngine orchestrator
│   ├── api/
│   │   ├── schemas.py                  # Pydantic API schemas
│   │   └── main.py                     # FastAPI REST service
│   └── scripts/
│       └── train.py                    # CLI to generate/load data, train, evaluate & save bundle
├── tests/
│   └── test_engine.py                  # Unit, monotonicity & FastAPI integration tests
├── Makefile
├── pyproject.toml
└── requirements.txt
```

---

## Quickstart

### 1. Train the Engine (Generates Multi-Category Dataset & Model Bundle)

```bash
make train
```

To train on a public **Kaggle Mercari** dataset (`train.tsv` / `train.csv`) augmented with the survival & markdown event layer:

```bash
PYTHONPATH=src .venv/bin/python -m resale_engine.scripts.train --mercari-path /path/to/train.tsv --mercari-sample 15000
```

### 2. Launch the Interactive Dashboard

```bash
make ui
```

Opens the Streamlit dashboard at `http://localhost:8501` with:
- Survival & Daily Hazard Curve Explorer
- Bellman Dynamic Markdown Planner & Price–Revenue Frontier
- 24-Month Value Depreciation Forecast
- Category Liquidity Benchmarks & Model Health Metrics

### 3. Launch the FastAPI Backend (Optional / Production Serving)

```bash
make api
```

Interactive OpenAPI docs at `http://127.0.0.1:8000/docs` with endpoints:
- `GET /health`
- `GET /metadata`
- `GET /metrics`
- `POST /analyze`
- `POST /optimize`

### 4. Run Tests

```bash
make test
```
