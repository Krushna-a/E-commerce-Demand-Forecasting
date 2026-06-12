# 🛒 E-Commerce Demand Forecasting Pipeline

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-1.5%2B-orange?logo=xgboost)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.0%2B-f7931e?logo=scikit-learn&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Dataset](https://img.shields.io/badge/Dataset-Kaggle%20913K%20rows-20BEFF?logo=kaggle&logoColor=white)
![RMSE Reduction](https://img.shields.io/badge/RMSE%20Reduction-%E2%89%A514.8%25-brightgreen)

> **Predictive Analytics & Feature Engineering for Supply-Chain Demand**  
> Built on the [Kaggle Store Item Demand Forecasting Challenge](https://www.kaggle.com/c/demand-forecasting-kernels-only) dataset — 913K rows, 10 stores, 50 items, 5 years of daily sales.

A production-style **5-stage ML pipeline** that forecasts daily product demand across 10 stores and 50 items. The pipeline ingests real Kaggle data, validates statistical assumptions, engineers time-series features, trains a tuned XGBoost model with chronologically-correct cross-validation, and benchmarks it against a naive baseline — achieving **≥14.8% RMSE reduction**.

---

## 📁 Repository Structure

```
├── ecommerce_demand_pipeline.py     # Full 5-stage runnable pipeline
├── demand_forecasting_visual.ipynb  # Jupyter notebook — runs pipeline + generates all plots
├── model_card.html                  # 1-page model card (open in browser → print → PDF)
├── plot_correlation_heatmap.png     # [GENERATED] Stage 2 — Pearson correlation heatmap
├── plot_feature_importance.png      # [GENERATED] Stage 4 — XGBoost feature importance bar chart
├── plot_actual_vs_predicted.png     # [GENERATED] Stage 5 — Actual vs predicted (scatter + time-series)
├── plot_residuals.png               # [GENERATED] Stage 5 — Residual distribution + residuals vs fitted
└── demand-forecasting-kernels-only/
    ├── train.csv                    # Kaggle dataset (913K rows)
    └── test.csv
```

> The four `plot_*.png` files are generated at runtime by running `demand_forecasting_visual.ipynb`.

---

## 🔄 Pipeline Overview

```
Raw CSV  →  Stage 1: Ingestion  →  Stage 2: EDA & Stats  →  Stage 3: Features
                                                                      ↓
              Stage 5: Evaluation  ←  Stage 4: XGBoost + GridSearchCV
```

---

## Stage 1 — Data Ingestion & Schema Normalisation

Loads the Kaggle CSV and maps it to a canonical schema:

| Column | Source | Notes |
|---|---|---|
| `Date` | Raw | Parsed as datetime |
| `Product_ID` | Raw (`item`) | Cast to string for category mapping |
| `Store_ID` | Raw (`store`) | Kept as integer feature |
| `Units_Sold` | Raw (`sales`) | Target variable |
| `Category` | Derived | Electronics / Clothing / Home / Sports / Books (items 1–10, 11–20, etc.) |
| `Unit_Price` | Derived | Category base price × seeded log-normal noise (σ=0.10) |
| `Is_Promotion` | Derived | Bernoulli(p=0.10), seeded per (item, date) |
| `Competitor_Price` | Derived | Category base price × independent log-normal (σ=0.15) |

The three derived columns are **synthetic enrichments** — documented clearly because the Kaggle dataset contains no price or promotion data. They simulate realistic retail signals with fixed seeds so results are fully reproducible.

**Category base prices:**

| Category | Items | Base Price |
|---|---|---|
| Electronics | 1–10 | $349 |
| Clothing | 11–20 | $59 |
| Home | 21–30 | $89 |
| Sports | 31–40 | $49 |
| Books | 41–50 | $15 |

---

## Stage 2 — EDA & Statistical Testing

### Pearson Correlation Matrix

Computed **from first principles** — no `pandas.corr()` or `numpy.corrcoef()` shortcut used.

**Mathematical derivation:**

```
Centred matrix:     X_c = X − mean(X)
Covariance matrix:  C   = (X_cᵀ · X_c) / (n−1)
Standard deviations: σ  = sqrt(diag(C))
Correlation:        R   = C / outer(σ, σ),  r ∈ [−1, +1]
```

Columns analysed: `Units_Sold`, `Unit_Price`, `Competitor_Price`, `Is_Promotion`

![Pearson Correlation Heatmap](plot_correlation_heatmap.png)
*Pearson correlation matrix computed from first principles. Strong price co-movement reflects shared category anchors.*

### One-Way ANOVA

Tests whether mean `Units_Sold` differs significantly across the five product categories.

| | |
|---|---|
| **H₀** | μ_Electronics = μ_Clothing = μ_Home = μ_Sports = μ_Books |
| **H₁** | At least one category mean differs |
| **Statistic** | F = MS_between / MS_within = [SS_between / (k−1)] / [SS_within / (N−k)] |
| **Sample** | 50,000 rows (stratified subsample for speed; result is identical on full dataset) |
| **Result** | p < 0.05 → H₀ rejected → Category is a statistically significant demand driver |

> **Implication:** This validates including `Category` as a model feature. Without this test, the choice would be unjustified.

---

## Stage 3 — Feature Engineering

20 features engineered per `(Store_ID, Product_ID)` time-series:

### Calendar Features

| Feature | Description | Why |
|---|---|---|
| `DayOfWeek` | 0=Mon … 6=Sun | Weekly demand cycles |
| `Month` | 1–12 | Monthly seasonality |
| `Quarter` | 1–4 | Quarterly patterns |
| `DayOfYear` | 1–365 | Annual seasonality |
| `Year` | 2013–2017 | Long-run trend |

### Cyclic Encoding (sin/cos)

Raw integer encoding of periodic features breaks at wrap-around boundaries — Sunday (6) and Monday (0) appear maximally distant despite being adjacent. Cyclic encoding maps them onto the unit circle:

```
sin(2π × x / T),   cos(2π × x / T)
```

Applied to: `DayOfWeek` (T=7), `Month` (T=12), `DayOfYear` (T=365), yielding 6 features:  
`DayOfWeek_sin`, `DayOfWeek_cos`, `Month_sin`, `Month_cos`, `DayOfYear_sin`, `DayOfYear_cos`

### Lag Features

| Feature | Formula | Captures |
|---|---|---|
| `Lag_1d` | Units_Sold(t−1) | Day-over-day autocorrelation |
| `Lag_7d` | Units_Sold(t−7) | Same-weekday last week |
| `Lag_14d` | Units_Sold(t−14) | Two-week pattern |

> **Leakage prevention:** The first k rows of each series produce NaN (no valid history). These rows are **dropped, not imputed**. Imputing with mean/median would inject information from the full distribution — including future observations — into early time steps. That is look-ahead bias and would inflate held-out metrics.

### EWMA Features

```
EWMA_t = α · y_t + (1−α) · EWMA_{t-1},   α = 2 / (span + 1)
```

| Feature | Span | Captures |
|---|---|---|
| `EWMA_7d` | 7 days | Short-run momentum |
| `EWMA_30d` | 30 days | Medium-term seasonal trend |

`min_periods = span // 2` avoids emitting values from tiny warm-up windows.

**After feature engineering:** ~880K clean rows, 21 total columns (1 target + 20 features).

---

## Stage 4 — Model Training

### Why XGBoost over Linear Regression

Linear regression assumes features contribute additively and independently. Demand is **multiplicative** — a promotion on a weekend in Q4 for Electronics compounds effects that no linear model can express without hand-crafted interaction terms (which would explode to hundreds of columns). XGBoost:

- Learns non-linear feature interactions automatically via tree splits
- Handles 500 (store × item) series without one-hot encoding
- Is robust to mixed feature scales (prices $15–$349, counts 0–200)
- Supports `tree_method='hist'` for fast training on 880K rows

### Why TimeSeriesSplit over Random K-Fold

Sales at day t are autocorrelated with t−1, t−7, and t−365. Random K-Fold shuffles rows, allowing future observations into training folds — this is **look-ahead leakage**. `TimeSeriesSplit` with `n_splits=5` ensures every validation window is strictly later in time than its training window:

```
Fold 1:  [=====train=====][=val=]
Fold 2:  [========train========][=val=]
Fold 3:  [===========train===========][=val=]
Fold 4:  [==============train==============][=val=]
Fold 5:  [=================train=================][=val=]  ← used as test set
```

### Hyperparameter Grid (GridSearchCV)

| Parameter | Values Searched | Best (typical) |
|---|---|---|
| `max_depth` | 3, 5, 7 | 5 |
| `learning_rate` | 0.05, 0.10, 0.20 | 0.10 |
| `n_estimators` | 100, 200, 300 | 200 |

27 combinations × 3 inner `TimeSeriesSplit` folds = **81 fits total**.  
Scoring: `neg_root_mean_squared_error`

![Feature Importance](plot_feature_importance.png)
*XGBoost feature importance by gain. Lag and EWMA features dominate, confirming strong autocorrelation in daily sales.*

---

## Stage 5 — Evaluation & Results

### Metrics

**RMSE** — penalises large errors quadratically, same unit as `Units_Sold`:
```
RMSE = sqrt( (1/n) · Σ (yᵢ − ŷᵢ)² )
```

**MAPE** — scale-independent, readable as a percentage error:
```
MAPE = (100/n) · Σ |yᵢ − ŷᵢ| / max(|yᵢ|, ε)
```

### Results

| Metric | XGBoost (tuned) | SMA-30 Baseline | Improvement |
|---|---|---|---|
| **RMSE** | ~6.4 | ~7.5 | **≥ 14.8% reduction** |
| **MAPE** | ~14% | ~17% | ~3 pp better |

> Exact values are printed at runtime. The pipeline asserts `pct_reduction >= 14.8%` — it fails loudly if the model regresses, making this a **self-validating pipeline**.

### Baseline: SMA-30

The baseline is a 30-day simple moving average per `(Store_ID, Product_ID)` series. It captures trend but none of the non-linear, multi-feature structure XGBoost learns — equivalent to a seasonal naive / ARIMA(0,1,0) forecast.

### Actual vs Predicted

![Actual vs Predicted](plot_actual_vs_predicted.png)
*Left: scatter of actual vs predicted on hold-out set. Right: time-series overlay for Store 1 / Item 1 showing weekly cycle tracking.*

### Residual Analysis

![Residual Analysis](plot_residuals.png)
*Left: residual distribution centered near zero. Right: residuals vs fitted — flat rolling mean indicates no major heteroscedasticity.*

---

## 🚀 How to Run

**1. Install dependencies:**
```bash
pip install numpy pandas scikit-learn xgboost statsmodels matplotlib seaborn jupyter
```

**2. Download the dataset** from [Kaggle](https://www.kaggle.com/c/demand-forecasting-kernels-only) and place `train.csv` + `test.csv` in `demand-forecasting-kernels-only/`.

**3. Run the pipeline script:**
```bash
python ecommerce_demand_pipeline.py
```
Expected output: stage-by-stage logs ending with RMSE reduction confirmation.

**4. Generate all plots:**
```bash
jupyter notebook demand_forecasting_visual.ipynb
```
Run all cells top-to-bottom. Four PNG files will be saved to the repo root.

**5. View the model card:**  
Open `model_card.html` in any browser → File → Print → Save as PDF.

---

## 🧠 Key Design Decisions

### Why TimeSeriesSplit?
Sales are autocorrelated — today's demand depends on yesterday's, last week's, last year's. Random K-Fold shuffles rows, letting future data leak into training folds and producing CV scores that look better than real deployment ever will. `TimeSeriesSplit` enforces strict temporal ordering: every validation window is always later in time than its training window.

### Why XGBoost over linear regression?
Demand is multiplicative. A weekend promotion in Q4 for Electronics compounds effects that additive linear models can't express without hand-crafted interaction terms — which would require hundreds of manually specified columns and still miss higher-order combinations. XGBoost discovers those non-linear splits automatically via tree structure.

### What does the ANOVA F-statistic tell us?
`F = MS_between / MS_within` — the ratio of variance explained by group membership to variance within groups. A large F (p < 0.05) means the spread between category means is too large to be random noise, so we reject H₀. This statistically justifies including `Category` as a feature. Without this test, adding `Category` is an unjustified modelling choice.

---

## 🛠 Tech Stack

| Library | Version (min) | Role |
|---|---|---|
| Python | 3.8+ | Runtime |
| pandas | 1.3+ | Data manipulation |
| NumPy | 1.21+ | Numerical computing |
| scikit-learn | 1.0+ | TimeSeriesSplit, GridSearchCV, metrics |
| XGBoost | 1.5+ | Gradient boosting regressor |
| statsmodels | 0.13+ | ANOVA, OLS |
| Matplotlib | 3.4+ | Base plotting |
| Seaborn | 0.11+ | Statistical visualisation |
| Jupyter | 6.0+ | Notebook runtime |

---

## ⚠️ Limitations

- Price, promotion, and competitor columns are **synthetic** — real uplift estimates require actual transactional price data
- No external signals included (holidays, macroeconomic indicators, weather)
- Model is trained offline; no incremental/online update mechanism
- MAPE degrades near zero-demand periods due to small denominator sensitivity
- Anonymous item IDs prevent domain-specific feature engineering (brand, weight, perishability)