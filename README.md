# Retail Demand Forecasting: 28 Days Ahead, 72 Series

Forecasting daily unit sales for a small grocery chain (6 stores × 12 products) four weeks ahead, which is roughly what an ordering team needs to plan deliveries and staff.

I compared two simple baselines, classic per-series Holt-Winters, and one global LightGBM model trained across all 72 series, using a rolling-origin backtest over four different months including Christmas.

> **About the data:** it's simulated ([`data/generate_data.py`](data/generate_data.py)). The well-known public retail sets (M5, Favorita, Rossmann) are either huge or have licence terms that don't let you re-host the CSVs in a repo. So I built a smaller one that still has the annoying parts of real retail data: different weekly patterns per store type, opposite seasonality for summer vs winter products, promotions with a post-promo dip, UK bank holidays, weather sensitivity, a store opening mid-way, stock-outs, and slow-moving items. A nice side effect is that I know the true drivers, so I can check whether the model found them.

## Results

| Model | Avg WAPE | Dec WAPE | Dec bias |
|---|---|---|---|
| Seasonal naive (same weekday, 4 weeks ago) | 43.0% | 44.4% | -14.3% |
| Weekday moving average (last 8 same-weekdays) | 35.6% | 38.8% | -14.6% |
| Holt-Winters (damped trend, weekly season) | 35.6% | 34.3% | -11.3% |
| **LightGBM global model** | **25.0%** | **28.3%** | **-10.0%** |

WAPE = total absolute error / total actual units, on 4 test windows of 28 days each, with stock-out days excluded.

![Backtest WAPE](images/backtest_wape.png)

- **LightGBM wins every window**, cutting error by about 30% vs Holt-Winters. Most of that comes from things per-series models can't see: promotions, holidays and temperature.
- **Holt-Winters falls apart on weather-driven products.** Ice cream WAPE is 91% for Holt-Winters vs 29% for LightGBM.
- **Every model under-forecasts Christmas.** LightGBM is the least bad, but with only two Decembers of history it hasn't really learned the run-up. Mince pies are the clearest example (see below).
- **Slow movers are noisy no matter what** (lemon sorbet 68%, olive oil 42%). Those need a safety-stock rule on a quantile forecast, not a better point forecast.
- In money terms (lost margin on under-forecasts + waste on over-forecasted fresh items), LightGBM saves roughly **£6k over 4 weeks in December** across the 6 stores compared with the seasonal naive approach. The assumptions behind that number are in the notebook.

![Example forecasts](images/example_forecast.png)

![Feature importance](images/feature_importance.png)

## How it works

**Direct multi-horizon with lag ≥ 28.** Every lag and rolling feature is shifted by at least 28 days, so the same model can predict any day in the next 4 weeks without leaking the future. This avoids recursive forecasting, where errors pile up day after day.

**Stock-outs are treated as missing.** On a stock-out day, sales are lower than demand. Training on those days teaches the model to under-forecast, so they're dropped from training and scoring.

**Features:** store/product/category, calendar (day of week, day of year as sin/cos, days to Christmas, bank holidays), promotions (on promo, day N of the promo, the week after a promo), daily max temperature, lags (28, 35, 42, 364 days), rolling means/std, and a same-weekday 8-week average. Code is in [`src/features.py`](src/features.py).

**Tweedie objective** because the data is non-negative counts with plenty of zeros for slow movers.

## One caveat that matters

I used the *actual* max temperature as a feature. In real life you only have a weather forecast, which is fine for a few days ahead and close to useless at day 28. So the weather-related gains here are a bit optimistic.

## Repo layout

```
├── data/
│   ├── generate_data.py          # simulator (seed fixed)
│   ├── sales.csv                 # 73k rows: date, store, product, units, promo flag, stock-out flag
│   ├── stores.csv / products.csv / calendar.csv
│   ├── backtest_predictions.csv  # every model's forecast for every test day
│   └── backtest_scores.csv
├── notebooks/demand_forecasting.ipynb
├── src/
│   ├── features.py               # feature engineering + WAPE/bias metrics
│   └── plot_style.py
└── images/
```

## Running it

```bash
pip install -r requirements.txt
jupyter notebook notebooks/demand_forecasting.ipynb
```

The full backtest takes about a minute on a laptop.

## What I'd add next

- Quantile forecasts (P50/P90) for safety stock instead of a single number
- Weather forecast data instead of actuals
- Hierarchical reconciliation so store and category totals add up
- A proper estimate of promo effect. Right now it's partly mixed up with seasonality because promos aren't randomly timed.
- A December/seasonal-line override for products like mince pies
