"""
Simulates 3 years of daily unit sales for a small grocery chain:
6 stores x 12 products = 72 series.

Why simulate? The well-known public sets (M5, Favorita, Rossmann) are either
huge or come with licence terms that don't allow re-hosting the CSVs in a repo.
I wanted something small enough to commit and run on a laptop, but with the
things that make retail forecasting annoying in real life:

  - weekly pattern (weekends busier, but not for every store)
  - yearly seasonality that differs by product (ice cream vs soup)
  - promotions that lift sales AND cause a small dip right after (pantry loading)
  - public holidays (UK bank holidays, store closed on Christmas Day)
  - weather sensitivity for some products
  - a store that opened partway through
  - intermittent demand for slow movers
  - occasional stock-outs where sales are zero even though demand isn't

Run: python data/generate_data.py   (seed fixed)
"""
import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(2024)
OUT = Path(__file__).parent
dates = pd.date_range("2022-01-01", "2024-12-31", freq="D")
n = len(dates)
doy = dates.dayofyear.values
t = np.arange(n)

stores = pd.DataFrame({
    "store_id": ["S01", "S02", "S03", "S04", "S05", "S06"],
    "city": ["Leeds", "Leeds", "Manchester", "York", "Sheffield", "Bradford"],
    "store_type": ["Large", "Express", "Large", "Medium", "Medium", "Express"],
    "size_factor": [1.6, 0.6, 1.4, 1.0, 1.0, 0.55],
    "weekend_boost": [1.25, 0.85, 1.3, 1.15, 1.2, 0.9],   # express stores are commuter-y
    "open_date": ["2020-05-01", "2019-03-01", "2018-09-01", "2021-02-01", "2023-04-15", "2020-11-01"],
})

products = pd.DataFrame({
    "product_id": [f"P{i:02d}" for i in range(1, 13)],
    "product_name": ["Whole Milk 2L", "Sourdough Loaf", "Bananas (bunch)", "Free Range Eggs 6pk", "Vanilla Ice Cream 1L",
                     "Tomato Soup", "Sparkling Water 6pk", "BBQ Sausages", "Mince Pies 6pk", "Ground Coffee 227g",
                     "Olive Oil 500ml", "Lemon Sorbet"],
    "category": ["Dairy", "Bakery", "Produce", "Dairy", "Frozen", "Grocery", "Drinks", "Meat", "Bakery", "Grocery", "Grocery", "Frozen"],
    "base_demand": [55, 28, 40, 30, 9, 12, 16, 8, 0.4, 7, 3.5, 1.2],
    "season_amp": [0.03, 0.05, 0.05, 0.04, 0.6, -0.45, 0.35, 0.8, 0.0, -0.1, 0.0, 0.7],
    "temp_sens": [0.0, 0.0, 0.0, 0.0, 0.04, -0.03, 0.03, 0.05, 0.0, 0.0, 0.0, 0.05],
    "promo_lift": [1.3, 1.5, 1.4, 1.35, 2.2, 1.8, 1.9, 2.0, 1.7, 1.9, 2.1, 2.3],
    "price": [1.65, 2.40, 1.10, 2.10, 3.50, 0.95, 2.80, 3.25, 2.00, 4.50, 5.25, 2.75],
})

# --- calendar --------------------------------------------------------------
bank_hols = pd.to_datetime([
    "2022-01-03", "2022-04-15", "2022-04-18", "2022-05-02", "2022-06-02", "2022-06-03", "2022-08-29", "2022-09-19", "2022-12-26", "2022-12-27",
    "2023-01-02", "2023-04-07", "2023-04-10", "2023-05-01", "2023-05-08", "2023-05-29", "2023-08-28", "2023-12-25", "2023-12-26",
    "2024-01-01", "2024-03-29", "2024-04-01", "2024-05-06", "2024-05-27", "2024-08-26", "2024-12-25", "2024-12-26",
])
calendar = pd.DataFrame({"date": dates})
calendar["is_holiday"] = calendar.date.isin(bank_hols).astype(int)
# daily max temperature, Yorkshire-ish: ~7C in Jan, ~21C in July, plus noise with some persistence
temp_season = 14 - 7.5 * np.cos(2 * np.pi * (doy - 15) / 365.25)
noise = np.zeros(n)
for i in range(1, n):
    noise[i] = 0.7 * noise[i - 1] + rng.normal(0, 2.2)
calendar["max_temp_c"] = (temp_season + noise).round(1)
temp_anom = calendar.max_temp_c.values - temp_season

# --- promotions: each product gets ~1 week-long promo every ~6 weeks, chain-wide
promo = np.zeros((len(products), n), dtype=int)
for p in range(len(products)):
    d = rng.integers(0, 30)
    while d < n:
        promo[p, d:d + 7] = 1
        d += 7 + rng.integers(28, 56)

rows = []
dow = dates.dayofweek.values
xmas_ramp = np.where((dates.month == 12) & (dates.day >= 10) & (dates.day <= 24), 1 + (dates.day - 10) / 14 * 0.6, 1.0)
for s in stores.itertuples():
    open_d = pd.Timestamp(s.open_date)
    trend = 1 + 0.06 * t / 365  # mild growth
    if s.store_id == "S05":  # new store ramps up over first few months
        ramp = np.clip((dates - open_d).days / 120, 0, 1) * 0.5 + 0.5
    else:
        ramp = np.ones(n)
    weekly = np.where(dow >= 5, s.weekend_boost, 1.0) * np.where(dow == 4, 1.08, 1.0)
    for j, p in enumerate(products.itertuples()):
        season = 1 + p.season_amp * np.sin(2 * np.pi * (doy - 105) / 365.25)
        if p.product_name == "Mince Pies 6pk":
            # basically only sells Nov-Dec
            season = np.where(dates.month == 12, 60, np.where(dates.month == 11, 25, np.where(dates.month == 1, 4, 1)))
            season = season * np.where((dates.month == 12) & (dates.day > 25), 0.3, 1)
        weather = np.exp(p.temp_sens * temp_anom)
        lift = np.where(promo[j] == 1, p.promo_lift, 1.0)
        # post-promo dip for 7 days
        after = np.roll(promo[j], 7) & (1 - promo[j])
        dip = np.where(after == 1, 0.85, 1.0)
        hol = np.where(calendar.is_holiday.values == 1, 0.8 if s.store_type == "Express" else 1.15, 1.0)
        mu = p.base_demand * s.size_factor * trend * ramp * weekly * season * weather * lift * dip * hol * xmas_ramp
        # negative binomial noise so slow movers are lumpy
        k = 20.0
        demand = rng.negative_binomial(k, k / (k + mu))
        sales = demand.copy()
        # stock-outs: ~1% of days, more likely during promos
        so = rng.random(n) < np.where(promo[j] == 1, 0.04, 0.008)
        sales[so] = (sales[so] * rng.uniform(0, 0.3, so.sum())).astype(int)
        closed = (dates < open_d) | ((dates.month == 12) & (dates.day == 25))
        sales[closed] = 0
        keep = dates >= open_d
        rows.append(pd.DataFrame({
            "date": dates[keep], "store_id": s.store_id, "product_id": p.product_id,
            "units_sold": sales[keep], "on_promo": promo[j][keep], "stockout_flag": so[keep].astype(int),
        }))

sales = pd.concat(rows, ignore_index=True)
sales = sales[~((sales.date.dt.month == 12) & (sales.date.dt.day == 25))]  # stores closed, no rows

sales.to_csv(OUT / "sales.csv", index=False)
stores.drop(columns=["size_factor", "weekend_boost"]).to_csv(OUT / "stores.csv", index=False)
products.drop(columns=["base_demand", "season_amp", "temp_sens", "promo_lift"]).to_csv(OUT / "products.csv", index=False)
calendar.to_csv(OUT / "calendar.csv", index=False)
print(f"{len(sales):,} rows, {sales.units_sold.sum():,} units")
