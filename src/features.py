"""Feature building for the global LightGBM model.

Everything here has to be known at forecast time. Horizon is 28 days, so the
shortest lag I can use is 28 (anything shorter would leak the future for the
later days in the window). This is the "one model, direct, lag >= horizon"
approach - simpler than recursive forecasting and doesn't compound errors.
"""
import numpy as np
import pandas as pd

HORIZON = 28


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    d = df["date"]
    df["dow"] = d.dt.dayofweek
    df["dom"] = d.dt.day
    df["month"] = d.dt.month
    df["weekofyear"] = d.dt.isocalendar().week.astype(int)
    df["doy_sin"] = np.sin(2 * np.pi * d.dt.dayofyear / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * d.dt.dayofyear / 365.25)
    df["days_to_xmas"] = (pd.to_datetime(d.dt.year.astype(str) + "-12-25") - d).dt.days.clip(-10, 60)
    return df


def add_lags(df: pd.DataFrame) -> pd.DataFrame:
    """df must be sorted by series then date, with one row per day per series."""
    g = df.groupby(["store_id", "product_id"])["y"]
    for lag in [28, 35, 42, 364]:
        df[f"lag_{lag}"] = g.shift(lag)
    shifted = g.shift(HORIZON)
    grp = shifted.groupby([df["store_id"], df["product_id"]])
    for w in [7, 28, 91]:
        df[f"rmean_{w}"] = grp.transform(lambda s: s.rolling(w, min_periods=max(3, w // 2)).mean())
    df["rstd_28"] = grp.transform(lambda s: s.rolling(28, min_periods=14).std())
    # same weekday average over the last 8 available weeks
    df["dow_mean_8w"] = df.groupby(["store_id", "product_id", "dow"])["y"].transform(
        lambda s: s.shift(4).rolling(8, min_periods=3).mean())
    return df


def add_promo_features(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["store_id", "product_id"])["on_promo"]
    # promos are planned ahead, so these are fine to use
    df["promo_prev_week"] = g.transform(lambda s: s.shift(1).rolling(7, min_periods=1).max()).fillna(0)
    df["post_promo"] = ((df["promo_prev_week"] == 1) & (df["on_promo"] == 0)).astype(int)
    df["promo_day_n"] = g.transform(lambda s: s.groupby((s != s.shift()).cumsum()).cumcount() + 1) * df["on_promo"]
    return df


def wape(y, yhat):
    y, yhat = np.asarray(y), np.asarray(yhat)
    return np.abs(y - yhat).sum() / y.sum()


def bias(y, yhat):
    y, yhat = np.asarray(y), np.asarray(yhat)
    return (yhat.sum() - y.sum()) / y.sum()
