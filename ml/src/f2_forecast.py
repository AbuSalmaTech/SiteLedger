"""
F2 - site diesel consumption forecasting.

Forecasts litres dispensed per site at 1-day and 7-day horizons, so a site
manager gets a usable days-of-cover number ahead of a tank running down
(notif_type 'low_stock' in the schema). Measured against the two baselines a
forecast has to beat before it is worth deploying: seasonal-naive (same weekday
last week) and a 7-day moving average.

Every feature is lagged. Nothing the model sees at prediction time would be
unknown on the day the forecast is made - same-day run-hours and same-day
dispensing are deliberately excluded.

Run:  .venv-ml/Scripts/python.exe ml/src/f2_forecast.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

import common as C

TRAIN_END = pd.Timestamp("2026-04-30")
TEST_START = pd.Timestamp("2026-05-01")
HORIZONS = (1, 7)
RANDOM_STATE = 42

TARGET = "litres_dispensed"


def build_features(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    """Lagged feature frame for a direct h-step-ahead forecast."""
    out = []
    for site_id, g in df.groupby("site_id", sort=True):
        g = g.sort_values("activity_date").copy()

        # --- history of the target, all strictly in the past ---------------
        for lag in (1, 2, 3, 7, 14, 21):
            g[f"lag_{lag}"] = g[TARGET].shift(lag)
        for win in (7, 14, 28):
            g[f"roll_mean_{win}"] = g[TARGET].shift(1).rolling(win).mean()
            g[f"roll_std_{win}"] = g[TARGET].shift(1).rolling(win).std()
        g["roll_max_7"] = g[TARGET].shift(1).rolling(7).max()
        g["trend_7_28"] = g["roll_mean_7"] - g["roll_mean_28"]

        # --- operational context, lagged ----------------------------------
        g["gens_lag1"] = g["generators_running"].shift(1)
        g["hours_lag1"] = g["total_run_hours"].shift(1)
        g["hours_roll7"] = g["total_run_hours"].shift(1).rolling(7).mean()
        g["expected_roll7"] = g["expected_litres"].shift(1).rolling(7).mean()
        g["stock_lag1"] = g["closing_stock_litres"].shift(1)
        g["cover_lag1"] = g["days_of_cover"].shift(1)
        g["received_roll7"] = g["litres_received"].shift(1).rolling(7).sum()

        # --- calendar of the DAY BEING PREDICTED --------------------------
        target_date = g["activity_date"] + pd.Timedelta(days=horizon)
        g["target_dow"] = target_date.dt.dayofweek
        g["target_is_weekend"] = target_date.dt.dayofweek.isin([5, 6]).astype(int)
        g["target_month"] = target_date.dt.month
        g["target_day"] = target_date.dt.day

        # --- label ---------------------------------------------------------
        g["y"] = g[TARGET].shift(-horizon)
        g["y_date"] = target_date

        # Seasonal-naive baseline: the actual for the same weekday one week
        # before the day being predicted, i.e. y(target_date - 7d). That is
        # shift(-horizon + 7) on the origin-indexed series, and it is only a
        # legitimate baseline when target_date - 7d is at or before the
        # forecast origin (horizon <= 7), which both horizons here satisfy.
        g["base_seasonal"] = g[TARGET].shift(-horizon + 7)

        out.append(g)

    return pd.concat(out, ignore_index=True)


FEATURES = [
    "lag_1", "lag_2", "lag_3", "lag_7", "lag_14", "lag_21",
    "roll_mean_7", "roll_mean_14", "roll_mean_28",
    "roll_std_7", "roll_std_14", "roll_std_28",
    "roll_max_7", "trend_7_28",
    "gens_lag1", "hours_lag1", "hours_roll7", "expected_roll7",
    "stock_lag1", "cover_lag1", "received_roll7",
    "target_dow", "target_is_weekend", "target_month", "target_day",
    "site_id",
]


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    # MAPE guarded against the handful of very low-dispensing days
    mask = y_true > 100
    mape = float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)
    return {"mae": round(float(mae), 1), "rmse": round(rmse, 1), "mape_pct": round(mape, 2)}


def main() -> None:
    site = C.load_site_consumption()
    print(f"site series: {site['site_id'].nunique()} sites x "
          f"{site['activity_date'].nunique()} days "
          f"({site['activity_date'].min():%Y-%m-%d} -> {site['activity_date'].max():%Y-%m-%d})")
    print(f"train <= {TRAIN_END:%Y-%m-%d}   test >= {TEST_START:%Y-%m-%d}\n")

    results: dict = {"config": {
        "target": TARGET,
        "train_end": str(TRAIN_END.date()),
        "test_start": str(TEST_START.date()),
        "model": "HistGradientBoostingRegressor",
        "random_state": RANDOM_STATE,
        "features": FEATURES,
    }, "horizons": {}}

    all_preds = []

    for h in HORIZONS:
        d = build_features(site, h).dropna(subset=["y", "base_seasonal"] + FEATURES)

        # split on the date the forecast is MADE, so no target from the test
        # period can leak into training through a lag
        train = d[d["y_date"] <= TRAIN_END]
        test = d[d["y_date"] >= TEST_START]

        model = HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.06, max_depth=6,
            min_samples_leaf=15, l2_regularization=1.0,
            random_state=RANDOM_STATE,
        )
        model.fit(train[FEATURES], train["y"])
        pred = model.predict(test[FEATURES])

        y = test["y"].to_numpy()
        m_model = metrics(y, pred)
        m_seas = metrics(y, test["base_seasonal"].to_numpy())
        m_roll = metrics(y, test["roll_mean_7"].to_numpy())

        print(f"horizon h={h} day(s)   train={len(train)} rows   test={len(test)} rows")
        print(f"  {'gradient boosting':<24s} MAE={m_model['mae']:8.1f} L  "
              f"RMSE={m_model['rmse']:8.1f}  MAPE={m_model['mape_pct']:6.2f}%")
        print(f"  {'baseline seasonal-naive':<24s} MAE={m_seas['mae']:8.1f} L  "
              f"RMSE={m_seas['rmse']:8.1f}  MAPE={m_seas['mape_pct']:6.2f}%")
        print(f"  {'baseline 7d moving avg':<24s} MAE={m_roll['mae']:8.1f} L  "
              f"RMSE={m_roll['rmse']:8.1f}  MAPE={m_roll['mape_pct']:6.2f}%")
        best_base = min(m_seas["mae"], m_roll["mae"])
        lift = (best_base - m_model["mae"]) / best_base * 100
        print(f"  -> MAE improvement over best baseline: {lift:+.1f}%\n")

        results["horizons"][f"h{h}"] = {
            "model": m_model, "seasonal_naive": m_seas, "moving_avg_7": m_roll,
            "mae_improvement_pct_vs_best_baseline": round(float(lift), 2),
            "n_train": int(len(train)), "n_test": int(len(test)),
        }

        per_site = []
        for sid, g in test.assign(pred=pred).groupby("site_id"):
            mm = metrics(g["y"].to_numpy(), g["pred"].to_numpy())
            mb = metrics(g["y"].to_numpy(), g["roll_mean_7"].to_numpy())
            per_site.append({
                "site_id": int(sid), "site_name": g["site_name"].iloc[0],
                "mae": mm["mae"], "mape_pct": mm["mape_pct"],
                "baseline_mae": mb["mae"], "baseline_mape_pct": mb["mape_pct"],
            })
        results["horizons"][f"h{h}"]["per_site"] = per_site
        print("  per-site MAPE (model vs 7d moving average):")
        for r in sorted(per_site, key=lambda x: x["mape_pct"]):
            print(f"    {r['site_name']:<26s} {r['mape_pct']:6.2f}%  vs  {r['baseline_mape_pct']:6.2f}%")
        print()

        out = test[["site_id", "site_name", "activity_date", "y_date", "y"]].copy()
        out["horizon"] = h
        out["prediction"] = pred
        out["baseline_rollmean7"] = test["roll_mean_7"].to_numpy()
        all_preds.append(out)

    pd.concat(all_preds).to_csv(C.OUT / "f2_forecasts.csv", index=False)
    with open(C.OUT / "f2_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("wrote outputs/f2_forecasts.csv, outputs/f2_metrics.json")


if __name__ == "__main__":
    main()
