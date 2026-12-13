"""
F1 - consumption anomaly detection.

Trains an unsupervised Isolation Forest on per-asset daily consumption
behaviour and measures, honestly, whether it surfaces the intermittent
over-consumption episodes that the flat monthly threshold does not.

Run:  .venv-ml/Scripts/python.exe ml/src/f1_anomaly.py
"""
from __future__ import annotations

import json

import joblib

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from sklearn.preprocessing import RobustScaler

import common as C

RANDOM_STATE = 42
CONTAMINATION = 0.06


def fit_model(X: pd.DataFrame):
    scaler = RobustScaler()
    Xs = scaler.fit_transform(X)
    model = IsolationForest(
        n_estimators=400,
        contamination=CONTAMINATION,
        max_samples="auto",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(Xs)
    # higher = more anomalous
    score = -model.score_samples(Xs)
    flag = (model.predict(Xs) == -1).astype(int)
    return model, scaler, score, flag


def threshold_baseline(idx: pd.DataFrame, level: str = "high") -> np.ndarray:
    """Project the monthly flat-threshold verdict down to a daily flag.

    A day counts as caught by the threshold if the asset's monthly period
    containing that day was flagged. This is the incumbent the WBS milestone
    asks the model to beat.
    """
    verdict = C.monthly_threshold_verdict()
    wanted = {"high"} if level == "high" else {"high", "medium"}
    hot = {
        (int(r.asset_id), r.month)
        for r in verdict.itertuples()
        if r.flag in wanted
    }
    months = idx["activity_date"].dt.strftime("%Y-%m")
    keys = list(zip(idx["asset_id"].astype(int), months))
    return np.array([1 if k in hot else 0 for k in keys], dtype=int)


def report(name: str, y_true: np.ndarray, y_pred: np.ndarray, score=None) -> dict:
    p, r, f, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0
    )
    out = {
        "precision": round(float(p), 4),
        "recall": round(float(r), 4),
        "f1": round(float(f), 4),
        "n_flagged": int(y_pred.sum()),
        "n_positive": int(y_true.sum()),
        "n_rows": int(len(y_true)),
    }
    if score is not None:
        out["pr_auc"] = round(float(average_precision_score(y_true, score)), 4)
    print(
        f"  {name:<42s} P={out['precision']:.3f}  R={out['recall']:.3f}  "
        f"F1={out['f1']:.3f}  flagged={out['n_flagged']:>5d}"
        + (f"  PR-AUC={out['pr_auc']:.3f}" if score is not None else "")
    )
    return out


def main() -> None:
    raw = C.load_asset_features()
    X, idx = C.build_f1_features(raw)
    print(f"feature matrix: {X.shape[0]} asset-days x {X.shape[1]} features "
          f"({raw.shape[0]} rows before {C.WARMUP_DAYS}-day warm-up drop)")
    print(f"features: {', '.join(X.columns)}\n")

    model, scaler, score, flag = fit_model(X)
    idx = idx.copy()
    idx["anomaly_score"] = score
    idx["ml_flag"] = flag

    # fn_variance_flag in the schema flags positive variance only: burning less
    # fuel than run-hours predict is a meter or burn-rate problem, not theft.
    # The detector is two-sided, so its output is split the same way - the
    # negative side is a real finding, just a different one, and is reported
    # separately rather than counted as a missed leak.
    idx["ml_flag_loss"] = ((flag == 1) & (idx["variance_pct_7d"] > 0)).astype(int)
    idx["ml_flag_dataquality"] = ((flag == 1) & (idx["variance_pct_7d"] <= 0)).astype(int)
    loss = idx["ml_flag_loss"].to_numpy()
    print(f"anomalies split: {int(loss.sum())} fuel-loss candidates (positive variance), "
          f"{int(idx['ml_flag_dataquality'].sum())} meter/burn-rate candidates (negative)\n")

    y_spike = C.spike_label(idx)
    y_chronic = C.chronic_label(idx)
    base_high = threshold_baseline(idx, "high")
    base_med = threshold_baseline(idx, "medium")

    results: dict = {"config": {
        "contamination": CONTAMINATION,
        "n_estimators": 400,
        "random_state": RANDOM_STATE,
        "warmup_days_dropped": C.WARMUP_DAYS,
        "n_rows": int(len(idx)),
        "features": list(X.columns),
    }}

    print("A. Intermittent spike episodes (the F1 target; labels INFERRED - see common.py)")
    print(f"   {int(y_spike.sum())} positive asset-days across "
          f"{len(C.SPIKE_WINDOWS)} generators\n")
    results["spike_isolation_forest"] = report("Isolation Forest (fuel-loss flags)", y_spike, loss, score)
    results["spike_threshold_high"] = report("baseline: monthly threshold (high)", y_spike, base_high)
    results["spike_threshold_medium"] = report("baseline: monthly threshold (high+medium)", y_spike, base_med)

    print("\nB. Chronic over-consumers (control - the flat threshold already gets these)")
    results["chronic_isolation_forest"] = report("Isolation Forest (fuel-loss flags)", y_chronic, loss, score)
    results["chronic_threshold_high"] = report("baseline: monthly threshold (high)", y_chronic, base_high)

    # ------------------------------------------------------------------
    # The milestone: days the model flags that the monthly threshold did not
    # ------------------------------------------------------------------
    missed = (loss == 1) & (base_med == 0)
    idx["missed_by_threshold"] = missed.astype(int)
    print(f"\nC. Model-flagged asset-days the monthly threshold rated normal: {int(missed.sum())}")
    hits = missed & (y_spike == 1)
    print(f"   of which fall inside an inferred spike window: {int(hits.sum())}")

    caught = (
        idx[missed & (y_spike == 1)]
        .groupby("asset_tag")["activity_date"]
        .agg(["min", "max", "count"])
        .sort_values("count", ascending=False)
    )
    if len(caught):
        print("\n   Episodes recovered from months the threshold called normal:")
        for tag, row in caught.iterrows():
            print(f"     {tag:22s} {row['min']:%Y-%m-%d} -> {row['max']:%Y-%m-%d}  "
                  f"({int(row['count'])} days)")
    results["milestone"] = {
        "flagged_but_threshold_normal": int(missed.sum()),
        "of_which_in_spike_window": int(hits.sum()),
        "assets_recovered": {str(k): int(v) for k, v in caught["count"].items()} if len(caught) else {},
    }

    # ------------------------------------------------------------------
    # Weak labels: reference only, never a training target
    # ------------------------------------------------------------------
    weak = C.load_weak_labels()
    m = idx.merge(weak, on=["asset_id", "activity_date"], how="left")
    print("\nD. Agreement with ml_weak_labels (reference only - rule-derived, not truth)")
    results["weak_threshold_flag"] = report(
        "vs label_threshold_flag", m["label_threshold_flag"].fillna(0).astype(int).to_numpy(), loss, score
    )
    results["weak_zscore_flag"] = report(
        "vs label_zscore_flag", m["label_zscore_flag"].fillna(0).astype(int).to_numpy(), loss, score
    )

    # ------------------------------------------------------------------
    # Outputs
    # ------------------------------------------------------------------
    scored = idx.sort_values("anomaly_score", ascending=False)
    scored.to_csv(C.OUT / "f1_scored_asset_days.csv", index=False)

    top = scored.head(40)[
        ["activity_date", "asset_tag", "site_name", "hours_run", "expected_litres",
         "actual_litres", "variance_pct", "variance_pct_7d", "anomaly_score"]
    ]
    top.to_csv(C.OUT / "f1_top_anomalies.csv", index=False)

    with open(C.OUT / "f1_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    # Persist for the scoring interface the Cloud track deploys (WBS 3.1).
    # The flag threshold is pinned to the score at the fitted contamination so
    # a served prediction cannot drift from what was measured here.
    joblib.dump(
        {
            "model": model,
            "scaler": scaler,
            "feature_columns": list(X.columns),
            "score_threshold": float(np.quantile(score, 1 - CONTAMINATION)),
            "contamination": CONTAMINATION,
            "trained_on_rows": int(len(X)),
            "sklearn_version": __import__("sklearn").__version__,
        },
        C.OUT / "f1_model.joblib",
    )
    print("wrote outputs/f1_model.joblib")

    print(f"\nwrote outputs/f1_scored_asset_days.csv ({len(scored)} rows)")
    print("wrote outputs/f1_top_anomalies.csv, outputs/f1_metrics.json")


if __name__ == "__main__":
    main()
