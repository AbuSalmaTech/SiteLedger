"""
Scoring interface for the F1 anomaly model.

This is the ML side of the model-API contract (WBS 3.1). The Cloud track wraps
`score_asset_days` in whatever endpoint it deploys; the Full Stack track calls
that endpoint with rows shaped exactly like mv_ml_asset_daily_features.

    from predict import score_asset_days
    out = score_asset_days(rows)      # rows: DataFrame or list[dict]

Returns one record per input row that was scored:

    asset_id, asset_tag, site_id, activity_date,
    anomaly_score        float, higher = more unusual
    is_anomaly           bool,  score above the pinned training threshold
    flag_kind            'fuel_loss' | 'data_quality' | None
    reason               short human-readable explanation

Rows on which no dispensing was recorded (no_dispense_day) are returned with
is_anomaly False and flag_kind None: actual_litres is 0 by definition on those
days, which is an operational fact rather than a consumption anomaly. They are
still returned so the caller gets one record per row it sent.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import common as C

_ARTIFACT = C.OUT / "f1_model.joblib"
_cache: dict | None = None


def _load() -> dict:
    global _cache
    if _cache is None:
        if not _ARTIFACT.exists():
            raise FileNotFoundError(
                f"{_ARTIFACT} not found - run f1_anomaly.py first to train and "
                "persist the model."
            )
        _cache = joblib.load(_ARTIFACT)
    return _cache


def _reason(row: pd.Series) -> str:
    v7, v30 = row["variance_pct_7d"], row["variance_pct_30d"]
    if v7 > 0:
        base = (f"7-day consumption is {v7:.1f}% above what run-hours predict")
        if v7 - v30 > 5:
            base += f", and pulling away from the 30-day trend ({v30:.1f}%)"
        return base
    return (f"7-day consumption is {abs(v7):.1f}% below what run-hours predict - "
            "check the meter reading or the configured burn rate")


def score_asset_days(rows) -> list[dict]:
    """Score rows shaped like mv_ml_asset_daily_features."""
    art = _load()
    df = pd.DataFrame(rows) if not isinstance(rows, pd.DataFrame) else rows.copy()
    if df.empty:
        return []

    df["activity_date"] = pd.to_datetime(df["activity_date"])
    if df["no_dispense_day"].dtype == object:
        df["no_dispense_day"] = df["no_dispense_day"].map(
            {"t": True, "f": False, True: True, False: False}
        )

    # build_f1_features drops warm-up rows and no-dispense days, so keep a key
    # to map results back onto the caller's rows
    df = df.sort_values(["asset_id", "activity_date"]).reset_index(drop=True)
    X, idx = C.build_f1_features(df)

    results: list[dict] = []
    if len(X):
        Xs = art["scaler"].transform(X[art["feature_columns"]])
        score = -art["model"].score_samples(Xs)
        idx = idx.reset_index(drop=True)
        idx["anomaly_score"] = score
        idx["is_anomaly"] = score >= art["score_threshold"]

        for _, r in idx.iterrows():
            kind = None
            if r["is_anomaly"]:
                kind = "fuel_loss" if r["variance_pct_7d"] > 0 else "data_quality"
            results.append({
                "asset_id": int(r["asset_id"]),
                "asset_tag": r["asset_tag"],
                "site_id": int(r["site_id"]),
                "activity_date": r["activity_date"].strftime("%Y-%m-%d"),
                "anomaly_score": round(float(r["anomaly_score"]), 6),
                "is_anomaly": bool(r["is_anomaly"]),
                "flag_kind": kind,
                "reason": _reason(r) if r["is_anomaly"] else None,
            })

    # rows the feature builder excluded still get a record back
    scored_keys = {(x["asset_id"], x["activity_date"]) for x in results}
    for _, r in df.iterrows():
        key = (int(r["asset_id"]), r["activity_date"].strftime("%Y-%m-%d"))
        if key in scored_keys:
            continue
        results.append({
            "asset_id": int(r["asset_id"]),
            "asset_tag": r["asset_tag"],
            "site_id": int(r["site_id"]),
            "activity_date": key[1],
            "anomaly_score": None,
            "is_anomaly": False,
            "flag_kind": None,
            "reason": "not scored: no dispensing recorded, or inside the "
                      "7-day rolling warm-up",
        })

    results.sort(key=lambda x: (x["activity_date"], x["asset_id"]))
    return results


def model_info() -> dict:
    art = _load()
    return {
        "features": art["feature_columns"],
        "score_threshold": art["score_threshold"],
        "contamination": art["contamination"],
        "trained_on_rows": art["trained_on_rows"],
        "sklearn_version": art["sklearn_version"],
    }


if __name__ == "__main__":
    import json

    print("model_info:", json.dumps(model_info(), indent=2))
    sample = C.load_asset_features()
    sample = sample[sample["asset_tag"] == "AB-TOWR06-GEN-01"]
    out = score_asset_days(sample)
    flagged = [r for r in out if r["is_anomaly"]]
    print(f"\nscored {len(out)} rows for AB-TOWR06-GEN-01, {len(flagged)} flagged")
    for r in flagged[:6]:
        print(f"  {r['activity_date']}  {r['flag_kind']:<12s} "
              f"score={r['anomaly_score']:.4f}  {r['reason']}")
