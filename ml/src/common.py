"""
Shared loading, feature preparation and evaluation labels for the SiteLedger
ML track.

The CSVs under ml/data/ are the frozen hand-off from the Data track
(05_ml_exports.sql). Column names in them are a frozen contract per section 6
of the data-structure doc, so nothing here renames a source column.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Evaluation labels
# ---------------------------------------------------------------------------
# data/_leak_manifest.txt (the answer key named in section 10 of the
# data-structure doc) was NOT part of the hand-off. The label sets below are
# therefore INFERRED, by matching the four finding classes the doc describes
# against the delivered data:
#
#   - CHRONIC: five generators at a sustained 19-33% lift. Recovered as the
#     five assets whose mean variance_pct_7d sits in that band, which are also
#     the only five flagged 'high' in all six monthly periods of
#     variance_by_asset.csv. High confidence.
#   - SPIKE: four generators that behave normally then spike for 3-4 days.
#     Recovered as sustained excursions (variance_pct_7d >= 15% for >= 3
#     consecutive days) on assets outside CHRONIC. A 7-day rolling window
#     smears a 3-4 day spike into a 4-9 day elevation, which is what the
#     windows below show. Medium-high confidence on the assets, approximate on
#     the exact boundary dates.
#
# Replace both with the manifest when it arrives; every metric that depends on
# them is reported as "against inferred labels" until then.

CHRONIC_ASSETS = {
    "KN-FACT07-GEN-01",
    "PH-CAMP01-GEN-02",
    "DT-WHSE04-GEN-01",
    "LA-OFFC05-GEN-02",
    "PH-CAMP01-GEN-03",
}

# asset_tag -> list of (start, end) inclusive
SPIKE_WINDOWS: dict[str, list[tuple[str, str]]] = {
    "AB-TOWR06-GEN-01": [("2026-03-18", "2026-03-22"), ("2026-04-10", "2026-04-13")],
    "PH-FLOW02-GEN-05": [("2026-02-26", "2026-03-05"), ("2026-03-09", "2026-03-17")],
    "PH-FLOW02-GEN-04": [("2026-04-27", "2026-05-04"), ("2026-05-14", "2026-05-21"),
                         ("2026-06-08", "2026-06-14")],
    "AK-CAMP08-GEN-04": [("2026-04-17", "2026-04-25"), ("2026-06-05", "2026-06-12"),
                         ("2026-06-24", "2026-06-30")],
}

# The rolling columns need a warm-up before they mean anything. The first six
# days of each asset's series carry a variance_pct_7d computed off fewer than
# seven days, which is what produced 8 of the 12 rows flagged in
# ml_weak_labels.label_missed_by_threshold - all of them in 2026-01-01..01-04.
WARMUP_DAYS = 7


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_asset_features() -> pd.DataFrame:
    df = pd.read_csv(DATA / "ml_asset_daily_features.csv", parse_dates=["activity_date"])
    df["no_dispense_day"] = df["no_dispense_day"].map({"t": True, "f": False})
    return df.sort_values(["asset_id", "activity_date"]).reset_index(drop=True)


def load_weak_labels() -> pd.DataFrame:
    return pd.read_csv(DATA / "ml_weak_labels.csv", parse_dates=["activity_date"])


def load_site_consumption() -> pd.DataFrame:
    df = pd.read_csv(DATA / "ml_site_daily_consumption.csv", parse_dates=["activity_date"])
    df["is_weekend"] = df["is_weekend"].map({"t": True, "f": False})
    return df.sort_values(["site_id", "activity_date"]).reset_index(drop=True)


def load_variance_by_asset() -> pd.DataFrame:
    return pd.read_csv(DATA / "variance_by_asset.csv", parse_dates=["period_start", "period_end"])


def load_incidents() -> pd.DataFrame:
    df = pd.read_csv(DATA / "ml_incident_corpus.csv")
    df["has_corrective_action"] = df["has_corrective_action"].map({"t": True, "f": False})
    return df


# ---------------------------------------------------------------------------
# Feature preparation for F1
# ---------------------------------------------------------------------------
# Deliberately EXCLUDED from the model matrix:
#
#   variance_zscore, asset_mean_variance_pct, asset_stddev_variance_pct
#       ml_weak_labels.label_zscore_flag is thresholded directly off
#       variance_zscore, so feeding it in and then scoring against that label
#       would only prove the model relearned the rule - exactly what section 6
#       of the data-structure doc warns against. The asset mean/stddev are also
#       computed over the whole six-month window, so they leak future
#       information into every row.
#
#   expected_litres / actual_litres / exp_7d / act_7d in raw litres
#       Absolute volumes carry asset size, not asset behaviour: burn rates in
#       this fleet run 22-100 L/h. Ratios are used instead so a 500 kVA unit
#       and a tower-site unit are scored on the same scale.

LEAKY_COLUMNS = [
    "variance_zscore",
    "asset_mean_variance_pct",
    "asset_stddev_variance_pct",
]


def build_f1_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (model_matrix, index_frame) aligned row-for-row."""
    d = df.copy()

    # --- ratio features: actual vs expected, on a common scale --------------
    d["ratio_7d"] = d["act_7d"] / d["exp_7d"].replace(0, np.nan)
    d["ratio_30d"] = d["act_30d"] / d["exp_30d"].replace(0, np.nan)
    # observed litres-per-hour against the asset's nameplate burn rate
    d["lph_ratio_7d"] = d["actual_lph_7d"] / d["fuel_burn_rate_lph"]
    # short window pulling away from the long window = a developing excursion
    d["ratio_7d_minus_30d"] = d["ratio_7d"] - d["ratio_30d"]
    d["variance_7d_minus_30d"] = d["variance_pct_7d"] - d["variance_pct_30d"]

    # --- utilisation shape --------------------------------------------------
    d["hours_vs_avg7"] = d["hours_run"] / d["avg_hours_7d"].replace(0, np.nan)
    d["hours_delta_lag1"] = d["hours_run"] - d["hours_run_lag1"]
    d["hours_delta_lag7"] = d["hours_run"] - d["hours_run_lag7"]
    d["util_7d"] = d["avg_hours_7d"] / 24.0

    # --- context ------------------------------------------------------------
    d["recent_maint"] = (d["maint_events_last_7d"] > 0).astype(int)

    feature_cols = [
        "variance_pct_7d",
        "variance_pct_30d",
        "variance_7d_minus_30d",
        "ratio_7d",
        "ratio_30d",
        "ratio_7d_minus_30d",
        "lph_ratio_7d",
        "hours_vs_avg7",
        "hours_delta_lag1",
        "hours_delta_lag7",
        "util_7d",
        "recent_maint",
    ]

    index_cols = [
        "activity_date", "asset_id", "asset_tag", "site_id", "site_name",
        "hours_run", "expected_litres", "actual_litres", "variance_pct",
        "variance_pct_7d", "variance_pct_30d", "no_dispense_day",
        "fuel_burn_rate_lph",
    ]

    # drop the rolling warm-up, where the 7d columns are computed off < 7 days
    d["day_index"] = d.groupby("asset_id").cumcount()
    keep = d["day_index"] >= WARMUP_DAYS

    # Drop no-dispense days from the scored population. On those 462 rows
    # actual_litres is 0 by definition (the generator ran off its day tank and
    # no dispensing was recorded), which forces variance_pct to exactly -100.
    # They are an operational fact, not a consumption anomaly, and an outlier
    # detector isolates them trivially: an earlier run of this model flagged
    # them at 58% of all flags against an 8.3% base rate, burying the real
    # episodes. The litres actually dispensed around such a day are still seen
    # by the model through the 7- and 30-day rolling columns.
    keep &= ~d["no_dispense_day"]
    d = d[keep].copy()

    X = d[feature_cols].copy()
    # the lag columns are only blank inside the warm-up we just dropped, but
    # guard anyway so a re-export with different gaps cannot inject NaN
    X = X.fillna(X.median(numeric_only=True))

    return X, d[index_cols].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
def spike_label(idx: pd.DataFrame) -> np.ndarray:
    """1 where the asset-day falls inside an inferred intermittent-spike window."""
    y = np.zeros(len(idx), dtype=int)
    for tag, windows in SPIKE_WINDOWS.items():
        for start, end in windows:
            m = (
                (idx["asset_tag"] == tag)
                & (idx["activity_date"] >= pd.Timestamp(start))
                & (idx["activity_date"] <= pd.Timestamp(end))
            )
            y[m.to_numpy()] = 1
    return y


def chronic_label(idx: pd.DataFrame) -> np.ndarray:
    return idx["asset_tag"].isin(CHRONIC_ASSETS).astype(int).to_numpy()


def monthly_threshold_verdict() -> pd.DataFrame:
    """The flat-threshold baseline: one verdict per asset per month."""
    v = load_variance_by_asset()
    v["month"] = v["period_code"]
    return v[["asset_id", "asset_tag", "month", "variance_pct", "flag"]]
