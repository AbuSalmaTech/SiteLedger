# SiteLedger — Machine Learning track

Deliverables F1 (consumption anomaly detection), F2 (consumption forecasting)
and F3 (incident-text stretch), built against the Data track's frozen CSV
hand-off from `05_ml_exports.sql`.

Every number below is measured, not asserted, and the honest limitations are
stated alongside the wins. Where a metric depends on labels that were inferred
rather than delivered, it says so.

## Running it

```bash
python -m venv .venv-ml
.venv-ml\Scripts\activate
pip install -r ml/requirements.txt
```

```bash
cd ml/src && python f1_anomaly.py && python f2_forecast.py && python f3_incidents.py
```

Outputs land in `ml/outputs/`. All three scripts are deterministic
(`random_state=42`).

## The data

`ml/data/` is a frozen snapshot of the five delivered CSVs. Row counts and
integrity were verified before any modelling:

| File | Rows | Notes |
|---|---|---|
| `ml_asset_daily_features.csv` | 5,611 | 31 generators × 181 days (2026-01-01 → 06-30) |
| `ml_weak_labels.csv` | 5,611 | joins 1:1 on `(asset_id, activity_date)`, no orphans |
| `ml_site_daily_consumption.csv` | 1,448 | 8 sites × 181 days, no blanks |
| `variance_by_asset.csv` | 186 | 31 assets × 6 monthly periods |
| `ml_incident_corpus.csv` | 160 | 8 type labels, 4 severity labels |

The only blanks in the feature table are the expected lag warm-ups (31 rows on
`hours_run_lag1`, 217 on `hours_run_lag7` — one and seven per asset).

### Evaluation labels are inferred, not delivered

`data/_leak_manifest.txt`, the answer key named in section 10 of the
data-structure doc, was **not** part of the hand-off. The label sets in
`src/common.py` were therefore reconstructed by matching the four finding
classes the doc describes against the delivered data:

- **Chronic over-consumption** — five generators at a sustained 19–33% lift.
  Recovered as the five assets whose mean `variance_pct_7d` sits in exactly
  that band, which are also the only five flagged `high` in all six monthly
  periods. High confidence: `KN-FACT07-GEN-01`, `PH-CAMP01-GEN-02`,
  `DT-WHSE04-GEN-01`, `LA-OFFC05-GEN-02`, `PH-CAMP01-GEN-03`.
- **Intermittent spikes** — four generators that behave normally then spike.
  Recovered as sustained excursions (`variance_pct_7d ≥ 15%` for ≥ 3
  consecutive days) outside the chronic five: `AB-TOWR06-GEN-01`,
  `PH-FLOW02-GEN-04`, `PH-FLOW02-GEN-05`, `AK-CAMP08-GEN-04`. Confident on the
  assets, approximate on the window boundaries.

**Ask the Data track for the manifest.** Every F1 metric should be re-run
against it before the demo; the assets are very likely right, the exact day
boundaries are not.

## F1 — consumption anomaly detection

Isolation Forest (400 trees, `contamination=0.06`) on 12 engineered features,
`RobustScaler`-normalised. 4,946 scored asset-days.

### Two decisions that drive the result

**No-dispense days are excluded from scoring.** 462 rows carry
`no_dispense_day = t`, where `actual_litres` is 0 by definition and
`variance_pct` is therefore exactly −100. A first run included them and they
took **58% of all flags against an 8.3% base rate** — the detector was
isolating an operational fact (the generator ran off its day tank) and burying
the real episodes. The litres actually dispensed around such a day are still
seen through the 7- and 30-day rolling columns.

**Three columns are excluded as leaky.** `variance_zscore` is what
`ml_weak_labels.label_zscore_flag` is thresholded from, so training on it and
scoring against that label would only prove the model relearned the rule —
precisely what section 6 of the data-structure doc warns against.
`asset_mean_variance_pct` and `asset_stddev_variance_pct` are computed over the
whole six-month window, leaking future information into every row.

Output is split the way `fn_variance_flag` splits it: only positive variance
counts as a fuel-loss candidate. The negative side is reported separately as
meter / burn-rate data-quality candidates — a real finding, just a different
one. Of 297 anomalies: **272 fuel-loss, 25 data-quality**.

### Results — intermittent spike episodes (70 positive asset-days)

| Detector | Precision | Recall | F1 | Days flagged | PR-AUC |
|---|---|---|---|---|---|
| **Isolation Forest** | 0.243 | **0.943** | 0.386 | **272** | 0.674 |
| Monthly threshold (`high`) | 0.029 | 0.371 | 0.054 | 901 | — |
| Monthly threshold (`high`+`medium`) | 0.063 | 0.943 | 0.118 | 1,045 | — |

The headline is not recall, it's **localisation**. The monthly threshold can
match the model's 0.943 recall only by carpet-flagging entire asset-months —
1,045 days of review to find 70. The model reaches the same recall in **272
days, a 3.8× smaller review queue**, and points at the specific week rather
than the month.

### Results — chronic over-consumers (control)

| Detector | Precision | Recall |
|---|---|---|
| Isolation Forest | 0.574 | 0.191 |
| Monthly threshold (`high`) | 0.905 | **1.000** |

**The model deliberately does not chase these, and that is the correct
behaviour.** A chronically over-consuming generator's elevated burn *is* its
normal, so an unsupervised outlier detector treats it as unremarkable. The flat
threshold catches all five perfectly. The two layers are complementary, not
competing: keep the threshold for chronic loss, add the model for episodic.

### The WBS milestone

> *MILESTONE: ML flags a leak the flat threshold missed.*

**46 asset-days** are flagged by the model inside asset-months the flat
threshold rated `normal`. Four of them fall inside an inferred spike window:

> **`AB-TOWR06-GEN-01`, 2026-03-18 → 03-22**, peaking at 48.8% 7-day variance —
> inside a March the monthly threshold rated `normal`.

That is the demo case, and it is real. The remaining 42 concentrate on the
three lowest-utilisation assets (`AB-TOWR06-GEN-01/02`, `LA-OFFC05-GEN-01`) at
14–21% mean 7-day variance. Some are likely genuine episodes outside my
inferred windows; some are low-utilisation noise. **Precision on that residual
is genuinely uncertain until the manifest arrives** — it should not be claimed
as 46 catches.

### Do not use `label_missed_by_threshold` as the milestone evidence

The column fires on only 12 rows, and all 12 were inspected: **eight are in
2026-01-01 → 01-04**, where the rolling z-score is computed off a 1–3 day
baseline — a warm-up artifact, not a missed leak. A ninth is a no-dispense day
at −100% variance. None is a real detection. Presenting those rows at the demo
would not survive the first question.

For reference only (never a training target), the model agrees with
`label_threshold_flag` at **P=0.974, PR-AUC=0.865** without ever having seen it.

## F2 — site consumption forecasting

`HistGradientBoostingRegressor` predicting `litres_dispensed` per site at 1-day
and 7-day horizons. Trained on 2026-01-01 → 04-30, tested on 05-01 → 06-30, split
on the date being predicted so no test-period target can leak in through a lag.
Every feature is lagged: same-day run-hours and same-day dispensing are excluded,
because neither is known when the forecast is made.

| Horizon | Model MAE | Seasonal-naive | 7-day moving avg | Improvement |
|---|---|---|---|---|
| h=1 | **459.4 L** (24.3% MAPE) | 583.3 L | 644.5 L | **+21.2%** |
| h=7 | **466.2 L** (24.8% MAPE) | 583.3 L | 645.0 L | **+20.1%** |

The seasonal-naive baseline predicts the actual for the same weekday one week
before the *target* day. An earlier version of this script used `y(t−7)` at both
horizons, which is the wrong comparison and flattered the model by ~7 points at
h=1; the table above is the corrected figure.

### Where it works and where it does not

| Site | MAPE h=1 | vs baseline |
|---|---|---|
| Kano Processing Plant | 8.7% | 18.0% |
| Rumuola Base Camp | 10.1% | 18.3% |
| Obigbo Flow Station | 11.0% | 16.9% |
| Warri Central Warehouse | 19.3% | 25.3% |
| Eket Shore Camp | 28.0% | 33.4% |
| Yenagoa Operations Camp | 28.9% | 40.1% |
| Lekki Head Office | 45.1% | 50.1% |
| Gwagwalada Tower Cluster | 46.7% | 52.7% |

Forecasting is deployable at the three high-volume, regular-consumption sites
(~9–11% MAPE — good enough to drive a `low_stock` notification). At Lekki Head
Office and Gwagwalada Tower Cluster the daily series is too lumpy: 45–56% MAPE,
and **at h=7 Gwagwalada is actually worse than the moving-average baseline
(55.8% vs 53.6%)**. Ship it per-site, not fleet-wide, and suppress it where it
does not beat the baseline.

## F3 — incident text (stretch)

TF-IDF + logistic regression, 5-fold stratified CV on 160 incidents.

| Task | Accuracy | Majority baseline | Verdict |
|---|---|---|---|
| `label_type` | **1.000** | 0.294 | Not a real result — see below |
| `label_severity` | 0.312 | 0.481 | **Worse than the baseline** |

The corpus has **22 distinct sentences across 160 rows** (7.3 rows each).
**100% of distinct sentences map to exactly one type**, so perfect type accuracy
is a lookup over ~20 templates, not a learned concept — it will not transfer to
free text written by real clerks. Only **4.5% of sentences map to a single
severity**: the same sentence appears as `low`, `medium`, `high` and `critical`,
so the text carries no severity signal at all, and the classifier scores 16.9
points *below* simply guessing the majority class.

This is a property of the seeded corpus, not a modelling failure. F3 should stay
a stretch goal and be re-attempted only on real incident text.

## Model interface for the Cloud track

`src/predict.py` is the ML side of the model-API contract (WBS 3.1). Cloud wraps
`score_asset_days(rows)` in the deployed endpoint; Full Stack calls it with rows
shaped like `mv_ml_asset_daily_features`.

```python
from predict import score_asset_days, model_info
out = score_asset_days(rows)
```

Each record returns `anomaly_score`, `is_anomaly`, `flag_kind`
(`fuel_loss` | `data_quality` | `None`) and a plain-English `reason`, e.g.
*"7-day consumption is 15.2% above what run-hours predict, and pulling away from
the 30-day trend (3.1%)"*. The flag threshold is pinned into
`outputs/f1_model.joblib` at the score corresponding to the fitted
contamination, so a served prediction cannot drift from what was measured here.

## Outputs

| File | What it is |
|---|---|
| `f1_scored_asset_days.csv` | all 4,946 scored asset-days, ranked |
| `f1_top_anomalies.csv` | top 40 for the demo |
| `f1_metrics.json` | every F1 number in this README |
| `f1_model.joblib` | persisted model + scaler + pinned threshold |
| `f2_forecasts.csv` | test-period predictions vs actuals, both horizons |
| `f2_metrics.json` | F2 metrics, overall and per site |
| `f3_metrics.json` | F3 metrics and the corpus-shape diagnosis |

## Open items

1. **`_leak_manifest.txt` from the Data track** — all F1 spike metrics are
   against inferred labels until it lands.
2. **F1 precision (0.243) is honest but low.** It buys a 3.8× smaller review
   queue than the incumbent; it does not produce a clean list. Worth tuning
   contamination against the manifest once available.
3. **The 181-day window gives one train/test split.** Rolling-origin
   cross-validation would give a firmer F2 number; there is not enough history
   here for it to mean much yet.
