# SiteLedger — Machine Learning track: deliverables register

Identification list for hand-off and sign-off. Full method and caveats are in
[README.md](README.md); this file is the checklist.

**Track:** Machine Learning · **Owner:** ML Lead / ML Engineer
**RACI:** ML is R/A on "Anomaly detection + forecasting" (Roles doc, Part 2)
**Input:** Data track CSV hand-off from `sql/05_ml_exports.sql`
**Status date:** 2026-08-31

---

## A. WBS work packages

| # | WBS ID | Phase | Work package (as written in the WBS) | Status |
|---|---|---|---|---|
| A1 | **1.6** | 1 — Logging & Storage | Exploratory analysis of seeded consumption data; define anomaly features | ✅ Complete |
| A2 | **2.4** | 2 — Reconciliation Engine | Build v1 consumption anomaly detection on seeded data | ✅ Complete |
| A3 | **3.1** | 3 — Intelligence & Retention | Tune anomaly detection + build consumption forecasting; deploy model endpoint | ◐ Model + interface complete; **endpoint deploy is Cloud's** |

---

## B. Model deliverables

| # | ID | Deliverable | Primary artefact | Status |
|---|---|---|---|---|
| B1 | **F1** | Consumption anomaly detection (Isolation Forest, per-asset daily) | `src/f1_anomaly.py` → `outputs/f1_model.joblib` | ✅ Complete |
| B2 | **F2** | Site consumption forecasting (gradient boosting, h=1 and h=7) | `src/f2_forecast.py` → `outputs/f2_forecasts.csv` | ✅ Complete, **deploy per-site** |
| B3 | **F3** | Incident-text classification (stretch) | `src/f3_incidents.py` → `outputs/f3_metrics.json` | ⚠ Complete but **not viable on this corpus** |
| B4 | — | Model scoring interface for the Cloud track | `src/predict.py` | ✅ Complete |
| B5 | — | Feature engineering + evaluation-label module | `src/common.py` | ✅ Complete |

---

## C. Code artefacts

| # | Path | What it is | Lines |
|---|---|---|---|
| C1 | `ml/src/common.py` | Loaders, F1 feature builder, leakage exclusions, inferred evaluation labels | 214 |
| C2 | `ml/src/f1_anomaly.py` | F1 training, evaluation against the flat-threshold baseline, model persistence | 210 |
| C3 | `ml/src/f2_forecast.py` | F2 lagged-feature construction, time-split training, baseline comparison | 187 |
| C4 | `ml/src/f3_incidents.py` | F3 corpus diagnosis + CV classification for type and severity | 124 |
| C5 | `ml/src/predict.py` | `score_asset_days()` / `model_info()` — the model-API contract | 146 |
| C6 | `ml/requirements.txt` | Pinned: numpy 2.5.2, pandas 3.0.5, scikit-learn 1.9.0, scipy 1.18.1, joblib 1.5.3, matplotlib 3.11.1 | 6 |

All scripts deterministic (`random_state=42`) and verified to run clean end-to-end.

---

## D. Output artefacts

| # | Path | Contents |
|---|---|---|
| D1 | `ml/outputs/f1_model.joblib` | Fitted Isolation Forest + RobustScaler + pinned score threshold (0.5637) + feature contract |
| D2 | `ml/outputs/f1_scored_asset_days.csv` | All 4,946 scored asset-days, ranked by anomaly score |
| D3 | `ml/outputs/f1_top_anomalies.csv` | Top 40 anomalies — the demo shortlist |
| D4 | `ml/outputs/f1_metrics.json` | Every F1 metric, config and the milestone result |
| D5 | `ml/outputs/f2_forecasts.csv` | Test-period predictions vs actuals, both horizons, all 8 sites |
| D6 | `ml/outputs/f2_metrics.json` | F2 metrics overall and per site, vs both baselines |
| D7 | `ml/outputs/f3_metrics.json` | F3 metrics plus the corpus-shape diagnosis |

---

## E. Documentation

| # | Path | What it is |
|---|---|---|
| E1 | `ml/README.md` | Method, results, design decisions, limitations, open items |
| E2 | `ml/DELIVERABLES.md` | This register |

---

## F. Input data received (frozen snapshot in `ml/data/`)

| # | File | Rows | Integrity |
|---|---|---|---|
| F-in1 | `ml_asset_daily_features.csv` | 5,611 | ✅ 31 generators × 181 days; only lag warm-up blanks |
| F-in2 | `ml_weak_labels.csv` | 5,611 | ✅ joins 1:1, no orphans |
| F-in3 | `ml_site_daily_consumption.csv` | 1,448 | ✅ 8 sites × 181 days, zero blanks |
| F-in4 | `variance_by_asset.csv` | 186 | ✅ 31 assets × 6 periods |
| F-in5 | `ml_incident_corpus.csv` | 160 | ⚠ only 22 distinct sentences |
| F-in6 | `data/_leak_manifest.txt` | — | ❌ **NOT RECEIVED** |

---

## G. Milestone evidence

**WBS Phase 3 milestone:** *"ML anomaly catches ≥ 1 case the fixed threshold missed."*

| Item | Evidence |
|---|---|
| Status | ✅ **Met** |
| Case | `AB-TOWR06-GEN-01`, 2026-03-18 → 03-22 |
| Signal | 7-day variance peaking at **48.8%** |
| Why the threshold missed it | March rated `normal` in `variance_by_asset.csv` — the monthly average washes out a 5-day episode |
| Supporting result | Model reaches the threshold's recall (0.943) on spike episodes using **272 flagged days vs 1,045** — a 3.8× smaller review queue |
| Reproduce | `cd ml/src && python f1_anomaly.py`, section C of the output |

---

## H. Open items / not delivered

| # | Item | Owner | Impact |
|---|---|---|---|
| H1 | `_leak_manifest.txt` not received | Data track | All F1 spike metrics are against **inferred** labels; assets high-confidence, day boundaries approximate |
| H2 | Model endpoint not deployed | Cloud track | `src/predict.py` is ready to wrap; ML has no deploy scope |
| H3 | F1 precision 0.243 | ML | Honest but low — buys a smaller queue, not a clean list. Tune contamination once H1 lands |
| H4 | F2 unusable at 2 of 8 sites | ML | Lekki Head Office and Gwagwalada Tower Cluster at 45–56% MAPE; Gwagwalada **worse than baseline** at h=7 — suppress there |
| H5 | F3 not viable | ML | Type accuracy 1.000 is a 22-template lookup; severity 0.312 vs 0.481 majority baseline. Re-attempt on real clerk-written text only |
| H6 | `label_missed_by_threshold` unusable as evidence | Data track | All 12 rows inspected: 8 are Jan 1–4 rolling warm-up artifacts, 1 is a no-dispense day. Do **not** cite at demo — use G above instead |

---

## I. Sign-off

| Role | Name | Date | Signature |
|---|---|---|---|
| ML Lead | | | |
| Data track (confirms H1, H6) | | | |
| Cloud track (accepts B4 for H2) | | | |
| Facilitator / Product Owner | | | |
