# SiteLedger

Anomaly detection and consumption forecasting for generator fuel across multiple sites, built on a **synthetic** dataset by a five-person team, with me as ML Lead.

> **My role:** ML Lead on a team of 5. I wrote the code in this repository, which is the project's machine learning track.
> **Data:** synthetic (seeded) operational data. Results show how the methods behave on this dataset and have **not** been validated on real operations.

## What it does

SiteLedger looks at daily generator run-hours and fuel dispensing and answers two questions:

1. **Anomaly detection (F1):** which generator-days look like fuel loss, or like a meter/burn-rate data problem?
2. **Forecasting (F2):** how much fuel will each site dispense tomorrow, and a week from now?

A third stretch task (F3, incident-text classification) was attempted and documented as **not viable** on this corpus. See the write-up for why.

## Headline results (all measured, with limitations stated)

| Task | Method | Result |
|---|---|---|
| F1 anomaly detection | Isolation Forest, 12 engineered features | Recall **0.943** on intermittent-spike days with a **3.8x smaller review queue** (272 flagged days vs 1,045) than a monthly threshold at the same recall |
| F2 forecasting | HistGradientBoostingRegressor, lagged features, time-based split | **+21.2%** MAE improvement at 1 day and **+20.1%** at 7 days over a seasonal-naive baseline |
| F3 incident text | TF-IDF + logistic regression | Not a real result: perfect type accuracy comes from a ~22-template corpus; severity is worse than the baseline |

Honest caveats (also in the full write-up):

- F1 precision is **0.243**: it shrinks the review queue, it does not produce a clean list.
- The evaluation labels were **inferred** from the delivered data because the answer-key file was not part of the hand-off, so asset identification is high-confidence but exact day boundaries are approximate.
- Forecasting works well at three regular, high-volume sites (about 9-11% MAPE) but is unreliable at two sites, where it should be suppressed.

## Dataset (synthetic)

| File | Rows | Notes |
|---|---|---|
| `ml_asset_daily_features.csv` | 5,611 | 31 generators x 181 days (2026-01-01 to 06-30) |
| `ml_weak_labels.csv` | 5,611 | joins 1:1 on `(asset_id, activity_date)` |
| `ml_site_daily_consumption.csv` | 1,448 | 8 sites x 181 days |
| `variance_by_asset.csv` | 186 | 31 assets x 6 monthly periods |
| `ml_incident_corpus.csv` | 160 | 8 type labels, 4 severity labels |

## Repository layout

```
ml/
├── README.md          # full method, results, limitations, open items
├── DELIVERABLES.md    # deliverables register
├── requirements.txt
├── data/              # frozen synthetic CSV snapshot
├── outputs/           # metrics (JSON), scored asset-days, forecasts, persisted model
└── src/
    ├── common.py      # loaders, feature engineering, leakage exclusions, labels
    ├── f1_anomaly.py  # anomaly detection
    ├── f2_forecast.py # forecasting
    ├── f3_incidents.py# incident-text stretch task
    └── predict.py     # score_asset_days() interface for serving
```

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r ml/requirements.txt
cd ml/src
python f1_anomaly.py && python f2_forecast.py && python f3_incidents.py
```

Scripts are deterministic (`random_state=42`). Outputs are written to `ml/outputs/`.

## Read more

The full method, design decisions (for example, why no-dispense days are excluded and which columns are dropped as leaky) and open items are in [`ml/README.md`](ml/README.md).

## Contact

**Usman Alhassan** · Abuja, Nigeria · [LinkedIn](https://www.linkedin.com/in/usman-alhassan-157256344)
