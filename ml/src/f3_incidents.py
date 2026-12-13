"""
F3 (stretch) - incident text classification.

Two tasks on v_ml_incident_corpus: predict incident type from the free-text
report, and predict severity from the same text. The corpus is small (160 rows)
and heavily templated, so this script measures how much of any score is real
signal and how much is memorising repeated sentences.

Run:  .venv-ml/Scripts/python.exe ml/src/f3_incidents.py
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.pipeline import make_pipeline

import common as C

RANDOM_STATE = 42


def corpus_shape(df: pd.DataFrame) -> dict:
    n_unique = df["text"].nunique()
    dup = df["text"].value_counts()
    print(f"corpus: {len(df)} incidents, {n_unique} distinct sentences "
          f"({len(df) / n_unique:.1f} rows per distinct sentence)")

    # Does a sentence determine its type? its severity?
    g = df.groupby("text")
    type_pure = (g["label_type"].nunique() == 1).mean()
    sev_pure = (g["label_severity"].nunique() == 1).mean()
    print(f"  distinct sentences with a single type label:     {type_pure:.1%}")
    print(f"  distinct sentences with a single severity label: {sev_pure:.1%}")
    print("  -> a sentence that maps to exactly one label is a lookup, not a "
          "learned concept\n")
    return {
        "n_rows": int(len(df)),
        "n_distinct_texts": int(n_unique),
        "rows_per_distinct_text": round(float(len(df) / n_unique), 2),
        "sentence_determines_type_pct": round(float(type_pure) * 100, 1),
        "sentence_determines_severity_pct": round(float(sev_pure) * 100, 1),
        "max_duplicate_count": int(dup.max()),
    }


def evaluate(df: pd.DataFrame, target: str) -> dict:
    X, y = df["text"].to_numpy(), df[target].to_numpy()

    pipe = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1),
        LogisticRegression(max_iter=2000, class_weight="balanced",
                           random_state=RANDOM_STATE),
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    pred = cross_val_predict(pipe, X, y, cv=cv)

    dummy = DummyClassifier(strategy="most_frequent", random_state=RANDOM_STATE)
    dpred = cross_val_predict(dummy, X, y, cv=cv)

    acc, dacc = accuracy_score(y, pred), accuracy_score(y, dpred)
    f1m = f1_score(y, pred, average="macro", zero_division=0)
    df1m = f1_score(y, dpred, average="macro", zero_division=0)

    print(f"--- {target} ({len(np.unique(y))} classes) ---")
    print(f"  TF-IDF + logistic regression   accuracy={acc:.3f}  macro-F1={f1m:.3f}")
    print(f"  majority-class baseline        accuracy={dacc:.3f}  macro-F1={df1m:.3f}")
    print(f"  lift over baseline: {(acc - dacc) * 100:+.1f} accuracy points\n")
    print(classification_report(y, pred, zero_division=0))

    return {
        "n_classes": int(len(np.unique(y))),
        "accuracy": round(float(acc), 4),
        "macro_f1": round(float(f1m), 4),
        "baseline_accuracy": round(float(dacc), 4),
        "baseline_macro_f1": round(float(df1m), 4),
        "accuracy_lift_points": round(float(acc - dacc) * 100, 2),
        "report": classification_report(y, pred, zero_division=0, output_dict=True),
    }


def main() -> None:
    df = C.load_incidents()
    results: dict = {"corpus": corpus_shape(df)}

    results["label_type"] = evaluate(df, "label_type")
    results["label_severity"] = evaluate(df, "label_severity")

    # --- the honest read -------------------------------------------------
    t, s = results["label_type"], results["label_severity"]
    verdict = []
    if results["corpus"]["sentence_determines_type_pct"] > 90:
        verdict.append(
            "Type is recoverable from text, but the corpus maps each distinct "
            "sentence to a single type, so the classifier is performing a "
            "lookup over ~20 templates rather than generalising. It will not "
            "transfer to free-text reports written by real clerks."
        )
    if s["accuracy_lift_points"] < 10:
        verdict.append(
            "Severity is not learnable from this corpus: the same sentence "
            "appears at several severities, so the text carries no severity "
            "signal and the classifier cannot beat the majority class by a "
            "meaningful margin. This is a property of the seeded data, not a "
            "modelling failure."
        )
    results["verdict"] = verdict
    print("Verdict")
    for v in verdict:
        print(f"  - {v}")

    with open(C.OUT / "f3_metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("\nwrote outputs/f3_metrics.json")


if __name__ == "__main__":
    main()
