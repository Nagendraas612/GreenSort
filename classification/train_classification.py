"""
Project GreenSort - Member 2: Waste-Category Classification
M V Gowri Urs

Usage:
    python train_classification.py --csv path/to/cleaned_dataset.csv

Outputs (in ./outputs):
    waste_classifier.joblib / waste_classifier.pkl  (best pipeline: preprocessing + model)
    model_comparison.csv                            (Logistic Regression vs Random Forest vs Gradient Boosting)
    classification_report.csv                       (per-class precision / recall / F1 / support)
    confusion_matrix.png / confusion_matrix.csv
    input_schema.json                               (EXACT columns the app form must send, in order)
    segregation_guidance.json                       (guidance text per predicted category)
    metrics.json                                    (headline metrics + feature/target info)

Leakage control:
    Directly label-derived / downstream columns are NEVER used as inputs:
    Record_ID, Treatment_Method / Disposal Method (chosen after waste type is known),
    Sustainability_Index, Waste_Management_Performance_Level, Sustainability_Category
    (computed target variables), and identifier columns (City/State/Lat/Long/Landfill Name).
    Inputs are the observed operational profile of a waste-stream record.
"""

import argparse
import json
import pickle
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# --- Schema for the 20K / v2 Kaggle file (Waste_Management_India_20K.csv) ---
TARGET_20K = "Waste_Type"
# Frozen team schema (Nagendra via Dia, 23 Dec 2026): exactly these 6 inputs, in this order.
FEATURES_20K = [
    "Season",
    "City_Category",
    "Population_Density",
    "Daily_Waste_Generation_Tons",
    "Recycling_Rate",
    "Municipal_Efficiency_Score",
]

# --- Schema fallback for the older 850-row Kaggle file ---
TARGET_OLD = "Waste Type"
FEATURES_OLD = [
    "Waste Generated (Tons/Day)",
    "Recycling Rate (%)",
    "Population Density (People/km²)",
    "Municipal Efficiency Score (1-10)",
    "Cost of Waste Management (₹/Ton)",
    "Awareness Campaigns Count",
    "Landfill Capacity (Tons)",
    "Year",
]

SEGREGATION_GUIDANCE = {
    "Organic": "Green bin: food and garden waste. Send for composting or biogas; keep plastic, glass and metal out so the compost stays clean.",
    "Plastic": "Dry recyclable bin: rinse and dry plastic, separate by type where possible, and send to plastic recycling. Do not mix with wet/organic waste.",
    "Paper": "Dry recyclable bin: keep paper and cardboard clean and dry; wet or food-soiled paper cannot be recycled and goes with organic waste.",
    "Glass": "Dry recyclable bin: rinse glass bottles/jars, wrap broken glass safely and label it, and send to glass recycling.",
    "Metal": "Dry recyclable bin: rinse metal cans/containers and send to scrap-metal recycling; keep sharp edges wrapped.",
    "E-Waste": "Special collection only: batteries, electronics and cables go to an authorised e-waste collection centre. Never put in household bins or landfill.",
    "Construction": "Construction & demolition stream: separate concrete, bricks, wood and metal at site and send to a C&D waste processing facility; do not mix with municipal waste.",
    "Biomedical": "Yellow/red biomedical bags as applicable: sharps in puncture-proof containers, handled only by authorised biomedical waste handlers for incineration/treatment.",
    "Hazardous": "Hazardous waste stream: chemicals, paints, oils and solvents in sealed labelled containers to an authorised hazardous-waste facility. Never pour into drains or mix with household waste.",
}


def make_onehot():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # scikit-learn < 1.2
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True, help="Path to the shared cleaned CSV")
    parser.add_argument("--outdir", default=str(Path(__file__).parent / "outputs"))
    args = parser.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv, low_memory=False)
    if TARGET_20K in df.columns:
        target, features = TARGET_20K, FEATURES_20K
    elif TARGET_OLD in df.columns:
        target, features = TARGET_OLD, FEATURES_OLD
    else:
        raise SystemExit(f"Target column not found. Columns are: {list(df.columns)}")

    missing = [c for c in features if c not in df.columns]
    if missing:
        raise SystemExit(
            f"Missing feature columns {missing}. Update FEATURES at the top of this script "
            "to the team's frozen column list, then re-run."
        )

    data = df[features + [target]].dropna(subset=[target]).copy()
    X, y = data[features], data[target].astype(str)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    categorical = [c for c in features if not pd.api.types.is_numeric_dtype(data[c])]
    numeric = [c for c in features if c not in categorical]

    preprocessor = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", make_onehot()),
                    ]
                ),
                categorical,
            ),
        ]
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1,
            class_weight="balanced_subsample",
        ),
        "Gradient Boosting": HistGradientBoostingClassifier(random_state=42),
    }

    rows, fitted = [], {}
    for name, model in models.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rows.append(
            {
                "model": name,
                "accuracy": round(accuracy_score(y_test, pred), 4),
                "macro_f1": round(f1_score(y_test, pred, average="macro"), 4),
                "weighted_f1": round(f1_score(y_test, pred, average="weighted"), 4),
            }
        )
        fitted[name] = (pipe, pred)
        print(rows[-1])

    comparison = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    comparison.to_csv(outdir / "model_comparison.csv", index=False)

    best_name = comparison.iloc[0]["model"]
    best_pipe, best_pred = fitted[best_name]
    labels = sorted(y.unique())

    report = classification_report(
        y_test, best_pred, labels=labels, output_dict=True, zero_division=0
    )
    pd.DataFrame(report).transpose().to_csv(outdir / "classification_report.csv")

    cm = confusion_matrix(y_test, best_pred, labels=labels)
    pd.DataFrame(cm, index=labels, columns=labels).to_csv(outdir / "confusion_matrix.csv")

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="left")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted waste category")
    ax.set_ylabel("Actual waste category")
    ax.set_title(f"GreenSort waste classification - {best_name}\nConfusion matrix (test set)")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    fig.savefig(outdir / "confusion_matrix.png", dpi=200)
    plt.close(fig)

    # Full pipeline (preprocessing + classifier) - Nagendra's Flask app loads
    # models/classifier_model.joblib and calls predict on a raw DataFrame.
    joblib.dump(best_pipe, outdir / "classifier_model.joblib")
    joblib.dump(best_pipe, outdir / "waste_classifier.joblib")
    with open(outdir / "waste_classifier.pkl", "wb") as f:
        pickle.dump(best_pipe, f)

    schema = {
        "target": target,
        "classes": labels,
        "best_model": best_name,
        "input_columns_in_exact_order": features,
        "columns": [
            {
                "name": c,
                "type": "categorical" if c in categorical else "numeric",
                "allowed_values": sorted(data[c].dropna().astype(str).unique().tolist())
                if c in categorical
                else None,
                "example": str(data[c].dropna().iloc[0]),
                "median": float(data[c].median()) if c in numeric else None,
                "min": float(data[c].min()) if c in numeric else None,
                "max": float(data[c].max()) if c in numeric else None,
            }
            for c in features
        ],
        "note": "App form must send a one-row DataFrame with exactly these column names, in this order, to model.predict().",
    }
    (outdir / "input_schema.json").write_text(json.dumps(schema, indent=2), encoding="utf-8")
    (outdir / "segregation_guidance.json").write_text(
        json.dumps({k: SEGREGATION_GUIDANCE[k] for k in labels if k in SEGREGATION_GUIDANCE}, indent=2),
        encoding="utf-8",
    )

    metrics = {
        "dataset_rows_used": int(len(data)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "target": target,
        "features": features,
        "classes": labels,
        "best_model": best_name,
        "accuracy": float(accuracy_score(y_test, best_pred)),
        "macro_f1": float(f1_score(y_test, best_pred, average="macro")),
        "weighted_f1": float(f1_score(y_test, best_pred, average="weighted")),
        "model_comparison": rows,
    }
    (outdir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    classifier_metrics = {
        "Accuracy": round(metrics["accuracy"], 4),
        "F1_macro": round(metrics["macro_f1"], 4),
        "F1_weighted": round(metrics["weighted_f1"], 4),
        "best_model": best_name,
        "target": target,
        "input_columns": features,
        "per_class": {
            label: {
                "precision": round(report[label]["precision"], 4),
                "recall": round(report[label]["recall"], 4),
                "f1": round(report[label]["f1-score"], 4),
                "support": int(report[label]["support"]),
            }
            for label in labels
        },
        "model_comparison": rows,
    }
    (outdir / "classifier_metrics.json").write_text(
        json.dumps(classifier_metrics, indent=2), encoding="utf-8"
    )
    print(f"\nBest model: {best_name}")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
