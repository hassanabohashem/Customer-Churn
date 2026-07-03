"""Train the churn classifier and persist the pipeline.

Usage:
    python src/train.py
"""
from __future__ import annotations
import argparse, os, joblib
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline

from data_preprocessing import load_data, split_features_target, build_preprocessor


def main(data_path: str, out_path: str) -> None:
    df = load_data(data_path)
    X, y = split_features_target(df)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    model = Pipeline([
        ("prep", build_preprocessor(X)),
        ("clf", GradientBoostingClassifier(random_state=42)),
    ])
    cv = cross_val_score(model, X_tr, y_tr, cv=5, scoring="roc_auc", n_jobs=-1)
    print(f"5-fold CV ROC-AUC: {cv.mean():.4f} (+/- {cv.std():.4f})")
    model.fit(X_tr, y_tr)
    print(f"Hold-out accuracy: {model.score(X_te, y_te):.4f}")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    joblib.dump(model, out_path)
    joblib.dump((X_te, y_te), os.path.join(os.path.dirname(out_path), "test_split.pkl"))
    print(f"Saved model -> {out_path}")


if __name__ == "__main__":
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(here, "data", "telco_customer_churn.csv"))
    ap.add_argument("--out", default=os.path.join(here, "models", "model.pkl"))
    a = ap.parse_args()
    main(a.data, a.out)
