"""Evaluate the churn model and save plots to outputs/."""
from __future__ import annotations
import os, joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (classification_report, confusion_matrix,
                             ConfusionMatrixDisplay, RocCurveDisplay)

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, "outputs")


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    model = joblib.load(os.path.join(HERE, "models", "model.pkl"))
    X_te, y_te = joblib.load(os.path.join(HERE, "models", "test_split.pkl"))
    y_pred = model.predict(X_te)
    print(classification_report(y_te, y_pred, target_names=["Stayed", "Churned"]))

    ConfusionMatrixDisplay(confusion_matrix(y_te, y_pred),
                           display_labels=["Stayed", "Churned"]).plot(cmap="Oranges")
    plt.title("Customer Churn - Confusion Matrix"); plt.tight_layout()
    plt.savefig(os.path.join(OUT, "confusion_matrix.png"), dpi=120); plt.close()

    RocCurveDisplay.from_estimator(model, X_te, y_te)
    plt.title("Customer Churn - ROC Curve"); plt.tight_layout()
    plt.savefig(os.path.join(OUT, "roc_curve.png"), dpi=120); plt.close()
    print(f"Saved plots -> {OUT}")


if __name__ == "__main__":
    main()
