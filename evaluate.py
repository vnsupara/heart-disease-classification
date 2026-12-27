"""Final evaluation of the saved best model on the held-out test set.

Confusion matrix, CV stability, bootstrap 95% CIs, calibration curve + ECE,
prediction entropy, MDI feature importance, permutation importance.

    python evaluate.py      # run train.py first
"""
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import cross_validate

from preprocessing import SEED, get_split
from train import CV, RESULTS_DIR, SCORING

FIG_DIR = "figures"


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name), dpi=150)
    plt.close("all")


def bootstrap_ci(y_true, y_pred, metric, n=1000, ci=95):
    rng = np.random.default_rng(SEED)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    scores = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        scores.append(metric(y_true[idx], y_pred[idx]))
    lo = (100 - ci) / 2
    return np.mean(scores), np.percentile(scores, lo), np.percentile(scores, 100 - lo)


def expected_calibration_error(y_true, prob, n_bins=10):
    y_true, prob = np.asarray(y_true), np.asarray(prob)
    ids = np.digitize(prob, np.linspace(0, 1, n_bins + 1)[1:-1])
    ece = 0.0
    for b in range(n_bins):
        mask = ids == b
        if mask.any():
            ece += mask.mean() * abs(y_true[mask].mean() - prob[mask].mean())
    return ece


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    X_train, X_test, y_train, y_test = get_split()
    model = joblib.load(os.path.join(RESULTS_DIR, "best_model.joblib"))
    print(f"Model: {model.named_steps['model']}\n")

    # 1. Test-set metrics + confusion matrix
    y_pred = model.predict(X_test)
    print("--- Test set ---")
    print(f"Accuracy : {accuracy_score(y_test, y_pred):.3f}")
    print(f"Precision: {precision_score(y_test, y_pred):.3f}")
    print(f"Recall   : {recall_score(y_test, y_pred):.3f}")
    print(f"F1       : {f1_score(y_test, y_pred):.3f}")
    ConfusionMatrixDisplay.from_estimator(
        model, X_test, y_test, cmap=plt.cm.Blues,
        display_labels=["No Heart Disease (0)", "Heart Disease (1)"])
    plt.title("Confusion Matrix")
    save("6_confusion_matrix.png")

    # 2. CV stability (mean +/- std)
    print("\n--- 5-fold CV stability (train) ---")
    cv = cross_validate(model, X_train, y_train, cv=CV, scoring=SCORING, n_jobs=-1)
    for m in SCORING:
        s = cv[f"test_{m}"]
        print(f"{m.capitalize():<10}: {s.mean():.3f} ± {s.std():.3f}")

    # 3. Bootstrap 95% CI
    print("\n--- Bootstrap 95% CI (1000 resamples of test set) ---")
    for name, metric in [("Recall", recall_score), ("F1", f1_score)]:
        mean, lo, hi = bootstrap_ci(y_test, y_pred, metric)
        print(f"{name:<7}: {mean:.3f} (95% CI: [{lo:.3f}, {hi:.3f}])")

    # 4. Calibration curve + ECE
    probs = model.predict_proba(X_test)
    prob_pos = probs[:, 1]
    frac, mean_pred = calibration_curve(y_test, prob_pos, n_bins=10)
    plt.figure(figsize=(6, 4))
    plt.plot(mean_pred, frac, marker="o", linewidth=2, label="Random Forest")
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Perfectly Calibrated")
    plt.xlabel("Mean Predicted Probability"); plt.ylabel("Fraction of Positives (True Risk)")
    plt.title("Calibration Curve (Reliability Diagram)"); plt.legend()
    save("7_calibration_curve.png")
    print(f"\nExpected Calibration Error: {expected_calibration_error(y_test, prob_pos):.4f}")

    # 5. Entropy
    entropy = -np.sum(probs * np.log2(probs + 1e-9), axis=1)
    print(f"Mean Entropy: {entropy.mean():.3f}")

    # 6. MDI feature importance (tree models only)
    clf = model.named_steps["model"]
    if hasattr(clf, "feature_importances_"):
        fi = pd.DataFrame({"Feature": X_train.columns, "Importance": clf.feature_importances_}) \
            .sort_values("Importance", ascending=False)
        print("\n--- Feature importance (MDI) ---\n" + fi.round(3).to_string(index=False))
        plt.figure(figsize=(10, 6))
        sns.barplot(data=fi, x="Importance", y="Feature", hue="Feature", legend=False)
        plt.title("Random Forest Feature Importances")
        plt.xlabel("Mean Decrease in Impurity (Importance Score)"); plt.ylabel("Predictor")
        save("8_feature_importance.png")

    # 7. Permutation importance
    perm = permutation_importance(model, X_test, y_test, n_repeats=10,
                                  random_state=SEED, n_jobs=-1)
    order = perm.importances_mean.argsort()
    perm_df = pd.DataFrame(perm.importances[order].T, columns=X_test.columns[order])
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=perm_df, orient="h", palette="Blues")
    plt.title("Permutation Importance on Test Set")
    plt.xlabel("Decrease in Performance Metric"); plt.ylabel("Predictor")
    save("9_permutation_importance.png")

    print(f"\nEvaluation figures saved to {FIG_DIR}/")


if __name__ == "__main__":
    main()
