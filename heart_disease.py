"""Heart disease binary classification

Cleans the data, compares 5 models with 5-fold CV, evaluates the best on a
held-out test set, and saves figures to figures/.

    python heart_disease.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_validate, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
CONTINUOUS = ["age", "resting bp s", "cholesterol", "max heart rate", "oldpeak"]
FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)


# ---------------------------------------------------------------- data
def load_and_clean(path="data/heart_data.csv"):
    df = pd.read_csv(path)
    df = df.drop_duplicates()                      # 272 overlapping rows across sources
    df = df[df["resting bp s"] != 0]               # 1 row, MCAR
    df["cholesterol"] = df["cholesterol"].replace(0, np.nan)  # imputed in pipeline
    return df.reset_index(drop=True)


class GroupMedianImputer(BaseEstimator, TransformerMixin):
    """Fill missing cholesterol with the (sex, chest pain type) median, fit on train only."""

    def fit(self, X, y=None):
        self.medians_ = X.groupby(["sex", "chest pain type"])["cholesterol"].median()
        self.global_ = X["cholesterol"].median()
        return self

    def transform(self, X):
        X = X.copy()
        keys = pd.MultiIndex.from_frame(X[["sex", "chest pain type"]])
        fill = pd.Series(self.medians_.reindex(keys).to_numpy(), index=X.index)
        X["cholesterol"] = X["cholesterol"].fillna(fill).fillna(self.global_)
        return X


def pipeline(model, scale):
    steps = [("impute", GroupMedianImputer())]
    if scale:
        steps.append(("scale", ColumnTransformer(
            [("num", StandardScaler(), CONTINUOUS)], remainder="passthrough")))
    steps.append(("model", model))
    return Pipeline(steps)


# ---------------------------------------------------------------- eda
def eda(df):
    d = df.copy()
    d["cholesterol"] = d["cholesterol"].fillna(
        d.groupby(["sex", "chest pain type"])["cholesterol"].transform("median"))

    sns.countplot(x="target", data=d, hue="target", legend=False)
    plt.title("Distribution of Heart Disease")
    plt.savefig(f"{FIG_DIR}/target_distribution.png", dpi=150); plt.close()

    sns.scatterplot(data=d, x="age", y="max heart rate", hue="target", alpha=0.7, palette="Set2")
    plt.title("Age vs. Max Heart Rate")
    plt.savefig(f"{FIG_DIR}/age_vs_max_hr.png", dpi=150); plt.close()

    sns.countplot(data=d, x="chest pain type", hue="target", palette="Set2")
    plt.title("Heart Disease by Chest Pain Type")
    plt.savefig(f"{FIG_DIR}/chest_pain.png", dpi=150); plt.close()


# ---------------------------------------------------------------- eval helpers
def bootstrap_ci(y_true, y_pred, metric, n=1000):
    rng = np.random.default_rng(SEED)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    scores = [metric(y_true[i], y_pred[i])
              for i in (rng.integers(0, len(y_true), len(y_true)) for _ in range(n))]
    return np.mean(scores), np.percentile(scores, 2.5), np.percentile(scores, 97.5)


def ece(y_true, prob, n_bins=10):
    y_true, prob = np.asarray(y_true), np.asarray(prob)
    ids = np.digitize(prob, np.linspace(0, 1, n_bins + 1)[1:-1])
    return sum((ids == b).mean() * abs(y_true[ids == b].mean() - prob[ids == b].mean())
               for b in range(n_bins) if (ids == b).any())


# ---------------------------------------------------------------- main
def main():
    df = load_and_clean()
    print(f"Rows after cleaning: {len(df)}  |  class balance: {df['target'].value_counts().to_dict()}")
    eda(df)

    X, y = df.drop(columns="target"), df["target"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    models = {
        "Baseline": (pipeline(DummyClassifier(strategy="most_frequent"), False), {}),
        "Logistic Regression": (pipeline(LogisticRegression(max_iter=1000), True),
                                {"model__C": [0.01, 0.1, 1, 10]}),
        "KNN": (pipeline(KNeighborsClassifier(), True),
                {"model__n_neighbors": [3, 5, 7, 9, 11, 15, 21, 31]}),
        "Random Forest": (pipeline(RandomForestClassifier(random_state=SEED), False),
                          {"model__n_estimators": [100, 300, 500],
                           "model__max_depth": [3, 5, 8, None]}),
        "MLP": (pipeline(MLPClassifier(hidden_layer_sizes=(32,), max_iter=2000,
                                       early_stopping=True, random_state=SEED), True),
                {"model__alpha": [1e-4, 1e-3, 1e-2, 1e-1, 1]}),
    }

    scoring = ["accuracy", "precision", "recall", "f1"]
    results, fitted = {}, {}
    for name, (pipe, grid) in models.items():
        est = GridSearchCV(pipe, grid, cv=cv, scoring="f1", n_jobs=-1).fit(X_tr, y_tr).best_estimator_ \
            if grid else pipe.fit(X_tr, y_tr)
        s = cross_validate(est, X_tr, y_tr, cv=cv, scoring=scoring, n_jobs=-1)
        results[name] = {m: s[f"test_{m}"].mean() for m in scoring}
        fitted[name] = est

    table = pd.DataFrame(results).T.sort_values("f1", ascending=False).round(3)
    print("\n5-fold CV (train):\n", table)

    best = table.index[0]
    model = fitted[best]
    y_pred = model.predict(X_te)
    prob = model.predict_proba(X_te)[:, 1]
    print(f"\nBest model: {best}")
    print(f"Test  accuracy={accuracy_score(y_te, y_pred):.3f}  precision={precision_score(y_te, y_pred):.3f}  "
          f"recall={recall_score(y_te, y_pred):.3f}  f1={f1_score(y_te, y_pred):.3f}")
    for name, m in [("Recall", recall_score), ("F1", f1_score)]:
        mean, lo, hi = bootstrap_ci(y_te, y_pred, m)
        print(f"{name} bootstrap 95% CI: {mean:.3f} [{lo:.3f}, {hi:.3f}]")
    print(f"ECE: {ece(y_te, prob):.4f}")

    # evaluation figures
    ConfusionMatrixDisplay.from_estimator(model, X_te, y_te, cmap="Blues",
                                          display_labels=["No HD", "HD"])
    plt.title("Confusion Matrix (test)")
    plt.savefig(f"{FIG_DIR}/confusion_matrix.png", dpi=150); plt.close()

    frac, mean_pred = calibration_curve(y_te, prob, n_bins=10)
    plt.plot(mean_pred, frac, marker="o", label=best)
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Perfectly calibrated")
    plt.xlabel("Mean predicted probability"); plt.ylabel("Fraction of positives")
    plt.title("Calibration Curve"); plt.legend()
    plt.savefig(f"{FIG_DIR}/calibration_curve.png", dpi=150); plt.close()

    perm = permutation_importance(model, X_te, y_te, n_repeats=10, scoring="f1",
                                  random_state=SEED, n_jobs=-1)
    order = perm.importances_mean.argsort()
    plt.figure(figsize=(9, 5))
    plt.barh(X_te.columns[order], perm.importances_mean[order],
             xerr=perm.importances_std[order], color="#4C72B0")
    plt.axvline(0, color="gray", ls="--")
    plt.title("Permutation Importance (test set)"); plt.xlabel("Decrease in F1")
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/permutation_importance.png", dpi=150); plt.close()
    print(f"\nFigures saved to {FIG_DIR}/")


if __name__ == "__main__":
    main()
