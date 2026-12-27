"""Model comparison with 5-fold stratified CV; saves the best model.

    python train.py
"""
import os

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier

from preprocessing import SEED, get_split, make_pipeline

RESULTS_DIR = "results"
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
SCORING = ["accuracy", "precision", "recall", "f1"]


def models():
    """name -> (pipeline, param grid). Scale-invariant models skip scaling."""
    return {
        "Baseline (majority)": (make_pipeline(DummyClassifier(strategy="most_frequent"), scale=False), {}),
        "Logistic Regression": (make_pipeline(LogisticRegression(max_iter=1000)), {}),
        "KNN": (make_pipeline(KNeighborsClassifier()),
                {"model__n_neighbors": [3, 5, 7, 9, 11, 15, 21, 31]}),
        "Random Forest": (make_pipeline(RandomForestClassifier(random_state=SEED), scale=False),
                          {"model__n_estimators": [100, 300, 500],
                           "model__max_depth": [3, 5, 8, None]}),
        "MLP": (make_pipeline(MLPClassifier(hidden_layer_sizes=(32,), max_iter=2000,
                                            early_stopping=True, random_state=SEED)),
                {"model__alpha": [0.0001, 0.001, 0.01, 0.1, 1]}),
    }


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    X_train, X_test, y_train, y_test = get_split()

    results, fitted = {}, {}
    for name, (pipe, grid) in models().items():
        if grid:
            gs = GridSearchCV(pipe, grid, cv=CV, scoring="f1", n_jobs=-1).fit(X_train, y_train)
            est = gs.best_estimator_
            print(f"Best {name} params: {gs.best_params_}")
        else:
            est = pipe.fit(X_train, y_train)
        s = cross_validate(est, X_train, y_train, cv=CV, scoring=SCORING, n_jobs=-1)
        results[name] = {m: s[f"test_{m}"].mean() for m in SCORING}
        fitted[name] = est

    table = pd.DataFrame(results).T.round(3)
    table.columns = ["Accuracy", "Precision", "Recall", "F1"]
    table = table.sort_values("F1", ascending=False)
    print("\n5-fold CV on training set:\n" + table.to_string())
    table.to_csv(os.path.join(RESULTS_DIR, "cv_results.csv"))

    best = table.index[0]
    joblib.dump(fitted[best], os.path.join(RESULTS_DIR, "best_model.joblib"))
    print(f"\nBest model: {best} -> saved to {RESULTS_DIR}/best_model.joblib")


if __name__ == "__main__":
    main()
