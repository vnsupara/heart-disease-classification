"""Data curation: missingness, duplicates, outliers, leakage audit, split, pipelines.

    python preprocessing.py     # prints the curation report
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DATA_PATH = "data/heart_data.csv"
TARGET = "target"
NUM_COLS = ["age", "cholesterol", "resting bp s", "max heart rate", "oldpeak"]
SEED = 42


def load(path=DATA_PATH):
    return pd.read_csv(path)


def clean(df):
    """Remove exact duplicates, drop resting BP = 0, mark cholesterol = 0 as NaN.

    Cholesterol is imputed later inside the model pipeline (GroupMedianImputer)
    so group medians are learned from training data only.
    """
    df = df.drop_duplicates()
    df = df[df["resting bp s"] != 0].copy()
    df["cholesterol"] = df["cholesterol"].replace(0, np.nan)
    return df.reset_index(drop=True)


def impute_full(df):
    """Group-median imputation on the whole frame. Used for EDA plots only."""
    df = df.copy()
    df["cholesterol"] = df["cholesterol"].fillna(
        df.groupby(["sex", "chest pain type"])["cholesterol"].transform("median"))
    return df


def get_split(df=None):
    df = clean(load()) if df is None else df
    X, y = df.drop(columns=[TARGET]), df[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)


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


def make_pipeline(model, scale=True):
    """Imputer -> (StandardScaler on continuous cols) -> model."""
    steps = [("impute", GroupMedianImputer())]
    if scale:
        steps.append(("pre", ColumnTransformer(
            [("num", StandardScaler(), NUM_COLS)], remainder="passthrough")))
    steps.append(("model", model))
    return Pipeline(steps)


# ---------------------------------------------------------------- report
def report():
    raw = load()
    print(f"Raw shape: {raw.shape}")

    print("\n--- Missing values ---")
    print(raw.isnull().sum().to_string())
    print("\n--- Zero values (implausible for cholesterol / resting bp s) ---")
    print((raw == 0).sum().to_string())

    print(f"\n--- Duplicates ---\nExact duplicate rows: {raw.duplicated().sum()}")

    df = clean(raw)
    print(f"Shape after removing duplicates and resting bp s = 0: {df.shape}")
    print(f"Cholesterol missing (was 0): {df['cholesterol'].isna().sum()}")
    print(f"Class balance: {df[TARGET].value_counts().to_dict()}")

    full = impute_full(df)
    num = full.select_dtypes(include="number")

    print("\n--- Outliers ---")
    z = np.abs(stats.zscore(num))
    print(f"Z-score (|z| > 3): {int((z > 3).any(axis=1).sum())} rows flagged (extreme but plausible, kept)")
    q1, q3 = num.quantile(0.25), num.quantile(0.75)
    iqr = q3 - q1
    iqr_flag = ((num < q1 - 1.5 * iqr) | (num > q3 + 1.5 * iqr)).any(axis=1)
    print(f"IQR (1.5x): {int(iqr_flag.sum())} rows flagged "
          "(over-flags binary/ordinal columns, so Z-score is preferred)")

    print("\n--- Leakage audit: correlation with target ---")
    print(num.corr()[TARGET].drop(TARGET).sort_values(ascending=False).round(3).to_string())
    print("Max |r| ~0.5 (ST slope): a strong predictor, not leakage. All features kept.")

    X_tr, X_te, _, _ = get_split(df)
    print(f"\nTrain: {X_tr.shape}  Test: {X_te.shape}")


if __name__ == "__main__":
    report()
