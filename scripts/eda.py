"""Exploratory plots, saved to figures/.

    python eda.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from preprocessing import NUM_COLS, clean, impute_full, load

FIG_DIR = "figures"


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name), dpi=150)
    plt.close("all")


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    df = impute_full(clean(load()))

    # 1. Target distribution
    plt.figure(figsize=(6, 4))
    sns.countplot(x="target", data=df, hue="target", legend=False)
    plt.title("Distribution of Heart Disease")
    plt.xlabel("Heart Disease Status"); plt.ylabel("Patient Count")
    save("1_target_distribution.png")

    # 2. Age vs max heart rate
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df, x="age", y="max heart rate", hue="target", alpha=0.7, palette="Set2")
    plt.title("Age vs. Maximum Heart Rate Colored by Heart Disease")
    plt.xlabel("Age (Yrs)"); plt.ylabel("Max Heart Rate"); plt.legend(title="Heart Disease")
    save("2_age_vs_max_hr.png")

    # 3. Cholesterol by target
    plt.figure(figsize=(6, 5))
    sns.boxplot(data=df, x="target", y="cholesterol", hue="target", legend=False)
    plt.title("Cholesterol Levels By Heart Disease")
    plt.xlabel("Heart Disease"); plt.ylabel("Cholesterol")
    save("3_cholesterol_box.png")

    # 4. Chest pain type
    plt.figure(figsize=(9, 5))
    sns.countplot(data=df, x="chest pain type", hue="target", palette="Set2")
    plt.title("Heart Disease Across Chest Pain Types")
    plt.xlabel("Chest Pain Type"); plt.ylabel("Patient Count"); plt.legend(title="Heart Disease")
    save("4_chest_pain.png")

    # 5. Pairs plot of continuous features
    sns.pairplot(df[NUM_COLS])
    save("5_pairplot.png")

    print(f"EDA figures saved to {FIG_DIR}/")


if __name__ == "__main__":
    main()
