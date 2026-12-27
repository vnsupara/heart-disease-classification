# Heart Disease Classification

Predicting heart disease from routine, non-invasive clinical measurements, and identifying which indicators matter most for early screening.

UCLA CS M148 (Introduction to Data Science), Project 2.

![Permutation importance](figures/9_permutation_importance.png)

## Research Question

How well can routine checkups and non-invasive vital signs predict heart disease, and which clinical indicators are the most important warning signs for early screening?

## Results

Best model: **Random Forest** (100 trees, max depth 5), selected by 5-fold stratified cross-validation F1.

| Model | CV Accuracy | CV Precision | CV Recall | CV F1 |
|---|---|---|---|---|
| **Random Forest** | **0.862** | **0.863** | **0.899** | **0.879** |
| Logistic Regression | 0.843 | 0.858 | 0.862 | 0.859 |
| KNN (k=31) | 0.827 | 0.844 | 0.849 | 0.844 |
| MLP (32 hidden, α=1) | 0.716 | 0.706 | 0.864 | 0.773 |
| Baseline (majority) | 0.553 | 0.553 | 1.000 | 0.712 |

**Held-out test set (n=184)**

| Metric | Value | Bootstrap 95% CI |
|---|---|---|
| Accuracy | 0.880 | |
| Precision | 0.877 | |
| **Recall** | **0.912** | [0.854, 0.963] |
| F1 | 0.894 | [0.848, 0.933] |

- **CV stability:** small standard deviations (F1 0.879 ± 0.018, recall 0.899 ± 0.029).
- **Calibration:** expected calibration error 0.078, and mean prediction entropy 0.63.
- **Top predictors:** ST slope and chest pain type, followed by oldpeak, exercise angina and max heart rate.

**Why recall:** in screening, a missed case (false negative) costs more than a false alarm. Recall is the primary metric, and F1 is used for model selection so precision isn't sacrificed.

## Data

[Heart Disease Dataset (Comprehensive)](https://www.kaggle.com/datasets/sid321axn/heart-statlog-cleveland-hungary-final), CC BY 4.0. It combines five clinical datasets (Cleveland, Hungarian, Switzerland, Long Beach VA and Statlog) into 1,190 rows with 11 features and a binary `target`.

| Feature | Description |
|---|---|
| age | years |
| sex | 1 = male, 0 = female |
| chest pain type | 1 typical angina, 2 atypical, 3 non-anginal, 4 asymptomatic |
| resting bp s | resting systolic BP (mm Hg) |
| cholesterol | serum cholesterol (mg/dl); 0 = missing |
| fasting blood sugar | 1 if > 120 mg/dl |
| resting ecg | 0 normal, 1 ST-T abnormality, 2 LV hypertrophy |
| max heart rate | max heart rate achieved |
| exercise angina | 1 = yes |
| oldpeak | ST depression induced by exercise |
| ST slope | 1 up, 2 flat, 3 down |

## Methodology

1. **Duplicates:** the five sources overlap, so the file has 272 exact duplicate rows. These are removed so the same patient can't appear in both train and test.
2. **Missing values**
   - Drop the single row with resting BP = 0 (MCAR). This leaves 917 rows.
   - Treat cholesterol = 0 (171 rows, concentrated in one cohort, likely MAR) as missing. Impute it with the median for the patient's (sex, chest pain type) group, learned on training data only.
3. **Outliers:**
   - The Z-score method (|z| > 3) flags 28 extreme but plausible rows, which are kept.
   - The IQR method over-flags the binary and ordinal columns, so it isn't used.
4. **Leakage audit:** the highest correlation with the target is ST slope (r ≈ 0.55). That makes it a strong predictor, not leakage.
5. **Split and scaling:** a stratified 80/20 split. Continuous features are standardized inside a scikit-learn `Pipeline` for the scale-sensitive models (Logistic Regression, KNN, MLP).
6. **Modeling:** a majority baseline, Logistic Regression, KNN, Random Forest and MLP, tuned with `GridSearchCV` over 5-fold stratified CV.
7. **Evaluation:** confusion matrix, CV mean ± std, bootstrap 95% CIs, a calibration curve with ECE, prediction entropy, and MDI and permutation feature importance.

## Project Structure

| File | Purpose |
|---|---|
| `preprocessing.py` | Missingness, duplicates, outliers, leakage audit, split, pipelines |
| `eda.py` | Exploratory plots |
| `train.py` | Model tuning and comparison, saves the best model |
| `evaluate.py` | Test metrics, CV stability, bootstrap, calibration, entropy, feature importance |
| `main.py` | Runs everything in order |

## Run

```bash
pip install -r requirements.txt
python main.py
```

Each step can also run on its own, in this order: `preprocessing.py`, `eda.py`, `train.py`, `evaluate.py`. Figures are saved to `figures/` and results to `results/`.

## Limitations

- **Small sample:** 917 unique patients.
- **Possible biases:**
  - Selection bias: a clinic population.
  - Measurement bias: five sites with different protocols.
  - Confounding: a limited feature set.
- **No external validation:** the model hasn't been tested on any outside cohort.
- **Not a diagnostic tool:** treat it as a supplementary screening aid.
