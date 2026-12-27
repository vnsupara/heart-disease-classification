# Heart Disease Classification

Predicting heart disease from routine, non-invasive clinical measurements, and identifying which indicators matter most for early screening.

## Research Question

How well can routine checkups and non-invasive vital signs predict heart disease, and which clinical indicators are the most important warning signs for early screening?

## Results

Best model: **Random Forest** (100 trees, max depth 5), selected by 5-fold stratified cross-validation F1.

| Model | CV Accuracy | CV Precision | CV Recall | CV F1 |
|---|---|---|---|---|
| **Random Forest** | **0.862** | **0.863** | **0.899** | **0.879** |
| Logistic Regression | 0.847 | 0.863 | 0.864 | 0.862 |
| KNN (k=31) | 0.827 | 0.844 | 0.849 | 0.844 |
| MLP (32 hidden, α=1) | 0.735 | 0.729 | 0.844 | 0.780 |
| Baseline (majority) | 0.553 | 0.553 | 1.000 | 0.712 |

**Held-out test set (n=184)**

| Metric | Value | Bootstrap 95% CI |
| **Recall** | **0.912** | [0.854, 0.963] |
| F1 | 0.894 | [0.848, 0.933] |

- Expected calibration error: 0.078
- Mean prediction entropy: 0.63

**Top predictors:** ST slope dominates, followed by chest pain type, oldpeak (ST depression), exercise-induced angina and max heart rate. Cholesterol and resting BP add little.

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

1. **Deduplication:** the five source datasets overlap, so the file has 272 exact duplicate rows. These are removed so the same patient can't appear in both train and test (1,190 → 918 rows).
2. **Missing values**
   - Drop the single row with resting BP = 0, which is missing completely at random (917 rows remain).
   - Treat cholesterol = 0 (concentrated in one cohort, likely MAR) as missing. Impute it with the median for the patient's (sex, chest pain type) group, learned on training folds only.
3. **Outliers:** the Z-score method (|z| > 3) flags extreme but plausible values, so they are kept.
4. **Leakage audit:** the highest correlation with the target is ST slope (r ≈ 0.5). That makes it a strong predictor, not leakage, so all features are kept.
5. **Split:** a stratified 80/20 train/test split. All preprocessing lives inside a scikit-learn `Pipeline`, so nothing is fit on validation or test data.
6. **Modeling:** baseline, Logistic Regression, KNN, Random Forest and MLP, tuned with `GridSearchCV` over 5-fold stratified CV. Continuous features are standardized for the scale-sensitive models.
7. **Evaluation:** test-set metrics, bootstrap 95% confidence intervals, a calibration curve with ECE, prediction entropy, and MDI and permutation feature importance.

Cleaning steps:
1. Remove 272 exact duplicates.
2. Drop the 1 row with resting BP = 0.
3. Impute cholesterol = 0 with the median for the patient's (sex, chest pain type) group, fit on training data only.

## Run

```bash
pip install -r requirements.txt
python heart_disease.py
```

This prints the results and saves the plots to `figures/`.

## Limitations

- **Small sample:** 917 unique patients.
- **Possible biases:**
  - Selection bias: a clinic population.
  - Measurement bias: five sites with different protocols.
  - Confounding: a limited feature set.
- **No external validation:** the model hasn't been tested on any outside cohort.
- **Not a diagnostic tool:** treat it as an exploratory screening aid.



## License

Code: MIT. Data: CC BY 4.0 (original authors via Kaggle).
