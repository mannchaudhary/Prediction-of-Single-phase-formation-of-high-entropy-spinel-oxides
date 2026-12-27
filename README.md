# Prediction of Single-Phase Formation in High-Entropy Spinel Oxides

A machine learning model that predicts whether a high-entropy spinel oxide (HEO) composition will form a **single phase** or a **non-single phase**. It uses a Support Vector Machine (SVM) trained on physics-based elemental descriptors.

## Results

| Metric | Score |
|---|---|
| Test accuracy | **81.3%** |
| Test F1 (weighted) | **0.815** |
| 10-fold CV F1 (weighted) | **0.841 ± 0.039** |
| Single-phase recall | **0.83** |

Test set: 123 compositions (20% stratified hold-out).

## Dataset

- **611 spinel oxide compositions** (e.g. `Ni0.500Mg0.500Cr2.000O4.000`), each labelled by phase:
  - `1` = single phase (234 compositions)
  - `0` = non-single phase (377 compositions)
- 4 exact duplicate rows are removed before training.

`Training_data_set.csv` in this repo contains the `Phase` label and `composition` for every sample.

> **Note:** the notebook trains on a larger file, `Final HEO dataset_11072025.csv`, which has 115 elemental descriptor columns computed for each composition (ionic radius, ionization energy, atomic weight, electronegativity, VEC, mixing entropy, and so on). That file is required to run the notebook end to end.

## Method

1. **Descriptors:** 115 features built from A-site, B-site and anion (X) properties: averages, sums, differences and ratios such as `AR(A-B)`, `IE (A+B)`, `Delta (%)` and `VEC`.
2. **Feature selection:**
   - Ranked all features by CV-aware permutation importance and kept the top 40.
   - Dropped 19 highly correlated features.
   - Picked the final **13 features** from where the performance curve plateaus.
3. **Model:** `StandardScaler` → `SVC` (RBF kernel, `class_weight='balanced'`).
4. **Tuning:** Bayesian hyperparameter search (`skopt.BayesSearchCV`) with stratified K-fold cross-validation. The final values are `C = 1000` and `gamma ≈ 0.0037`.
5. **Interpretation:** CV-aware permutation importance and SHAP analysis. The most influential features are **IE (A+B)**, the combined A- and B-site ionization energy, and **AR(A-B)**, the A–B ionic radius difference.

### Final 13 features

`AR (A+B)`, `IE (A+B)`, `Delta (%)`, `AW(A+X)`, `AR(X/A)`, `AR(B/A)`, `AW(A+B)`, `AD(A-B)`, `AR(A-B)`, `AD(A-X)`, `VEC`, `IE (A-B)`, `AD(A+B)`

## Files

| File | Description |
|---|---|
| `Training_code.ipynb` | Full pipeline: data cleaning, feature selection, Bayesian tuning, evaluation, confusion matrix, permutation importance, SHAP |
| `Training_data_set.csv` | Compositions and phase labels |

## Tech Stack

Python · pandas · NumPy · scikit-learn · scikit-optimize · SHAP · Matplotlib · Seaborn

## Run It

```bash
pip install pandas numpy scikit-learn scikit-optimize shap matplotlib seaborn
jupyter notebook Training_code.ipynb
```

Put `Final HEO dataset_11072025.csv` in the same folder as the notebook before running it.
