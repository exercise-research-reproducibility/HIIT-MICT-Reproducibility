# HIIT–MICT reproducibility materials 

Supporting materials for **Body Composition and Resting Heart Rate Responses to High-Intensity Interval and Moderate-Intensity Continuous Training: A Secondary Analysis**.

This package supports the revised analysis of 60 sedentary male adolescents (20 per assigned group). 

## Contents

- `data/`: participant-level archive, column dictionary, classification inputs and 50-repeat fold assignments. Participant codes and within-group rank from the archived workbook are retained.
- `scripts/`: conventional statistical and Bayesian analysis, exact ridge permutation analysis, verification of archived ML predictions, full ML training/permutation analysis, and statistical figure reconstruction.
- `results/`: statistical results, archived ML estimates and independently verified performance summaries.
- `oof_predictions/`: 50 repeats of classification probabilities (HIIT = 1) and 10 repeats of regression predictions, with participant codes and observed outcomes.
- `permutation_results/`: four archived LR null distributions and ridge null distributions (1,000 values each), in NPY and CSV formats.
- `figures/`: reconstructed statistical figures, named to match the revised main article and Supplementary Information.
- `SHA256SUMS.txt`: checksums of the distributed files.

## Running

From the repository root, in a Python virtual environment:

```bash
python -m pip install -r requirements.txt
python run_all.py
```

The default run recomputes conventional and Bayesian analyses from the workbook, the three ridge permutation tests, all metrics from the saved ML predictions and null distributions, and all statistical figures. Generated files are kept in `generated_statistics/`, `generated_permutations/` and `generated_figures/`, separate from distributed results.

To skip figure rendering:

```bash
python run_all.py --no-figures
```

To independently rerun the full ML training procedure, including classification hyperparameter sensitivity, RF nested CV and all LR label permutations, in addition to the default analysis:

```bash
python run_all.py --full-ml
```


## Revised statistical results

| Manuscript item | Result file(s) |
| --- | --- |
| Table 1: baseline characteristics, including BMI | `audit_baseline.csv` |
| Table 2: pre/post and changes | `audit_descriptive.csv` |
| Table 3: adjusted contrasts | `audit_pairs.csv` |
| Table 4: nested CV performance | `regression.csv`, `verified_regression.csv`, `verified_paired_MAE.csv` |
| Table S2: common-slopes, normality, variance and sphericity checks | `audit_assumptions.csv`, `audit_RHR_sphericity.csv` |
| Table S3, Panel A: alternative models including BMI | `audit_sensitivity.csv` |
| Table S3, Panel B: separate slopes at mean and mean ± 1 SD | `audit_baseline_levels.csv` (HIIT-Control and MICT-Control contrasts also included for completeness) |
| Table S4: Holm adjustments | `audit_holm.csv` |
| Table S5: adjusted means and omnibus tests | `audit_ancova.csv` |
| Table S6: group-by-time tests | `audit_rm_anova.csv` |
| Table S7: change-score contrasts and Hedges g | `audit_pairs.csv` |
| Table S8: relative reduction distribution | `audit_relative_distribution.csv` |
| Table S9: resting HR | RHR rows in `audit_descriptive.csv`, `audit_ancova.csv`, `audit_pairs.csv` |
| Tables S10–S12: classification and hyperparameter sensitivity | `classification.csv`, `verified_classification.csv`, `sensitivity.csv` |
| Tables S13–S14: Bayesian and ROPE results | `audit_bayes.csv` |
| Training HR summaries | `audit_training_hr.csv` |
| PCA/clustering | `audit_pca_loadings.csv`, `audit_pca_variance.csv`, `audit_clusters.csv`, `audit_centroids.csv` |


For Table S2, residual normality and variance tests use the primary ANCOVA model for each outcome (separate slopes for body fat percentage; common slopes otherwise).

## ML

Classification uses 50 repeats of stratified five-fold CV, four sets of change-score features, and participant-level average OOF probabilities. Regression uses 10 repeats of stratified outer five-fold CV, training-fold standardization for ridge and inner LOO selection, four-fold RF grid search, training-fold mean and ratio-based benchmarks. Percentile ranges across outer repeats are descriptive rather than independent-sample confidence intervals.



## Verification status and software

The full machine-learning training, cross-validation, hyperparameter sensitivity analyses and permutation tests reported in the manuscript were performed by the author on the original analysis computer (Python 3.13.5). The resulting out-of-fold predictions, permutation distributions and performance summaries are included in this archive. The archive was additionally validated using Python 3.12.16; the versions pinned in `requirements.txt` describe this separate verification environment. The full machine-learning analyses can also be run using `python run_all.py --full-ml`.
