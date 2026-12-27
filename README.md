# HIIT–MICT reproducibility materials (revised)

> **Current version (27 December 2026):** Download [HIIT-MICT-Reproducibility_Updated.zip](HIIT-MICT-Reproducibility_Updated.zip) and extract it to a new directory. The instructions and paths below refer to the contents of this archive. The separately browsable files in the repository are retained from an earlier version.

Supporting materials for **Body Composition and Resting Heart Rate Responses to High-Intensity Interval and Moderate-Intensity Continuous Training: A Secondary Analysis**.

This package supports the revised analysis of 60 sedentary male adolescents (20 per assigned group). The participant-level archive is a values-only copy of the workbook used for the earlier analysis. Its 60 participant rows and 25 columns were checked against the latest supplied workbook; every value, including the pattern of missing training-HR fields, matched. No adult dataset is included.

## Contents

- `data/`: participant-level archive, column dictionary, classification inputs and 50-repeat fold assignments. Participant codes and within-group rank from the archived workbook are retained.
- `scripts/`: conventional statistical and Bayesian analysis, exact ridge permutation analysis, verification of archived ML predictions, full ML training/permutation analysis, and statistical figure reconstruction.
- `results/`: revised statistical results, archived ML estimates and independently verified performance summaries.
- `oof_predictions/`: 50 repeats of classification probabilities (HIIT = 1) and 10 repeats of regression predictions, with participant codes and observed outcomes.
- `permutation_results/`: four archived LR null distributions and three newly reproduced ridge null distributions (1,000 values each), in NPY and CSV formats.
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

Full ML training and especially the label permutations are computationally intensive. Full-training outputs are kept separately in `ML_Audit_Results/`. Figures are reconstructed using the distributed OOF and null results unless the user deliberately substitutes newly generated outputs. This prevents accidental replacement of the archived evidence.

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

For the primary outcome (body fat percentage, BF), the revised primary model includes the group-by-baseline interaction. Contrasts and group effects are evaluated at the grand-mean baseline; primary BF residual df = 54. Other primary models use common slopes (df = 56). The common-slopes BF model is retained as a sensitivity analysis in `audit_ancova_common.csv`. The BMI sensitivity models add centered baseline BMI to each outcome's respective primary ANCOVA. All model confidence intervals are unadjusted; Holm-adjusted p-values are separately reported. `audit_HC3_primary_pairs.csv` additionally reports primary-model HC3 contrasts with multiplicity adjustments. Archived training HR labels describe available records, not verified achieved intensities or time-in-zone.

## ML verification

Classification uses 50 repeats of stratified five-fold CV, four sets of change-score features, and participant-level average OOF probabilities. Regression uses 10 repeats of stratified outer five-fold CV, training-fold standardization for ridge and inner LOO selection, four-fold RF grid search, training-fold mean and ratio-based benchmarks. Percentile ranges across outer repeats are descriptive rather than independent-sample confidence intervals.

The empirical AUC comparison uses its exact half-pair rank grid (2 × 20 × 20 = 800) to avoid floating-point tie artifacts. LR permutation exceedance counts are 474, 97, 2 and 0, yielding plus-one corrected p-values of 0.475, 0.098, 0.003 and 0.001. No RF permutation test was conducted.

The three ridge null distributions were regenerated using the same seeds, outer splits and inner LOO procedure, with a vectorized exact PRESS/SVD calculation. Every observed-outcome prediction was checked against scikit-learn RidgeCV at every outer fold. Counts of permuted repeat-average R² at least as large as observed were 4 (BF absolute), 21 (BW absolute), and 0 (BF relative). These produce the reported p-values of 0.005, 0.022 and 0.001. The ridge preprocessing convention is unchanged: standardization is fitted on each outer training fold, not refitted for each inner LOO split.

## Figures

Figure 2 (resting HR), Figure 3 (classification), Figure 4 (Bayesian), and Figures S1–S5 (adiposity changes, relative reduction, individual changes, PCA, regression) are included. They are numerical reconstructions, not necessarily pixel-identical to the manuscript images. The original recruitment/participant-flow diagram is not regenerated from the outcome workbook, which does not include screening records.

## Verification status and software

The full machine-learning training, cross-validation, hyperparameter sensitivity analyses and permutation tests reported in the manuscript were performed by the author on the original analysis computer (Python 3.13.5). The resulting out-of-fold predictions, permutation distributions and performance summaries are included in this archive. The archive was additionally validated using Python 3.12.16; the versions pinned in `requirements.txt` describe this separate verification environment. The default `run_all.py` procedure was executed successfully, verifying the conventional and Bayesian analyses, revised ANCOVA and BMI sensitivity models, ridge permutation results, performance metrics from the archived out-of-fold predictions, and logistic-regression permutation exceedance counts. The full machine-learning analyses can also be run using `python run_all.py --full-ml`.
