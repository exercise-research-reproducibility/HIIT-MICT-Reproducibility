# HIIT–MICT Reproducibility Materials

> **Current version (27 December 2026):** [HIIT-MICT-Reproducibility_Updated.zip](HIIT-MICT-Reproducibility_Updated.zip) contains the reproducibility materials for the revised manuscript. Download and extract this archive, then follow its included README. The individual files and directories below are retained from the earlier version and should not be used to reproduce the revised manuscript.

Supporting materials for a secondary analysis of 60 adolescents (20 HIIT, 20 MICT, 20 control). The adult dataset is not included in this analytical package.

## Contents
- `data/`: values-only copy of the adolescent workbook, column dictionary, classification inputs and test-fold assignments. Original participant identifiers are retained.
- `scripts/`: statistical audit, machine-learning audit and figure reconstruction scripts, adapted to relative paths.
- `results/`: archived adolescent-only classification, sensitivity, regression and statistical summaries.
- `oof_predictions/`: 50 repeats of classification probabilities (HIIT = 1) and 10 repeats of regression predictions, with observed outcomes.
- `permutation_results/`: four archived logistic-regression null distributions (1,000 AUCs each) and three ridge-regression null distributions (1,000 mean R² values each), in NPY and CSV formats.
- `figures/`: archived manuscript figures.

## Running the analyses
Install Python and run `python -m pip install -r requirements.txt`, then `python run_all.py` from the repository root. Full permutation and random forest analyses are computationally intensive. Generated results are separate from archived results. Figure scripts use archived inputs; they do not automatically consume newly generated model outputs.

Feature sets: (1) post-minus-baseline BW, BF and SKF; (2) plus SMM; (3) plus RHR; (4) RHR only. Classification uses 50 repeats of stratified five-fold CV. Regression uses 10 outer repeats. Regression percentile ranges are descriptive repeat-level intervals, not independent-sample confidence intervals.

## Verification status and limitations
This package contains archived results and targeted verification scripts; it is not a certified complete reproduction. The author reported Python 3.13.5 and the installed package versions pinned in requirements.txt; this assumes the environment was unchanged since the original runs. Full training and permutation runs have not been repeated for this packaging step. All seven raw permutation distributions are included. The verification table in results/permutation_verification.csv compares archived p-values with strict comparisons and, for classification, integer rank-grid comparisons. Both statistical audit and Figure 7 scripts reset the centroid permutation RNG to default_rng(42). The 5,000 centroid distances and summary are included (distance 0.7313594362, b = 51, p = 0.0103979204). The verify_rhr.py script reproduces the revised RHR interaction, pooled and group-specific sphericity tests, ANCOVA diagnostics and sensitivity contrasts. Outputs are archived in results/rhr_*.csv. The pooled sphericity calculation uses 57 residual covariance degrees of freedom (effective n = 58). Set 1 permutation counts are sensitive to floating-point ties: strict comparison yields 469, while rank-grid comparison yields 474. The revised reporting convention uses the integer AUC rank grid (2 × 20 × 20 = 800), including ties, yielding b = 474 and p = 0.475. The classification summary and figure-generation code use this convention; raw distributions and OOF predictions are unchanged. No random forest permutation test was conducted.

Before public release, confirm consent/ethics authorization for sharing adolescent participant-level records, inspect all files for identifying information, and verify results against the final manuscript. No license or public data-sharing authorization is implied by this package.
