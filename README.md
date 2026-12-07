# What does Parkinson’s change in the voice?

Jason Li

## Summary

We studied which voice measurements help distinguish speakers with Parkinson’s from healthy controls in the UCI dataset. Nonlinear measures and shimmer led the feature-group comparisons. Logistic regression with one feature selected per training fold reached **0.864 speaker-level ROC AUC**, compared with **0.755** using all 22 features.

## Run

From the repository root with Python 3.9–3.12, run the following commands.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/analysis.py
python scripts/figures.py
```

The scripts use the bundled [UCI data](data_parkinsons/README.md) and write tables and plots to [results/](results/). The reported run used Python 3.9.6 and scikit-learn 1.6.1 on an Apple Silicon CPU.

## Setup

A short voice recording can capture variation in pitch and amplitude. We asked which feature groups and individual measurements carry that signal, and how well a small feature set performs on new speakers.

The CSV contains **195 recordings**, **32 speaker IDs** (24 with Parkinson’s and 8 controls), and **22 acoustic features**. Each ID has 6–7 recordings. The five groups are base pitch, jitter, shimmer, noise ratios, and nonlinear measures. The UCI description lists 31 people. We use the IDs present in the file and check whether the results change when each Parkinson’s ID is removed in turn. [Exact feature groups](scripts/analysis.py), [UCI dataset](https://archive.ics.uci.edu/dataset/174/parkinsons)

We used **10 repeats of 4-fold cross-validation**, stratified by diagnosis, with all recordings from each speaker kept together. We averaged recording scores per speaker and used ROC AUC as the main metric. Balanced accuracy, F1, sensitivity, and specificity describe performance at the default model thresholds.

- **Models.** L2 logistic regression and RBF SVM used training-fold standardization and `C=1`. The random forest used 250 trees, square-root feature sampling, and a minimum leaf size of 2. All three used balanced class weights and the same speaker splits.
- **Feature importance.** We ranked standardized L1 coefficients and measured random forest AUC drops after shuffling each feature across held-out speaker blocks.
- **Compact models.** In each training fold, we used L1 coefficients to choose the top 1, 3, or 5 features, then refit L2 logistic regression. We compared the subsets and all 22 features on the same held-out speakers.

## Results

| Question | Finding |
| --- | --- |
| Which groups worked best? | Nonlinear measures led for logistic regression (0.853 AUC) and random forest (0.858). Shimmer led for the SVM (0.830). |
| Which individual features mattered most? | Spread1 led the L1 ranking. Pitch period entropy (PPE) led the forest ranking, with an average AUC drop of 0.039 when shuffled. |
| How many features were enough? | Logistic AUC was 0.864 with top one selected feature, 0.814 with three, 0.770 with five, and 0.755 with all 22 features. |

[Detection metrics](results/detection_metrics.csv) · [Feature rankings](results/feature_importance.csv) · [Paired AUC comparisons](results/compact_comparison.csv)

## Discussion

The strong performance of a small feature set may reflect the small cohort and overlap between measurements. For example, PPE and spread1 had a speaker-level Spearman correlation of 0.98. Stronger regularization improved all-feature logistic AUC from 0.755 to 0.810. The nonlinear group outperformed the full logistic model in all 24 single-ID exclusions. [Regularization results](results/parameter_sensitivity.csv), [Cohort sensitivity](results/cohort_sensitivity.csv)

With random recording splits, every test recording shared its speaker with training. Random forest recording-level AUC was 0.953 for that split and 0.777 when speakers were held out. This shows why the speaker is the relevant unit for testing generalization. With eight controls and a single recording cohort, the compact model needs evaluation on independent speakers. [Split audit](results/split_audit.csv)

## References

- Little, M. (2007). *Parkinsons*. [UCI Machine Learning Repository](https://doi.org/10.24432/C59C74)
- Little et al. (2009). Original study of acoustic measurements including PPE. [IEEE paper](https://doi.org/10.1109/TBME.2008.2005954)