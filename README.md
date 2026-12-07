# What does Parkinson’s change in the voice?

Jason Li · DATASCI 347 Machine Learning · December 7, 2026

[Presentation PowerPoint](Parkinsons%20Voice%20-%20Final%20Presentation.pptx)

## Abstract

We used the Oxford Parkinson’s voice datasets to ask which acoustic measures help distinguish speakers with Parkinson’s and whether small feature sets preserve that signal. In 195 recordings from 32 speaker IDs, nonlinear voice measures and shimmer led the feature-group comparisons. Logistic regression using one feature selected per training fold achieved a mean speaker-level ROC AUC of **0.864**, compared with **0.755** using all 22 measures. Shuffling recordings across folds inflated AUC in every classifier. In a separate 42-person telemonitoring cohort, voice features reduced motor severity error slightly and failed to improve total severity estimates over a training-median baseline.

## 1. Introduction

A sustained vowel takes little time to record and yields quantitative measures of pitch, loudness variation, and voice quality. Finding which measurements carry signal can help prioritize features for future studies of accessible screening and monitoring. The primary question is whether the measurements distinguish a **new speaker** with Parkinson’s from a healthy control. The project asks which feature family works best, which individual variables are most important across models, and how many features are needed.

Logistic regression provides a linear reference, the radial basis function (RBF) SVM can model nonlinear boundaries, and a random forest can model variable interactions without scaling. They suit a small tabular dataset and allow the same feature comparisons across model families. Sparse logistic coefficients and held-out permutation importance test whether different models rely on the same measurements.

Little et al. (2009) reported 91.4% accuracy for a four-feature SVM that included pitch period entropy (PPE). This project compares five interpretable feature families, ranks features by two methods, and fits compact subsets inside each training fold. Repeated test splits keep speakers separate. A companion regression experiment applies the same speaker-separation principle to severity in the longitudinal UCI data. [Little et al. (2009)](https://doi.org/10.1109/TBME.2008.2005954)

## 2. Setup

### Data

| UCI dataset | Recordings | Speaker IDs | Acoustic predictors | Outcome |
| --- | ---: | ---: | ---: | --- |
| Oxford Parkinson’s detection | 195 | 32 (24 Parkinson’s, 8 control) | 22 | Binary disease status |
| Parkinson’s telemonitoring | 5,875 | 42, all with Parkinson’s | 16 | Interpolated motor and total UPDRS scores |

The detection file contains 147 Parkinson’s and 48 control recordings, with 6–7 recordings per ID. We derived the grouping ID by removing the final recording suffix from `name`. There were no missing entries or duplicate recording names. The UCI summary lists 197 instances and its narrative describes 31 people, including 23 with Parkinson’s. The supplied file counts are the basis for the analysis. The later evaluation by Twala also reports 32 participant IDs. [UCI detection data](https://archive.ics.uci.edu/dataset/174/parkinsons), [Twala (2026)](https://doi.org/10.1016/j.ibmed.2026.100499)

The telemonitoring set has 101–168 home recordings per person, covers ages 36–85, and contains no missing entries. It supplies age, sex, and time from enrollment alongside 16 acoustic measurements. The two targets are interpolated Unified Parkinson’s Disease Rating Scale (UPDRS) scores. [UCI telemonitoring data](https://archive.ics.uci.edu/dataset/189/parkinsons+telemonitoring)

| Detection feature family | Count | Measurements |
| --- | ---: | --- |
| Base pitch | 3 | Fo, Fhi, Flo |
| Jitter (pitch variation) | 5 | Jitter %, absolute jitter, RAP, PPQ, DDP |
| Shimmer (loudness variation) | 6 | Shimmer, shimmer in dB, APQ3, APQ5, APQ, DDA |
| Noise ratios | 2 | NHR, HNR |
| Nonlinear measures | 6 | RPDE, DFA, spread1, spread2, D2, PPE |

### Experimental design

**Detection.** We used ten repeats of four-fold stratified cross-validation, splitting the 32 speaker IDs before assigning their recordings to folds. Each test fold contains six Parkinson’s and two control IDs. We fit models on recordings from the training IDs and excluded the ID column from the predictors. Logistic regression and SVM use training-fold standardization. We averaged the decision scores for each test speaker, calculated metrics on the 32 out-of-fold speaker scores per repeat, and averaged across repeats. Primary AUC measures score ranking. F1 treats Parkinson’s as positive. Balanced accuracy averages sensitivity and specificity.

| Classifier | Main settings | Rationale |
| --- | --- | --- |
| Logistic regression | L2, `C=1`, `lbfgs` | Regularized linear reference |
| RBF SVM | `C=1`, `gamma=scale` | Flexible boundary with a training-dependent kernel scale |
| Random forest | 250 trees, square-root feature sampling, minimum leaf size 2 | Average tree variability and constrain small leaves |
| Majority baseline | Predict Parkinson’s for every ID | Check how class imbalance affects F1 and specificity |

The three trained classifiers use balanced class weights and identical splits. Parameters were fixed for the main comparisons. That preserves a common comparison across groups with very few control speakers available for tuning.

**Feature importance and subset evaluation.** We ranked features by mean absolute coefficient from standardized L1 logistic regression (`C=1`) fitted on each of the 40 training folds. For random forest importance we permuted one feature across held-out speaker blocks 20 times per fold, preserving donor recording values and matching relative recording positions when block lengths differed. We measured the mean fold-level decrease in speaker AUC. For the top 1, 3, and 5 comparisons, we ranked features separately within each training fold using L1 coefficients, broke ties with the absolute L2 coefficient and feature name, and refit the same L2 logistic classifier. For AUC intervals we resampled 24 Parkinson’s and 8 control IDs with replacement 2,000 times, keeping each ID’s predictions across repeats together. Intervals are conditional on the fitted out-of-fold predictions and omit uncertainty from refitting on a new cohort.

**Split audit.** We fit the three classifiers to all 22 features under speaker splits and ordinary stratified recording splits. Both sides of this comparison score individual recordings, which makes the effect of the split directly visible.

**Telemonitoring.** We used five shuffled group folds by patient ID. For each UPDRS target, models used voice alone, age/sex/day alone, or both. Ridge regression used training-fold scaling and `alpha=10`. Random forest regression used 150 trees, 70% feature sampling, and a minimum leaf size of 8. We left both UPDRS fields and the patient ID out of the predictors and fit a training-median baseline for each outcome. We computed MAE within each test patient and averaged it across patients.

### Reproduce the project

The reported run used an Apple Silicon Mac CPU, Python 3.9.6, and scikit-learn 1.6.1. The analysis took about 91 seconds. Use Python 3.9–3.12 with the pinned dependencies.

```bash
git clone https://github.com/razerblae/parkinsons-voice-datasci347.git
cd parkinsons-voice-datasci347
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analysis.py
python figures.py
python make_presentation.py
```

The commands use the bundled UCI CSVs, regenerate the result tables and figures, and write the December 7 PowerPoint. Use `python analysis.py --help` or the corresponding `--help` for the other scripts to see path overrides. [Data attribution and checksums](data_parkinsons/README.md)

| Entry | Contents |
| --- | --- |
| [analysis.py](analysis.py) | Data checks, grouped experiments, diagnostics, and CSV exports |
| [figures.py](figures.py) | Grayscale plots from the exported tables |
| [make_presentation.py](make_presentation.py) | PowerPoint generator with speaker notes |
| [results/](results/) | Full metrics, importance, bootstrap comparisons, and sensitivity checks |
| [study_summary.json](results/study_summary.json) | Data counts, environment, and random seed |

## 3. Results

### Q1. Which aspect of the voice matters most?

Nonlinear features had the best mean AUC for logistic regression and random forest. Shimmer led for RBF SVM. Each of these two groups exceeded the corresponding all-feature fit in all three classifiers. The nonlinear-only forest reached **0.858** AUC (conditional 95% interval 0.698–0.972).

| Feature set | Logistic AUC | RBF SVM AUC | Random forest AUC |
| --- | ---: | ---: | ---: |
| All 22 | 0.755 | 0.719 | 0.774 |
| Nonlinear | **0.853** | 0.790 | **0.858** |
| Shimmer | 0.815 | **0.830** | 0.775 |
| Jitter | 0.726 | 0.739 | 0.677 |
| Noise ratios | 0.679 | 0.649 | 0.604 |
| Base pitch | 0.565 | 0.631 | 0.636 |

![Speaker-level AUC across feature families and classifiers](results/figures/feature_groups.png)

### Q2. Which individual features matter most?

Spread1 led the L1 ranking and PPE led the forest ranking. D2, a nonlinear complexity measure, ranked third in both. Overall rank agreement was moderate (Spearman ρ = 0.45). The median of speaker-average PPE was **0.226** for Parkinson’s IDs and **0.119** for controls. At the speaker level, PPE and spread1 had a Spearman correlation of **0.98**, so they carry largely overlapping information in this cohort.

| Rank | L1 feature | Mean absolute coefficient | Forest feature | Mean AUC drop |
| ---: | --- | ---: | --- | ---: |
| 1 | spread1 | 1.409 | PPE | 0.039 |
| 2 | MDVP:APQ | 0.892 | spread1 | 0.031 |
| 3 | D2 | 0.595 | D2 | 0.007 |

![Speaker-average PPE for Parkinson’s and control IDs, with class medians](results/figures/ppe_distribution.png)

### Q3. Are a few features enough?

The one-feature logistic pipeline had the highest observed AUC of the tested subsets. The paired bootstrap difference versus all 22 was **+0.109** (conditional 95% interval +0.035 to +0.195). Feature selection varied across the 40 training folds. Spread1 was selected first in 21, MDVP:APQ in 11, and PPE in 4. At the default score threshold, the top-one pipeline improved specificity from 0.525 to 0.725 while sensitivity fell from 0.846 to 0.733.

| Logistic features | ROC AUC | 95% interval | Balanced accuracy | F1 |
| --- | ---: | --- | ---: | ---: |
| Top 1 | **0.864** | 0.738–0.956 | 0.729 | 0.803 |
| Top 3 | 0.814 | 0.661–0.935 | 0.706 | 0.851 |
| Top 5 | 0.770 | 0.597–0.913 | 0.679 | 0.831 |
| All 22 | 0.755 | 0.580–0.907 | 0.685 | 0.844 |

![Speaker AUC and conditional intervals for the compact and full logistic models](results/figures/compact_models.png)

### Supplementary results

- **Split design.** Every test recording in the recording-split experiment shared its speaker ID with training. Recording-level AUC rose from 0.736 to 0.898 for logistic regression, 0.706 to 0.932 for the SVM, and 0.777 to 0.953 for random forest. [Audit table](results/split_audit.csv)
- **Class imbalance.** The majority baseline had F1 of 0.857, balanced accuracy of 0.500, and specificity of 0.000. The all-feature forest reached F1 of 0.883 and specificity of 0.362. [Full detection metrics](results/detection_metrics.csv)
- **Regularization.** With all 22 features, mean logistic AUC was 0.810 at `C=0.1`, 0.755 at `C=1`, and 0.686 at `C=10`. Stronger shrinkage helped the full model, consistent with the possibility that dimensionality and collinearity contribute to its weaker performance. [Parameter sensitivity](results/parameter_sensitivity.csv)
- **Disputed cohort count.** Removing each possible Parkinson’s ID in turn produced nonlinear logistic AUCs of 0.833–0.871 and full-model AUCs of 0.704–0.795. Nonlinear features led in all 24 reruns. [Cohort sensitivity](results/cohort_sensitivity.csv)

### Secondary result. Can voice estimate symptom severity in new patients?

On the telemonitoring data, voice-only ridge gave the lowest observed motor MAE, **7.26** versus **7.57** for the median baseline. The improvement was 0.31 points. The training median gave the lowest total UPDRS MAE, **8.94**. Adding voice to the age/sex/day model lowered total MAE in the forest, and its error still exceeded the baseline. Complete results for both models are in the [telemonitoring table](results/telemonitoring_metrics.csv).

| Input to ridge or baseline | Motor UPDRS MAE | Total UPDRS MAE |
| --- | ---: | ---: |
| Training median | 7.57 | **8.94** |
| Age, sex, day | 7.38 | 9.60 |
| Voice only | **7.26** | 9.17 |
| Voice plus age, sex, day | 7.64 | 9.92 |

## 4. Discussion

PPE’s prominence aligns with Little et al., whose four-feature SVM included PPE, HNR, RPDE, and DFA. Their 91.4% bootstrap accuracy and our speaker-level AUC estimate different quantities. Twala’s grouped Oxford evaluation found recording-level random forest AUC of 0.808 with participant grouping and 0.959 with recording splits. Our corresponding 0.777 and 0.953 show a similar split effect under a different fold design. [Little et al. (2009)](https://doi.org/10.1109/TBME.2008.2005954), [Twala (2026)](https://doi.org/10.1016/j.ibmed.2026.100499)

Subject-wise testing makes the results more relevant to prediction on a new speaker, while the cohort still has just eight controls and contains only sustained vowels. Repeated folds reuse speakers. The intervals reflect resampling of the observed held-out predictions in this cohort. Feature groups differ in size, and correlations let individual predictors substitute for one another. The class differences could reflect age, sex, recording conditions, or other aspects of the cohort. The detection CSV has limited metadata for investigating those effects. Further work could prespecify a compact model and test it on a larger independent cohort with a broader range of speakers, devices, and voice disorders.

The telemonitoring result suggests that separating two groups via voice and measuring symptom severity across new people are different prediction problems. Total UPDRS covers symptoms beyond voice. Between-person severity differences and interpolation between clinical assessments can also make small errors difficult to improve on. A longitudinal study of change would require a time-ordered protocol and would answer a separate question about prediction within a patient. [Tsanas et al. (2010)](https://pubmed.ncbi.nlm.nih.gov/19932995/)

## 5. Conclusion

In the Oxford detection file, nonlinear voice measures and shimmer carried the strongest group-level signal. Spread1 and PPE were prominent, correlated measures. A training-selected single feature performed well in this cohort, while the recording-split audit demonstrated how much repeat recordings can inflate evaluation. The separate severity results showed limited gains from voice on unseen patients and reinforce the value of simple baselines.

## 6. References

1. Little, M. (2007). *Parkinsons*. UCI Machine Learning Repository. [Dataset DOI](https://doi.org/10.24432/C59C74)
2. Tsanas, A., & Little, M. (2009). *Parkinsons Telemonitoring*. UCI Machine Learning Repository. [Dataset DOI](https://doi.org/10.24432/C5ZS3N)
3. Little, M. A., McSharry, P. E., Roberts, S. J., Costello, D. A. E., & Moroz, I. M. (2007). Exploiting nonlinear recurrence and fractal scaling properties for voice disorder detection. *BioMedical Engineering OnLine*, 6, 23. [Paper](https://doi.org/10.1186/1475-925X-6-23)
4. Little, M. A., McSharry, P. E., Hunter, E. J., Spielman, J., & Ramig, L. O. (2009). Suitability of dysphonia measurements for telemonitoring of Parkinson’s disease. *IEEE Transactions on Biomedical Engineering*, 56(4), 1015–1022. [Paper](https://doi.org/10.1109/TBME.2008.2005954)
5. Tsanas, A., Little, M. A., McSharry, P. E., & Ramig, L. O. (2010). Accurate telemonitoring of Parkinson’s disease progression by noninvasive speech tests. *IEEE Transactions on Biomedical Engineering*, 57(4), 884–893. [Paper](https://pubmed.ncbi.nlm.nih.gov/19932995/)
6. Twala, B. (2026). Evaluation design, class imbalance, and cross-dataset generalisation in voice-based Parkinson’s disease detection. *Intelligence-Based Medicine*, 100499. [Paper](https://doi.org/10.1016/j.ibmed.2026.100499)
