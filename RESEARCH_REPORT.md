# Statistical Analysis and Machine Learning for Heart Disease Risk Prediction
**Technical research report — AI-assisted worked implementation**

## Abstract
We study retrospective classification of recorded heart disease on the publicly available UCI Cleveland dataset. The 303 records contain 13 predictors and a diagnosis label; six predictor cells are missing. We compare a majority baseline, logistic regression, random forest and radial-basis-function support vector machine. A stratified 80/20 split leaves 242 records for training and 61 for testing. Preprocessing is fitted within five-fold cross-validation; selection is determined by mean training-fold ROC AUC. Logistic regression achieves mean CV AUC 0.9025 and holdout AUC 0.9665 (stratified bootstrap 95% CI 0.9210–0.9957), with 88.52% accuracy. The findings demonstrate a reproducible workflow, not prospective clinical prediction.

## 1. Research objective
Compare models' ability to distinguish the observed binary disease label and assess which numerical and categorical features differ between groups in training data. The working hypothesis is that a regularized linear model with categorical encoding can be competitive with nonlinear models on a small tabular dataset. A majority baseline provides a reference point.

## 2. Dataset and design
The Cleveland subset has 303 historical records, 139 positive labels and 164 negative labels. The original target ranges from zero to four; all nonzero values are treated as presence of recorded disease. The cohort is not a representative screening population. Variables include age, recorded sex, categorical chest-pain type, resting blood pressure, measured cholesterol, fasting blood sugar indicator, resting ECG category, maximum attained heart rate, exercise-induced angina, ST depression, slope, number of major vessels and thal-related measurement. The official UCI codebook is authoritative for the field semantics. No temporal prediction interval is available.

## 3. Statistical methods
The data are split first with seed 42, preserving class proportions. Descriptive summaries, plots and statistical tests use the training portion only. Welch two-sample t-tests compare group means for the five numerical variables without assuming equal variances. We report unadjusted 95% confidence intervals for differences and adjust the family of five p-values using Holm's method. Categorical comparisons use chi-square tests of independence; Cramér's V measures association strength. Eight categorical p-values are adjusted separately. Sparse expected counts are reported and make asymptotic results less reliable (especially for resting ECG). No causal interpretation is warranted. The tests are exploratory and should be replicated.

### Numerical findings (presence minus absence, training data)
| Feature | Difference | 95% CI | Holm p |
|---|---:|---:|---:|
| Age | 3.78 | 1.57 to 5.99 | .0027 |
| Resting blood pressure | 4.80 | .31 to 9.29 | .0725 |
| Cholesterol | 8.17 | -5.05 to 21.39 | .2247 |
| Maximum heart rate | -18.60 | -23.97 to -13.24 | <.0001 |
| ST depression | .882 | .608 to 1.156 | <.0001 |

Age, maximum heart rate and ST depression show evidence of group differences under the specified model and multiplicity adjustment. Resting blood pressure and cholesterol do not meet the adjusted 0.05 threshold; absence of significance does not establish equivalence. Categorical findings include notable associations with chest-pain category, recorded vessel count and thal category. Refer to categorical_tests.csv for full results and expected-count checks.

![Distributions](results/distributions.png)

![Spearman correlations](results/correlations.png)

## 4. Model development
Median imputation and standard scaling process numerical fields. Mode imputation and one-hot encoding process categorical inputs; unseen levels are ignored safely. These transformations are inside sklearn pipelines and fitted separately within each fold to prevent preprocessing leakage. The four algorithms are fixed before evaluation: majority baseline, regularized logistic regression, 400-tree random forest with minimum leaf size 3, and RBF SVM with C=1 and probability estimation. No test-driven tuning is performed. Logistic regression provides a useful interpretable reference but one-hot feature coefficients are not causal effects.

## 5. Evaluation
Training-only five-fold stratified cross-validation measures mean AUC and fold-to-fold standard deviation. Each fixed model is then refit on all training data and evaluated on the same 61 held-out observations. The test AUC uncertainty uses 2,000 stratified bootstrap resamples of held-out predictions; these intervals capture test-sample uncertainty conditional on the fitted model, not uncertainty across institutions or full model development.

| Model | CV AUC | CV SD | Test AUC | Test accuracy | Test F1 |
|---|---:|---:|---:|---:|---:|
| Majority baseline | .5000 | .0000 | .5000 | .5410 | .0000 |
| Logistic regression | .9025 | .0161 | .9665 | .8852 | .8814 |
| Random forest | .8985 | .0334 | .9502 | .8525 | .8475 |
| RBF SVM | .8884 | .0269 | .9643 | .8852 | .8814 |

The selected model is logistic regression, based on its highest training CV AUC, rather than the holdout ranking. Its test set confusion matrix gives 28 true negatives, five false positives, two false negatives and 26 true positives. Precision is .8387, recall .9286, specificity .8485 and Brier score .0797. The higher test AUC than training CV AUC may reflect sampling variability. One split does not establish model superiority; paired repeated resampling or an external test cohort would improve confidence.

![Training CV comparison](results/cv_comparison.png)

![Holdout ROC curves](results/roc_curves.png)

![Confusion matrix](results/confusion_matrix.png)

## 6. Limitations and ethics
The dataset is small, historical and single-centre. Selection, demographic, measurement and labeling biases may affect performance. Some predictors may be diagnostic workup measurements rather than prospective risk factors. Missingness imputation assumes the observed data are useful substitutes, which may not hold. Independence, distributional and chi-square approximations may fail. The bootstrap CI is limited by test size and the particular fitted model. There is no external validation, prospective validation, fairness assessment, decision-curve analysis, clinical threshold selection or deployment review. No individual should use this project for screening, diagnosis, treatment or personal health decisions. Do not input new patient records.

## 7. Reproducibility and future work
Run analysis.py with dependencies listed in requirements.txt. The seed and fixed estimators are documented in code. Output CSVs contain unrounded results for auditability. Future work includes repeated nested cross-validation, comparison of model calibration, external validation using an appropriate independent population, sensitivity analyses, and subgroup reporting with sample sizes and uncertainty. Student authors must independently understand, reproduce and extend the study and disclose AI assistance.

## Reference
Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). Heart Disease [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X (CC BY 4.0).
