# Extended evaluation

**Student portfolio: Abdul Hadi**

The original training-only selection remains unchanged. Five predeclared shuffled stratified five-fold CV runs (seeds 42, 7, 19, 73, 101) use only the 242 training observations. They are sensitivity estimates, not independent replicates and not a confidence interval. Logistic regression (mean AUC 0.9017) and random forest (0.9007) have nearly identical average scores. SVM averages 0.8852; majority baseline remains 0.5000.

The dashboard exports the fixed scores and observed binary labels for the 61 public-data holdout observations. ROC, precision–recall, AP, Brier and five-bin quantile calibration are generated from these scores. The threshold slider is a descriptive analysis of the test predictions; it must not be used to optimize thresholds. At 0.50 it uses score >= threshold, which can differ from a classifier's native predict() rule, particularly calibrated SVM. The complete model table reports native predictions.

Logistic regression coefficients are regularized and conditional on other variables and the specific one-hot encoding. They are not causal, absolute risk, or evidence for a clinical intervention. Full one-hot encoding makes comparisons among categories particularly sensitive to the parameterization.

All results remain limited by the small historical cohort, possible selection bias, and lack of external validation.
