# Student contribution and GitHub checklist
This package was generated with AI assistance. Abdul Hadi should independently run and understand it, then make substantive changes and describe his actual contributions.

1. Create a Python environment and execute analysis.py; compare all regenerated results.
2. Read the UCI codebook and write your own description of every feature and the target.
3. Explain why the test split is held out and why preprocessing must occur inside each CV fold.
4. Add a sensitivity experiment: repeat the CV with several seeds; compare the mean and variability. Keep the original test set untouched for the new experiment until decisions are final.
5. Examine numerical distribution assumptions and sparse categories; justify or replace the chi-square test with an appropriate exact/Monte Carlo test.
6. Explore performance by sex and age groups with sample sizes and uncertainty; don't claim fairness from small subgroups.
7. Add a clearly documented calibration plot and explain Brier score.
8. Write your own critical discussion and record your contribution in README.md.
9. Use Git commits for each meaningful contribution. Review all files for personal data before sharing.
10. On GitHub, create a public repo under abdulhadi-bscs (suggested repo name: heart-disease-statistical-ml). Upload the project contents, not the outer ZIP. Never include email passwords or other secrets.

## Interview preparation
- Why is this classification rather than prospective risk prediction?
- What does the ROC curve measure? Why is AUC distinct from accuracy?
- Why is Holm adjustment necessary? What does a confidence interval represent?
- What are leakage, overfitting and sampling variability?
- What happens if the model is tested at another hospital?
- Why are these results not evidence for clinical use?

## Suggested CV entry (use only after genuine completion)
Independent Data Science Portfolio Project — Statistical Analysis and Machine Learning for Heart Disease Classification.
Reproduced and extended an AI-assisted Python research pipeline using the UCI Cleveland dataset; compared statistical and machine-learning methods using stratified cross-validation, held-out evaluation and uncertainty analysis. Document specific independent improvements and link the actual repository.

## Version 2 independent extension
The AI-assisted starter now includes repeated CV and calibration, so do not claim these tasks as your own until independently reproduced and modified. Choose a substantive new contribution: design a training-only permutation test for sparse categories, add a subgroup audit with confidence intervals and honest small-group caveats, or perform a nested training-only model comparison. Document what you changed, why, and what you found. Do not modify or optimize based on the held-out labels.
