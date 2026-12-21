# Statistical Analysis and Machine Learning for Heart Disease Risk Prediction

**Abdul Hadi | BS Computer Science | Data Science Portfolio**

[Research dashboard (GitHub Pages)](https://abdulhadi-bscs.github.io/heart-disease-risk-prediction/) · [Download complete reproducible project](Abdul_Hadi_Heart_Disease_GitHub_Project_v2.zip)

A reproducible educational study of recorded heart disease classification using the UCI Cleveland dataset. This is an AI-assisted portfolio starter; independent student contributions are pending and must be documented before claiming personal research work. It is not a clinically validated risk prediction tool.

## Research results

| Model | Training CV ROC AUC | Held-out ROC AUC | Accuracy |
|---|---:|---:|---:|
| Logistic regression | 0.902 | 0.966 | 88.52% |
| Random forest | 0.899 | 0.950 | 85.25% |
| RBF SVM | 0.888 | 0.964 | 88.52% |
| Majority baseline | 0.500 | 0.500 | 54.10% |

303 observations, 13 predictors; stratified 242/61 train/test split (seed 42). Model selection used training cross-validation. Logistic regression was selected; held-out bootstrap AUC 95% interval: 0.921–0.996. Five repeated training CV runs are sensitivity analysis, not independent replicates; near-equal performance does not establish statistical superiority.

## Interactive research explorer

- Model selection, ROC and precision–recall curves, calibration
- Adjustable classification threshold and confusion matrix (exploratory only)
- Statistical inference, Holm-adjusted comparisons, Cramér’s V, correlation plots
- Repeat-CV sensitivity and regression coefficients
- Downloadable evaluation CSV and study limitations

## Reproduce the study

Download and extract the [complete repository package](Abdul_Hadi_Heart_Disease_GitHub_Project_v2.zip). It includes the original dataset, results, notebook, baseline PDF, dashboard source, tests and CI configuration. From the extracted project directory, with Python 3.12 in a virtual environment:

```bash
python -m pip install -r requirements.txt
python analysis.py
python extended_analysis.py
python build_dashboard.py
python -m unittest discover -s tests -v
node tests/test_dashboard.cjs
```

The root-level index.html is the self-contained dashboard deployed from main. Source scripts and research documentation are also visible here; the complete directory structure is distributed in the ZIP rather than individually committed.

## Documentation and responsible research

- [Research methods and results](RESEARCH_REPORT.md)
- [Extended evaluation](EXTENDED_RESULTS.md)
- [Student contribution and interview guide](STUDENT_GUIDE.md)

Dataset: Janosi, A., Steinbrunn, W., Pfisterer, M. & Detrano, R. (1989). Heart Disease [Dataset]. UCI Machine Learning Repository. [DOI 10.24432/C52P4X](https://doi.org/10.24432/C52P4X). CC BY 4.0. Small historical cohort; no external validation, causal conclusions or prospective outcome. Not for diagnosis, screening, treatment or personal health assessment.
