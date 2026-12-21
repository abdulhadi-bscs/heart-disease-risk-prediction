# Statistical Analysis and Machine Learning for Heart Disease Risk Prediction

**Student: Abdul Hadi | BS Computer Science**  
**A reproducible data science portfolio study · UCI Cleveland Heart Disease dataset**

This is an educational retrospective **classification** study, not a validated future-risk prediction tool. It was developed with AI assistance as a portfolio starter for Abdul Hadi. Independent student work and verified contributions must be documented before presenting it as personal research.

## Research question

Can a transparent statistical and machine learning pipeline distinguish recorded heart disease from its absence, and how sensitive is model performance to training cross-validation partitions?

### Research results

| Model | 5-fold CV ROC AUC | Held-out ROC AUC | Accuracy |
|---|---:|---:|---:|
| Logistic regression | 0.902 | 0.966 | 88.52% |
| Random forest | 0.899 | 0.950 | 85.25% |
| RBF SVM | 0.888 | 0.964 | 88.52% |
| Majority baseline | 0.500 | 0.500 | 54.10% |

Selection was performed using training CV only. The original selected logistic regression has a held-out ROC AUC bootstrap interval 0.921–0.996. The test dataset contains just 61 records; the results do not demonstrate clinical validity. The 25-fold sensitivity means (five repeated 5-fold partitions) are 0.9017 for logistic regression, 0.9007 for random forest and 0.8852 for SVM. Their near equality does not imply statistical superiority.

## Interactive research explorer

Open **[docs/index.html](docs/index.html)** locally in a browser or deploy the docs directory with GitHub Pages. It has:
- Model selector with ROC, precision–recall and calibration curves
- Threshold laboratory with live confusion matrix and metrics (exploratory only)
- Downloadable evaluation CSV
- Welch tests, adjusted p-value filter, categorical Cramér's V
- Repeat-CV sensitivity, logistic regression weights and transparent limitations

No account, server, external JavaScript, patient data entry or API key is required.

## Reproduce the study

Tested with Python 3.12. Create a virtual environment and install the pinned dependencies:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python analysis.py
python extended_analysis.py
python build_dashboard.py
python -m unittest discover -s tests -v
```

The build regenerates CSV and JSON results, figures, and the dashboard bundle from the original attributed dataset. For a notebook walkthrough, install Jupyter separately. GitHub Actions is configured to rerun the analyses and tests on changes.

## Study design

- 303 records, 13 predictors, six missing input values.
- Binary label derived from recorded disease code (0 vs 1–4).
- Stratified 242-record training set and 61-record holdout, seed 42.
- Preprocessing inside each training fold; median/mode imputation, scaling, one-hot encoding.
- Candidate models: regularized logistic regression, random forest, RBF SVM and majority baseline.
- Training-only Welch tests, categorical χ² tests and Holm correction.
- AUC bootstrap uncertainty, calibration, precision–recall, repeated-CV sensitivity.
- No external validation, no causal conclusions, no future clinical outcome.

## Repository structure

- `analysis.py`: baseline reproducible research pipeline
- `extended_analysis.py`: additional repeated CV and test prediction export
- `build_dashboard.py`: builds dashboard data and visual assets
- `docs/`: static, responsive research dashboard and baseline PDF
- `results/`: generated figures and data tables
- `notebooks/`: guided exploration
- `tests/`: automated integrity and numerical verification
- `RESEARCH_REPORT.md` and `EXTENDED_RESULTS.md`: research narrative
- `STUDENT_GUIDE.md`: independent contribution and interview checklist
- `data/`: unchanged source file with attribution

## Publication

Create a repository named `heart-disease-risk-prediction` under the student's confirmed GitHub account. Upload the contents of this folder (including hidden `.github/` workflow). Enable GitHub Pages from the main branch's `/docs` directory, following the official GitHub Pages documentation. Do not claim the repository is live until its published URL is checked.

## Data and responsible research

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X. CC BY 4.0. Original Cleveland data included unchanged. No private records or credentials are included. This educational tool is not for screening, diagnosis, treatment or assessment of individuals.

## Contributions

Initial implementation: AI-assisted starter for Abdul Hadi. Student contributions are pending; use meaningful commits to record work that the student actually performs. List the student's concrete contributions here once verified.
