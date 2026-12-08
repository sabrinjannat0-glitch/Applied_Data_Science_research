# Cost-Aware Prediction of CVSS Base Scores from Pre-Scoring NVD Features

**Lightweight Machine Learning versus Text-Based Models under Temporal Validation**

Group Armstrong · Applied Data Science · Kyungsung University

| Member | Role |
| --- | --- |
| Sabrin Jannatul Arafat | Team lead, machine-learning modelling |
| Khan MD Saharia | Evaluation and analysis |
| Roy Amit | Data cleaning |

## About the project

When a new vulnerability (CVE) is published, it can wait days or weeks before the National Vulnerability Database (NVD) gives it a CVSS severity score. This project asks how well that score can be predicted from information that exists *before* scoring (the description text, attack-type flags, description length and publication date), and what each model costs to train and run.

Seven models are compared, from a mean-score baseline to XGBoost on compressed TF-IDF text features. All models are trained on CVEs published up to 2023 and tested on CVEs from 2024 to 2026, so the test imitates predicting the future.

## Main results (test set: 94,902 CVEs from 2024–2026)

| Model | MAE | R² | Training time (s) |
| --- | --- | --- | --- |
| Mean-score baseline | 1.381 | −0.006 | 0.00 |
| Ridge (structured features) | 1.390 | −0.041 | 0.02 |
| Random Forest | 1.324 | 0.029 | 10.6 |
| XGBoost | 1.308 | 0.072 | 1.4 |
| TF-IDF + Ridge | 1.064 | 0.320 | 11.6 |
| TF-IDF + structured features, Ridge | 1.075 | 0.287 | 13.8 |
| **XGBoost + text (SVD)** | **1.033** | **0.329** | 26.3 |

The description text carries nearly all of the predictive signal. A robustness check shows that the result does not depend on the small share of descriptions (1.7%) that contain CVSS wording.

## Dataset

The data is **not included** in this repository. Download the *NVD Cybersecurity Dataset* (337,705 CVEs, 19 columns) from Kaggle:

https://www.kaggle.com/datasets/nisargshroff2402/nvd-cybersecurity-dataset

Place `NVD_Cybersecurity_Dataset.csv` in the same folder as `Cybersecurity.py`. Do not open and re-save the CSV in an editor, because this changes the file and its checksum.

## How to run

Requires Python 3.10 or newer.

```bash
pip install pandas numpy scipy scikit-learn xgboost matplotlib
python Cybersecurity.py
```

A full run takes a few minutes on a laptop CPU. All tables (CSV) and figures (PNG) are written to the `improved_results` folder.

## What the script does

1. Loads and audits the dataset, and checks why some scores are 0.0.
2. Removes unscored CVEs and the columns that leak the score (Severity, Exploitability_Score, Impact_Score).
3. Splits the data by publication year: tuning on 2023, final training up to 2023, testing on 2024–2026.
4. Trains and times seven models.
5. Computes MAE, RMSE and R² with bootstrap 95% confidence intervals and a paired bootstrap comparison.
6. Analyses errors by severity band and by year, attack-type effects, the most influential TF-IDF terms, a feature ablation, and a check for CVSS wording leaking through the descriptions.
7. Saves every table and figure used in the report.
