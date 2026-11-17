# CS4486 AMP-PD Clinical History Forecast

Group 10 forecasts the four MDS-UPDRS components for the sampling month and
6, 12 and 24 months after it. Each prediction uses only earlier UPDRS scores
when they exist. For a forecast without an earlier score, the same model
estimates from the target month and annual visit timing.

## Reproduce the result

1. Download `train_clinical_data.csv` and `train_proteins.csv` from the
   [Kaggle competition](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction/data).
2. Install the dependencies with `python -m pip install -r requirements.txt`.
3. Run `python run_followup_experiments.py PATH_TO_DATA --out results`.

The script uses the local fold file if present and otherwise reconstructs the
patient split using seed 4486. It writes `final_model_result.csv` and
`final_model_breakdown.csv`.

The pooled patient five-fold **SMAPE+1 is 40.27** across 12,697 observed
forecasts. Of these, 9,868 have a prior score and 2,829 use the target-month
estimate. This is cross-validation on the labeled training files. The Kaggle
competition test API does not provide earlier UPDRS scores.

[Kaggle Notebook](https://www.kaggle.com/code/minhongwei/amp-pd)
