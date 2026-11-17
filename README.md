# CS4486 AMP-PD

Patient-disjoint five-fold evaluation of longitudinal UPDRS forecasting models.

1. Download the training data from [Kaggle](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction/data).
2. Install NumPy and pandas with `pip install -r requirements.txt`.
3. Run `python run_experiments.py PATH_TO_DATA --out results` for the original models.
4. Run `python run_followup_experiments.py PATH_TO_DATA --out results` for the calendar and earlier-score models.

Both scripts reconstruct the same five folds using seed 4486. The follow-up script writes `followup_cv_summary.csv` and `followup_cv_breakdown.csv`.

| Follow-up model | Five-fold SMAPE+1 |
| --- | ---: |
| Target calendar only | 64.573390 |
| Prior UPDRS carry-forward | 40.788710 |
| Prior UPDRS weighted forecast | 40.268865 |

All rows score the same 12,697 targets in the labeled training files. The last two methods assume access to a patient's strictly earlier clinical scores. The Kaggle competition test interface does not provide those scores. The figures above are cross-validation results.

The repository contains code and aggregate results. See the [AMP_PD Kaggle Notebook](https://www.kaggle.com/code/minhongwei/amp-pd) for the hosted experiment.
