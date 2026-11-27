# CS4486 AMP-PD progression forecasting

Group 10 predicts each of the four MDS-UPDRS ratings at the current visit and 6, 12 and 24 months ahead. The submitted **SMAPE+1** model uses the patient's visit and sampling history, protein measurements and peptide measurements available through the forecast month. Earlier UPDRS ratings from the test patient are not required.

## Method

1. For each component, tabulate the SMAPE+1 loss of each possible integer prediction against each observed training rating. A recorded zero counts, and a missing outcome is skipped.
2. Weight training patients by how closely their clinical and sampling calendars match the query patient's observed visits. The mismatch penalties for months 0, 6, 12, 18, 24, 36, 48, 60, 72 and 84 are 0.5, 4, 1.5, 4, 1.5, 1.5, 2, 1, 1 and 1, respectively. These are tunable settings.
3. Fit two ridge regressions on training patients, one for proteins and one for peptides. They estimate a group signal derived from training UPDRS part 3. Available assay signals adjust the calendar weights. Missing assays contribute zero signal.
4. Give training ratings closer to the target month more weight, accounting for the annual visit schedule. Parts 3 and 4 select the lowest-loss integer. Parts 1 and 2 average the candidate integers with votes that decrease as their loss increases, then round. No neural network is used.

## Results

| Evaluation | Scored forecasts | SMAPE+1 (lower is better) |
| --- | ---: | ---: |
| Median baseline, local five-fold | 22,335 | 64.4401 |
| SMAPE+1, same local five-fold | 22,335 | 56.3889 |
| SMAPE+1, Kaggle late submission (private) | | 59.872 |
| SMAPE+1, Kaggle late submission (public) | | 54.822 |

The two local rows use identical held-out patients, forecast requests and observed outcomes. The final model reduced the pooled error by 8.0511 points. The late submission scored 0.312 below the original fifth-place private score of 60.184. Kaggle had closed the competition by then, so the submission received a score without an official competition rank.

The presentation reported 40.27 on 12,697 forecasts from sampling visits. That earlier experiment could use a previous clinical rating for 9,868 forecasts. The submitted model uses the inputs supplied by the competition API, and the default local replay requests forecasts at both clinical and sampling visits.

## Reproduce the local results

Download `train_clinical_data.csv`, `train_proteins.csv` and `train_peptides.csv` into one data directory. [Official competition data](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction/data)

From the repository root, install the dependencies and run the default five-fold comparison. Replace `PATH_TO_DATA` with the data directory.

```bash
python -m pip install -r requirements.txt
python run_experiments.py PATH_TO_DATA --out results
```

To regenerate all three checked-in CSVs for all five input scenarios, run the following command. Both Python entry points support the same options.

```bash
python run_followup_experiments.py PATH_TO_DATA --out results_all --scenario all
```

The default `union` scenario requests all scheduled clinical or protein sampling visits. `filtered` requests clinical visits and supplies assays only at those visits. `separate` uses the same requests and also delivers assays collected separately. `half` adds sampling-only requests for half the held-out patients. `sparse` requests only sampled visits. The cases have different numbers of scored outcomes.

We sort the 248 patient IDs, shuffle with Python's random generator (seed 4486), and assign folds 1 to 5 round-robin. A run writes the exact assignments to `patient_folds.csv` in its output directory. To reuse an existing split, supply `--folds PATH_TO_FOLDS.csv`. Each patient's visits stay together. The local score pools individual forecast errors across folds.

| Output file | Contents |
| --- | --- |
| `cv_summary.csv` | Pooled scores, including the matched median baseline for the default scenario |
| `followup_cv_summary.csv` | Forecast count and SMAPE+1 for each held-out fold and input scenario |
| `final_model_result.csv` | Pooled results for the final model by input scenario |

The run also writes the patient folds and `final_model_breakdown.csv` (error sums and counts by fold, component and horizon) in the chosen output directory. The reference environment was Ubuntu 22.04 LTS, Python 3.11.11, NumPy 2.3.2 and pandas 2.2.3.

## Kaggle submission

The standalone submission notebook distributed with this update contains the same prediction code as `run_followup_experiments.py`. Attach the official competition data and run all cells in a competition-compatible Kaggle notebook. With the repository script available there, the equivalent entry point is `python run_followup_experiments.py PATH_TO_DATA --submit`.

[Team Kaggle notebook](https://www.kaggle.com/code/minhongwei/amp-pd-smape-plus-1-final) · [Competition leaderboard](https://www.kaggle.com/competitions/amp-parkinsons-disease-progression-prediction/leaderboard)
