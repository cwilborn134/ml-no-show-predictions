# Predicting Missed Medical Appointments to Reduce Barriers to Healthcare Access

Machine Learning term project (Fall 2026). We predict which patients are likely to miss a medical appointment so clinics can direct supportive outreach (reminder calls, transportation help, flexible rescheduling) to the patients who need it most. We also check whether the model works equally well for the groups that face the biggest barriers to care.

## Team
| Member | Role |
|---|---|
| Cassandra Wilborn | Data preparation and exploratory data analysis (Part 1) |
| Alejandra Flores | Baseline and improved models (Part 2) |
| Angel Castro | Evaluation and error analysis (Part 3) |

## Files
```
ML_Project_CWilborn_ACastro_AFlores.ipynb
README.md
```

The notebook has three parts that run in order:

| Part | What it does | Output |
|---|---|---|
| 1. Data preparation and EDA | Downloads the data, cleans it, builds new features, explores the data with charts, and splits it 70/15/15 into train/validation/test grouped by patient | `processed/train.csv`, `processed/val.csv`, `processed/test.csv` |
| 2. Models | Trains a logistic regression baseline and 4 random forest runs, picks the best run on the validation set, and scores both models once on the test set | Model comparison table |
| 3. Evaluation and error analysis | Compares the models, tests decision thresholds, analyzes performance by group (welfare, age, gender, disability), looks at the model's mistakes, and checks calibration | CSV files in `results/` |

## Environment
- Google Colab (Python 3). No GPU needed.
- Libraries: `pandas`, `numpy`, `matplotlib`, `scikit-learn`, `kagglehub`. All are pre-installed in Colab.
- To run locally instead, install them with:

```
pip install pandas numpy matplotlib scikit-learn kagglehub jupyter
```

## Data
- **Dataset:** [Medical Appointment No Shows](https://www.kaggle.com/datasets/joniarroba/noshowappointments) (Kaggle), file `KaggleV2-May-2016.csv`
- **Size:** 110,527 appointments, 14 columns, 62,299 patients
- **Source:** public health centers in Vitória, Brazil; appointments from April 29 to June 8, 2016
- **Access:** the notebook downloads the data automatically with `kagglehub`. If Kaggle asks you to log in, create an API token on kaggle.com under Settings > API > Create New Token, then run `kagglehub.login()` and paste your username and key. You can also download the CSV from Kaggle and upload it to the Colab file panel; the notebook uses a local copy if one exists.

## How to reproduce the results
1. Open `ML_Project_CWilborn_ACastro_AFlores.ipynb` in Google Colab.
2. Click **Runtime > Run all**.
3. The notebook downloads and cleans the data, saves the train/validation/test splits to `processed/`, trains both models, and saves the evaluation tables to `results/`.

All random seeds are fixed (`random_state=42`), so the data split and every number in the report come out the same on each run. A full run takes a few minutes.

## Main results (test set)
| Model | Recall | Precision | F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic regression (baseline) | 0.837 | 0.297 | 0.438 | 0.714 |
| Random forest (300 trees, no max depth, 50 samples per leaf) | 0.863 | 0.293 | 0.438 | 0.728 |

## Output files in `results/`
| File | Contents |
|---|---|
| `overall_comparison.csv` | Test-set scores for both models |
| `threshold_table.csv` | Results when flagging only the top 10%, 20%, 30%, or 50% riskiest appointments |
| `group_analysis.csv` | Scores by welfare, age group, gender, and disability, with 95% confidence intervals |
| `welfare_by_age_rf.csv` | Random forest scores for welfare x age group combinations |
| `by_wait_group_rf.csv` | Random forest scores by wait time |
| `caught_vs_missed_noshows_rf.csv` | How caught and missed no-shows differ |
| `by_neighbourhood_rf.csv` | Random forest scores by neighborhood (300+ test appointments) |

## Intended use
The model is meant only for supportive outreach, such as reminders, transportation help, or flexible scheduling. It should not be used to deny appointments, penalize patients, or double-book flagged patients, and its scores should be used for ranking rather than read as exact probabilities.
