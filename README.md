# AgriPak Farms — Low-Yield Risk Prediction

Week 1-2 machine-learning internship project: establish a reproducible data
pipeline, compare classifiers with cross-validation, select a low-yield risk
model, and perform an initial leakage sanity check.

## Objective

Predict `low_yield_risk` (0 = no low-yield risk, 1 = low-yield risk) using
field, crop, weather, and farming-practice features available in the supplied
dataset. The intended use is to identify risk before harvest so that action
can be taken in time.

## Repository structure

```text
data/raw/          Original supplied dataset
data/processed/    Cleaned data and reproducible train/test split
src/               Cleaning, splitting, baseline, leakage, and pipeline scripts
notebooks/         Space for exploratory notebooks
reports/           Metrics, classification report, confusion matrix, leakage scan
```

## Requirements

- Python 3.10 or newer
- pip

Install dependencies:

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run the complete Week 1 pipeline

From the repository root:

```bash
python -m src.run_pipeline
```

The pipeline:
1. Loads `data/raw/crop_data.csv`.
2. Validates the expected schema, normalizes categorical text, converts numeric
   columns, removes exact duplicate rows, and handles missing predictor values.
3. Saves the cleaned dataset and a stratified 80:20 train/test split using
   `random_state=42`.
4. Fits preprocessing and Logistic Regression on training data only.
5. Evaluates the held-out test set.
6. Calculates feature-to-target correlations and flags absolute correlations
   above 0.90.

## Dataset and cleaning decisions

The supplied dataset contains 50,000 rows and 10 columns. The target is
`low_yield_risk`. The current source file has no missing values and no exact
duplicate rows, so no rows are removed for those reasons in this run.

- Categorical columns: `region`, `soil_type`, `crop`, `weather_condition`.
  Values are trimmed and blank strings are treated as missing.
- Numeric columns: `rainfall_mm`, `temperature_c`, `fertilizer_used`,
  `irrigation_used`, `days_to_harvest`, and `low_yield_risk` are explicitly
  converted to numeric values.
- Rows without a target label are removed because a supervised model cannot
  learn from an unknown target.
- Missing predictor values are imputed inside the Scikit-learn preprocessing
  pipeline: numeric values use the training-set median and categorical values
  use the training-set most frequent value. This prevents imputation statistics
  from being learned using the held-out test set.
- `fertilizer_used` and `irrigation_used` are validated as binary indicators.
- Exact duplicate rows are removed.
- The target is validated to contain only 0 and 1.

The reusable cleaning function applies these rules. For model fitting, the
baseline also uses a Scikit-learn preprocessing pipeline so learned imputation,
scaling, and category encoding are fitted on training data only.

## Reproducible split

- Test size: 20%
- Training size: 80%
- Stratification: `low_yield_risk`
- Random seed: `42`

Saved files:
- `data/processed/X_train.csv`
- `data/processed/X_test.csv`
- `data/processed/y_train.csv`
- `data/processed/y_test.csv`

## Baseline model

The baseline is Logistic Regression with:
- median imputation and standard scaling for numeric predictors;
- most-frequent imputation and one-hot encoding for categorical predictors;
- `handle_unknown="ignore"` for categories not seen during training;
- `max_iter=1000`.

The baseline run on the supplied dataset produced:

| Metric | Test result |
|---|---:|
| Accuracy | 91.87% |
| Precision (class 1) | 88.84% |
| Recall (class 1) | 87.80% |
| F1-score (class 1) | 88.32% |

The test set contains 10,000 rows. The actual metrics are written to
`reports/baseline_metrics.json`, with the per-class report in
`reports/classification_report.txt` and confusion matrix in
`reports/confusion_matrix.csv`. Run the pipeline to regenerate them.

## Leakage sanity check

The script checks every original predictor against the target. Numeric and
binary features use Pearson correlation. Categorical features are one-hot
encoded, and the strongest absolute correlation among their category
indicators is reported. A feature is flagged when its absolute correlation
is greater than 0.90.

This is a screening test, not proof that leakage is absent. Correlation can
miss leakage, and a highly correlated feature may be a genuine predictor.
Each flagged feature must be reviewed against when the value becomes available
in the real farming workflow. In particular, confirm that each predictor is
known before the low-yield risk prediction is meant to be made.

The scan found **no feature with absolute correlation greater than 0.90**.
The strongest association was `rainfall_mm` (correlation -0.6364), followed by
`fertilizer_used` (-0.3342) and `irrigation_used` (-0.2662). These are plausible
agronomic predictors, not evidence of leakage by themselves. Their timing and
meaning still need confirmation from the project lead. No columns were
correlation-flagged in this run.

See `reports/leakage_report.csv` for all computed values and flags, and
`reports/leakage_findings.md` for the written interpretation.

## Week 2: model comparison and selection

The pipeline compares Logistic Regression, Decision Tree, Random Forest,
Gradient Boosting, and a linear Support Vector Machine using the Week 1 cleaned
data and the same stratified 80:20 split. Each model receives stratified 5-fold
cross-validation on the training set, reporting means and standard deviations
for accuracy, precision, recall, and F1. The held-out test set is evaluated
once for each candidate.

The project model is selected by highest mean CV recall, with mean CV F1 as a
tie-breaker. Recall matters because a false negative leaves an at-risk field
unflagged; F1 balances that priority against false alarms requiring follow-up.
This is a selection rule, not a measured monetary cost for either error.

On the supplied split, **Gradient Boosting** was selected: CV recall 87.99%
(SD 0.78%) and test recall 87.83%; its test accuracy was 91.83%, precision
88.72%, and F1 88.27%. The full model table is in
[`reports/model_comparison.md`](reports/model_comparison.md) and
[`reports/model_comparison.csv`](reports/model_comparison.csv).

Run the complete Week 1-2 pipeline with `python -m src.run_pipeline`. It writes
the comparison, selection rationale, and `models/project_model.joblib`, which
is the selected pipeline refit on the complete training split.

## Important limitations

This is a first baseline on the supplied dataset, not a validated farm-deployment
model. The random split assumes rows are independently sampled. If multiple
rows belong to the same field, farm, season, or time period, a grouped or
time-based evaluation may be more appropriate. Feature availability and target
definition should be confirmed with the project lead before treating results
as operationally reliable.


## Automated tests

Run the unit tests from the repository root:

```bash
python -m unittest discover -s tests -v
```

The tests cover schema/label validation, binary predictor validation, whole-day
validation, deterministic stratified splitting, baseline metric generation,
and leakage-report generation. GitHub Actions runs these tests and the complete
Week 1-2 pipeline on pushes to `main` and `fix/**` branches and on pull requests.

## Week 1 outputs

After running the pipeline, commit the generated split files and reports if
the internship instructions require all outputs to be visible in the public
repository. Do not commit virtual environments, credentials, or unrelated data.
