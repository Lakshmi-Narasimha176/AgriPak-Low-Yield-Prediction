# Week 1 leakage sanity-check findings

## Method
Each original predictor was checked against `low_yield_risk`. Numeric and binary
features use Pearson correlation. For categorical features, each category was
one-hot encoded and the strongest absolute correlation among its indicators was
reported. A feature is flagged when its absolute correlation is greater than
0.90.

## Result
No feature exceeded the 0.90 absolute-correlation threshold. Therefore, there
are no correlation-flagged columns to classify as leakage or genuine predictors
in this run.

## Strongest observed associations
| Feature | Correlation | Initial interpretation |
|---|---:|---|
| rainfall_mm | -0.6364 | Plausible agronomic predictor; confirm measurement period and availability before prediction. |
| fertilizer_used | -0.3342 | Plausible management predictor; confirm it records a practice known at prediction time. |
| irrigation_used | -0.2662 | Plausible management predictor; confirm it records a practice known at prediction time. |

These associations do not establish causation and do not prove that the fields
are free of leakage. The project lead should confirm that every input is
available at the intended pre-harvest prediction date. In particular, confirm
whether `days_to_harvest` is known at prediction time and whether any feature
was calculated using post-harvest measurements or the target itself.

## Conclusion
The initial correlation screen did not identify a feature above the specified
threshold. This is a preliminary sanity check only; domain review and further
validation are still required.
