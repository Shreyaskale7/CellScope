# Battery-disjoint evaluation

Selected using validation MAE: **Ridge Regression / noise_augmented**.

The same output rule is used in metrics and inference: nonnegative RUL, with zero at or below 80% measured capacity.

| Model | Variant | Test MAE | Test RMSE | Test R² |
|---|---|---:|---:|---:|
| Ridge Regression | original | 21.35 | 23.13 | -2.460 |
| Random Forest | original | 6.80 | 9.76 | 0.384 |
| XGBoost | original | 6.98 | 9.83 | 0.375 |
| Ridge Regression | noise_augmented | 22.63 | 24.38 | -2.844 |
| Random Forest | noise_augmented | 6.69 | 9.20 | 0.453 |
| XGBoost | noise_augmented | 6.19 | 8.29 | 0.556 |
| Linear degradation | analytic | 128.09 | 316.32 | -646.315 |

## Protocol

{
  "test": [
    "B0041",
    "B0042",
    "B0044"
  ],
  "validation": [
    "B0005",
    "B0018",
    "B0046"
  ],
  "train": [
    "B0006",
    "B0007",
    "B0026",
    "B0040",
    "B0043",
    "B0045",
    "B0047",
    "B0048",
    "B0050"
  ]
}

## Limitations

- Small number of independent batteries; cycle rows are correlated.
- Source trajectories include very low initial capacities and abrupt recoveries. A threshold crossing may reflect operating conditions rather than irreversible aging; investigate source profiles before stronger scientific claims.
- Only observed-EOL batteries contribute to training and primary evaluation; this introduces selection bias.
- Censored battery labels are extrapolated and reported separately, never as ground truth.
- Measurement-noise augmentation is an illustrative assumption, not a validated physical aging model.
- Validation error spread is descriptive, not a calibrated prediction interval.
- Correlated features affect permutation importance; association is not causation.
- No validation on commercial EV packs or other battery chemistries.