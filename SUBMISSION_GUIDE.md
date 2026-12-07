# AIML 5th-semester Experiential Learning (EL): submission and viva guide

**Contributor:** Shreyas Kale. AIML, 5th semester, Experiential Learning project.
Fill in before submission: college, USN, guide/faculty name, academic year.

## Suggested title

**CellScope: Load-Aware Remaining Useful Life Prediction for Lithium-Ion Batteries from Raw Discharge Curves, with Battery-Level Validation and Explainable Predictions**

## Contribution statement

This project starts from an earlier 3rd-semester Material Science EL repository by Tapan Gupta, Yuvraj Pratap Singh, Raghav Kumara Krishnan and Priyansh Gupta (advisors Gangadhar Angadi and Roopa T S, RV College of Engineering). Its starting point includes:
- the NASA dataset copy
- a Streamlit/FastAPI scaffold
- the v3 battery-disjoint pipeline

That inherited material is credited to its authors.

**Shreyas Kale's 5th-semester AIML work:**

1. **Repository audit:** identified the flawed headline result (v3 test R² −2.84) and its causes.
2. **Lifecycle laboratory:**
   - past-only history features with battery-grouped selection
   - history CSV upload API with full validation
   - an evidence-focused prediction screen
   - lifecycle playback
3. **Raw discharge-profile audit:** integrated charge versus reported capacity, load regimes and cutoff behaviour for all 2,750 discharges.
4. **Raw-curve feature engineering:**
   - incremental-capacity (dQ/dV) peak and position
   - internal-resistance proxy, plateau voltage, energy, early voltage slope and self-heating
   - ratios to an in-regime reference
5. **Load-aware end-of-life labels:** discovered that the v3 test labels were load-switch artefacts, and designed rules for regime reference, invalid discharges, warm-up, persistence, irreversibility and erratic batteries. 21 of 34 labels changed.
6. **v4 pipeline:**
   - nested leave-one-battery-out evaluation
   - separate live and curve models
   - exact Shapley explanations without the `shap` package
   - a versioned model bundle
7. **Dashboard and API updates:** v4 pages, load-aware explorer, raw-curve and label-audit tabs, and the batch template.
8. **Testing and reproducibility:**
   - tests grew from 20 to 48, covering label rules, curve physics, leakage, nested-CV bookkeeping, live/offline agreement, API and dashboard
   - saved fold IDs, source hash and versions
9. **Cleanup:** moved unused earlier code to `legacy/` and removed a module with hardcoded passwords.

AI assistance (Claude Code) was used for implementation support. State this according to your institution's policy on AI-assisted work.

## Presentation outline (12–15 slides)

1. **Problem:** predict cycles until a battery's capacity falls to 80% of its reference, its remaining useful life (RUL).
2. **Dataset:** NASA Li-ion aging data: 34 batteries, 2,747 usable discharges, raw voltage/current/temperature curves.
3. **Starting point:** v3 model selected Ridge Regression; test R² was −2.84 on 3 batteries.
4. **Investigation:** the raw-profile audit shows load currents switching between 1, 2 and 4 A.
5. **Key finding:** show the B0042 chart (*Battery explorer* or *Lifecycle laboratory → Load-aware labels*). Its "end of life" at cycle 42 is the switch to 4 A at 4 °C, where capacity drops to 0.06 Ah. All three v3 test batteries were affected.
6. **Load-aware labels:** the six rules, the audit table (21 of 34 changed), what became censored and what became newly observed.
7. **Raw-curve features:** a voltage-curve plot for one battery at three ages, plus what dQ/dV and resistance mean physically.
8. **Curve features help:** in each controlled experiment (same labels, same batteries), grouped MAE improves:

   | Labels | Snapshot only | + curve features |
   |---|---:|---:|
   | Old (v3) labels | 16.2 | 14.1 |
   | Load-aware labels | 19.6 | 16.5 |

   Load current alone does not explain the gain.
9. **Evaluation protocol:** nested leave-one-battery-out. Every battery is held out once, and model selection is repeated without it.
10. **Results (v4):**

    | | Error per unseen battery | Pooled R² |
    |---|---:|---:|
    | Selection among all (final: XGBoost + curve) | 16.9 cycles | +0.36 |
    | Live model (average of three + load) | **16.8 cycles** | **+0.45** |

    v3 reported −2.84, measured on invalid labels.
11. **Explainability:** permutation importance (capacity ratio, cycle, mean-voltage drop, temperature rise) and a live Shapley chart.
12. **Demo:** Overview → Battery explorer (B0042) → Predict & compare (Shapley chart) → Model evaluation → Lifecycle laboratory.
13. **Limitations and future work:** external dataset, prediction intervals, a sequence model on raw curves.

## Questions to prepare for

**Why did R² go from −2.84 to +0.36–0.45? Did you just tune until it looked good?** No. v3's test labels were wrong: B0042 and B0044 "ended life" at a load switch, and B0041's reference was an aborted 0.056 Ah discharge. v4 fixes the labels and evaluates every battery as unseen data, with model selection repeated inside each fold. The numbers are not directly comparable, and the README says so.

**Why nested leave-one-battery-out instead of a train/test split?** Every battery has been inspected during development, so no untouched test set exists. With 13 batteries, a fixed 3-battery test split is noisy. Nested CV uses every battery once as unseen data, and never selects a model using the battery it is scored on.

**Why not split cycle rows randomly?** Rows from the same battery are strongly correlated. Random splits leak the battery's own trajectory into training and inflate scores.

**What is dQ/dV (incremental capacity) and why does it show aging?** It measures how much charge is delivered per volt of voltage drop. Peaks correspond to electrode phase transitions. As the cell ages (lithium loss, active-material loss), the peak shrinks and shifts. The ratio of the current peak to the reference peak was the strongest curve feature.

**Why is the live model different from the best model?** The best model needs a raw discharge curve. A user entering five numbers has no curve, so the app uses the best snapshot + load model, the average of Ridge, Random Forest and XGBoost. Both are evaluated with the same nested protocol.

**Why an average of three models?** With only 12 training batteries, the choice of a single model is noisy: an earlier run picked Random Forest (19.9 cycles) although Ridge did better on held-out batteries. Averaging the three reduces that variance. It was added as a candidate and chosen by the same nested selection, giving 16.8 cycles (R² 0.45).

**What do the Shapley values mean?** Each input's contribution to the raw prediction relative to an average prediction over 40 reference measurements. With five inputs, all 32 coalitions are computed exactly, so contributions add up to the prediction. They describe the model, not physical causation.

**Were the label rules designed on the same data? Isn't that a bias?** Yes, and it is stated as a limitation. The rules are physically motivated (same-load comparison, persistence, irreversibility), but they need confirmation on an independent dataset.

**Why exclude censored batteries?** Their true end of life is not in the recording. Treating extrapolated values as truth would invent labels. Survival analysis is a possible extension.

**Why no LSTM or CNN?** With 13 independent batteries, a deep model would overfit. Hand-engineered curve features are interpretable and already improve results. A 1D-CNN on raw curves is planned future work, under the same nested protocol.

**Is the error percentile a confidence interval?** No. It is the 90th percentile of held-out errors, which is descriptive. Calibrated intervals (for example conformal prediction grouped by battery) are future work.

## Deliverables checklist

- [ ] Source code, with the `legacy/` folder explained
- [ ] `requirements.txt` / `requirements-dev.txt` and the run instructions in README.md
- [ ] `outputs/v4/evaluation.json`, `oof_predictions.csv`, `label_audit.csv`
- [ ] Screenshots or a screen recording of the demo flow above
- [ ] Report covering the problem, data audit, label fix, features, protocol, results, explainability and limitations
- [ ] Contribution statement and AI-assistance disclosure
- [ ] Do **not** present v3 or the legacy Phase 4/5 scores as current results
