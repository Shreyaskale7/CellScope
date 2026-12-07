# CellScope: Battery Remaining Useful Life Research

A Streamlit dashboard and FastAPI service for inspecting NASA lithium-ion battery measurements, estimating remaining useful life (RUL), and auditing performance on unseen batteries.

This is a **research prototype for an AIML project**, not a certified battery maintenance system. The active pipeline is **version 4** (load-aware labels, raw-curve features, nested battery-level validation). v3 and earlier reports are historical and their accuracy claims are superseded.

## Credits

**AIML 5th-semester Experiential Learning (EL) project**


## Start locally

Needs **Python 3.13** (tested with 3.13.13) and Git. The clone is about 600 MB because it includes the NASA dataset.

~~~powershell
git clone https://github.com/Shreyaskale7/CellScope.git
cd CellScope
python -m venv .venv
.\.venv\Scripts\Activate.ps1      # macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python scripts/train_v4.py        # ~4 minutes: nested CV, final models, explanations
python -m pytest -q
~~~

Start both services with `python scripts/run_local.py` (Ctrl+C stops both), or in two terminals:

~~~powershell
python -m uvicorn backend.server:app --host 127.0.0.1 --port 8001
~~~

~~~powershell
python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
~~~

Open [the dashboard](http://127.0.0.1:8501) or [API documentation](http://127.0.0.1:8001/api/docs). Committed v4 models work immediately with the pinned environment. Retrain when dependency versions change, then restart the API. There is no silent fallback or automatic training at startup.

If something goes wrong:
- **`Activate.ps1` is blocked by execution policy:** run `Set-ExecutionPolicy -Scope Process Bypass` in that terminal, or skip activation and use `.\.venv\Scripts\python` in place of `python`.
- **Several Pythons are installed:** create the environment with `py -3.13 -m venv .venv` on Windows, or `python3.13 -m venv .venv` on macOS/Linux.
- **The clone stops with `early EOF`:** this is a network interruption on the large download. Run the clone again.
- **"Port … is already in use":** another copy is running. Stop it, or start the services on other ports with the two-terminal commands and set `BACKEND_URL` for the dashboard.

## Dashboard

- **Overview:** source counts, evaluated trajectories through load-aware EOL, the nested-CV headline and battery partitions.
- **Predict & compare:** five measured inputs (including load current and the reference capacity at that load), training-range checks, an exact Shapley explanation for every estimate, JSON export and up to eight scenarios.
- **Battery explorer:** all trajectories coloured by load, invalid discharges, v3 versus load-aware EOL, CSV export.
- **Model evaluation:** fixed-recipe comparison, held-out predictions, per-battery metrics, nested folds, permutation importance and Shapley examples.
- **Batch analysis:** CSV template, per-row errors, a 1,000-row / 2 MB limit and downloadable results.
- **Lifecycle laboratory:** history upload and playback, data quality and raw-profile audit, and the three experiments that led to v4.

The frontend sends requests to FastAPI; it does not load or fit models. Set `BACKEND_URL` to change the API location. The local research workspace has no authentication boundary: bind both services to loopback unless you add real authentication and TLS.

## v4 pipeline

**Data.** Source: `nasa_dataset/cleaned_dataset/metadata.csv` plus the raw discharge files (2,747 usable discharges from 34 batteries; 3 raw records have no load phase).

**Target.** The load-aware label from `battery_ml/labels.py` (details below):
- Each discharge is compared only with discharges at the same load current.
- The reference capacity is the median of three valid discharges after warm-up.
- EOL is the first 80% crossing that persists and never recovers above 90%.
- RUL = EOL cycle minus current cycle.

Batteries split as follows:
- 15 reach EOL.
- 17 are censored.
- 2 are excluded as erratic.

13 batteries have training rows (849 rows). Rows start after ten valid discharges at that load, so the reference uses only past data.

**Features.** All variants share `battery_ml/v4.py::make_features`:
- **Snapshot + load:** cycle, capacity, reference capacity, temperature, load current, plus capacity ratio, fade and fade per cycle.
- **Snapshot + curve:** adds the raw discharge-curve indicators from `battery_ml/curves.py`. These are resistance, plateau voltage, energy, incremental-capacity (dQ/dV) peak, early voltage slope and temperature rise, plus their ratios to the in-regime reference discharges.

**Models.** Ridge Regression, Random Forest, XGBoost and their equal-weight average (`VotingRegressor`) with each feature set. Eight candidates in total.

**Evaluation.** Every battery was inspected during development, so no untouched test set remains. Headline metrics come from **nested leave-one-battery-out CV**:
- For each held-out battery, inner leave-one-battery-out CV on the other batteries chooses the candidate. (An earlier 4-fold version tested only ~3 batteries per fold and its ranking was noisy.)
- That candidate is refitted on the other batteries and scored once on the held-out battery.
- Final models are chosen by grouped CV on all 13 batteries and refitted on all of them.

**Deployment.** Manual predictions have no raw curve, so the API serves the best *snapshot + load* model. The best overall model, which needs a curve, is reported in the evaluation.

## Current results (v4)

| Nested leave-one-battery-out | MAE per battery | Pooled MAE | Pooled RMSE | Pooled R² |
|---|---:|---:|---:|---:|
| Selection among all eight | 16.9 | 25.7 | 32.5 | 0.36 |
| Live model (selection among snapshot + load) | **16.8** | 24.4 | 30.0 | **0.45** |

All errors are in cycles.

- Final selection: **XGBoost / snapshot + curve** overall, and **Average of three / snapshot + load** for manual predictions.
- Pooled error is dominated by the long-lived 4 A batteries B0033 and B0034 (EOL at cycles 188 and 127). The MAE per battery weights each battery equally.
- Every live prediction includes exact interventional Shapley values over its five inputs (`battery_ml/explain.py`: all 32 coalitions, no `shap` dependency).

Exact values: [manifest](outputs/v4/evaluation.json), [held-out predictions](outputs/v4/oof_predictions.csv), [label audit](outputs/v4/label_audit.csv).

**By life stage** (best overall model, nested held-out; bands from the 3rd-semester report; bias is predicted minus actual):

| Stage | Rows | Batteries | MAE | Bias |
|---|---:|---:|---:|---:|
| Late (RUL < 30) | 330 | 13 | 18.0 | +13.5 |
| Mid (30–100) | 411 | 10 | 24.4 | −3.8 |
| Early (RUL > 100) | 108 | 3 | 54.0 | −52.1 |

- Error is lowest near end of life, where it matters most.
- Early life is strongly under-predicted, but only three batteries have more than 100 cycles left, so that row is weak evidence.
- Predictions spread 75% as widely as the true values: they shrink toward the average but do not collapse. All of this is saved under `life_stages` in `outputs/v4/evaluation.json`.

### Why v3 is superseded

v3 reported test MAE 22.63 and R² −2.84 on test batteries B0041, B0042 and B0044. The load-aware audit shows those labels were artefacts:
- **B0042 and B0044** "reached EOL" at the switch from 2 A to 4 A, where capacity drops to 0.06 Ah.
- **B0041**'s reference was a 0.056 Ah aborted discharge.

v3 artefacts (`models/validated/`, `outputs/validated/`, `scripts/train_validated_models.py`) are kept for traceability and are not used by the app. v3 used a single train/validation/test split, measurement-noise augmentation and the four-input snapshot. The v4 numbers are **not directly comparable**, because the labels and the evaluated batteries changed.

## Lifecycle laboratory (history experiment)

Question: do past-only trajectory features (capacity slope and variability over the last 5, 10 and 20 observations) improve RUL estimates over the four-input snapshot?

~~~powershell
python scripts/train_history_models.py      # needs outputs/validated/evaluation.json
python scripts/audit_discharge_profiles.py  # raw discharge-profile audit (~15 s)
~~~

- **Protocol:** five-fold battery-grouped cross-validation on the 12 development batteries (train + validation of v3). Fold battery IDs, hyperparameters, EOL rule, versions and source hash are saved in `outputs/history/experiment.json`. B0041, B0042 and B0044 were already inspected in v3, so their scores are labelled *diagnostic*, not independent evidence.
- **Same rules everywhere:** grouped validation, diagnostic scoring, playback and the live API all use `battery_ml.history.output_policy` (nonnegative; zero at or below 80% capacity). A test checks that live API predictions match the saved playback.
- **Result:** XGBoost / snapshot has the lowest grouped macro MAE (16.2 cycles); XGBoost / history scores 16.6. **History features did not improve this experiment.**
- **Raw-profile audit:** integrated discharge current is compared with the reported capacity, alongside load current and cutoff voltage. 8 of 15 observed EOL labels, including all three diagnostic batteries, fall on a discharge where the reported capacity differs from the integrated charge by more than 5% or the load current changed. B0038–B0044 switch between 1, 2 and 4 A loads. This means part of the "aging" signal is a change in operating conditions. Flags are reported, never used to edit data.

**API:** `POST /api/history/predict` (CSV upload, optional `model` query), `GET /api/history/template`, `GET /api/history/experiment`. Uploads are checked for required columns, missing/non-numeric values (with CSV line numbers), duplicate battery/cycle rows, a constant initial capacity per battery, Ah rather than mAh, 1–1,000 rows and 2 MB.

**Dashboard:** *Lifecycle laboratory → Predict from history* accepts a recorded battery (truncated at a chosen cycle) or an uploaded CSV, and shows the estimate, state of health, recent and longer-window fade, quality warnings, all six model estimates, and the past-only features.

**Still required:** a fresh external dataset or genuinely untouched batteries for a final accuracy claim, and EOL labels that account for load-regime changes.

## Raw discharge-curve features

Question: do health indicators taken from the raw voltage, current and temperature curve of each discharge improve RUL estimates over the snapshot inputs?

~~~powershell
python scripts/train_curve_models.py   # first run extracts features from ~2,750 raw files (~20 s), then caches them
~~~

`battery_ml/curves.py` computes, per discharge:

| Feature | Meaning |
|---|---|
| `load_current` | median discharge current (A) |
| `resistance` | voltage sag at load onset ÷ current (Ω), an internal-resistance proxy |
| `mean_voltage`, `energy_wh` | charge-weighted plateau voltage; delivered energy |
| `ic_peak`, `ic_peak_voltage` | incremental-capacity (dQ/dV, 0.05 V bins) peak height and position |
| `early_voltage_slope` | voltage slope over the first 5 minutes under load (V/min) |
| `temperature_rise` | self-heating during the discharge |
| `resistance_ratio`, `mean_voltage_drop`, `ic_peak_ratio` | the same quantities relative to the battery's *first* discharge (a past measurement; ratios capped at 5) |

Only the current discharge and the battery's first discharge are used, so no future data enters. 3 raw records with no usable load phase are left missing and median-imputed inside each training fold.

**Result:** five-fold battery-grouped CV on the 12 development batteries, using the same folds and rules as the history experiment.

| Model | Snapshot | + load current (ablation) | + curve features |
|---|---:|---:|---:|
| Ridge Regression | 31.19 | 31.98 | 21.09 |
| Random Forest | 17.88 | 22.58 | 15.13 |
| **XGBoost** | 16.23 | 18.53 | **14.11** |

Values are grouped macro MAE in cycles.

- Curve features reduce error for every model family. XGBoost improves by 13% and is better on 8 of 12 batteries; Random Forest is better on 9 of 12.
- Adding load current alone makes results worse, so the gain is not simply knowing the load regime.
- XGBoost's largest gain shares: `ic_peak_ratio` 46%, `energy_wh` 22%, `resistance` 7%.
- On the three already-inspected diagnostic batteries, XGBoost + curve scores 7.65 versus 6.90 for the snapshot model. Three batteries are too few to settle this, and they are not used for selection.
- Live predictions from uploaded raw curves are not yet offered: the API still takes capacity measurements only.

The dashboard's *Lifecycle laboratory → Raw curve features* tab shows the comparison, per-battery errors, feature importance and discharge curves for any battery.

## Load-aware end-of-life labels

The v3 label compares every discharge with the battery's first discharge, whatever the load. Several cells switch between 1, 2 and 4 A, and capacity depends strongly on discharge rate.

- **B0042, B0043, B0044** (all three v3 test batteries in this group) "reach EOL" at cycle 42. That is the switch from 2 A to 4 A, where capacity drops from about 1.5 Ah to 0.06 Ah: a cutoff-limited discharge at 4 °C, not aging.
- **B0040** has the same problem at cycle 46.
- **B0041**'s v3 reference is a 0.056 Ah aborted discharge.

~~~powershell
python scripts/train_load_aware_models.py   # writes outputs/labels/
~~~

Rules in `battery_ml/labels.py`:

1. **Regime:** the rounded load current of each discharge.
2. **Invalid discharge:** capacity outside 50–150% of the centred five-discharge median in its regime (aborted runs, spikes).
3. **Reference:** median of three valid discharges, starting at the first within 90% of the largest of the first ten. This skips warm-up cycles such as B0033/B0034 rising from 0.7 to 1.7 Ah.
4. **Unreliable regime:** reference below half of the battery's best regime reference.
5. **Erratic battery:** more than 15% of consecutive discharges change by over 30% (B0050, B0052). These are excluded.
6. **EOL:** first valid discharge in a reliable regime with SOH ≤ 80%, where the median of it and the next two is also ≤ 80% (persistent), and no later discharge in that regime recovers above 90% (irreversible).

Labels may use future measurements. Model rows start after ten valid discharges in the regime, so the reference feature uses only past data. Curve ratios are recomputed against the same in-regime reference discharges.

**Label audit** (`outputs/labels/label_audit.csv`): 21 of 34 batteries change.

| Change | Batteries |
|---|---|
| Fake EOL from a cutoff-limited / load-switch regime: now censored | B0040, B0042, B0043, B0044 |
| Temporary dip that recovered: now censored | B0026 |
| Later EOL from a robust reference | B0005, B0007, B0018, B0041, B0045–B0048 |
| Newly observed EOL (warm-up or aborted first discharge hid it) | B0033, B0034, B0049, B0051, B0054, B0055 |
| Excluded as erratic | B0050, B0052 |

Result: 15 observed, 17 censored, 2 excluded. Grouped 5-fold CV on 12 development batteries (B0041 is diagnostic only, 3 rows):

| Model | Snapshot + load | + curve features |
|---|---:|---:|
| Ridge Regression | 18.38 | 23.63 |
| Random Forest | 19.27 | 18.36 |
| **XGBoost** | 19.55 | **16.49** |

Values are grouped macro MAE in cycles.

- Curve features again help the tree models: XGBoost improves by 16%.
- These errors are **not comparable** with v3: the labels and the evaluated batteries changed. The v3 headline metrics were computed on test batteries whose labels were load-switch artefacts, which is the strongest reason to treat them as superseded.
- These rules were designed after inspecting this dataset. They need confirmation on an external dataset.

The dashboard's *Lifecycle laboratory → Load-aware labels* tab shows the audit table, each battery's capacity coloured by load with v3 and load-aware EOL markers, and the retrained models.

## Architecture

~~~mermaid
flowchart LR
    A[NASA metadata + raw discharge curves] --> B[Curve features]
    B --> C[Load-aware labels: regime, reference, persistence]
    C --> D[Eligible rows: past-only reference]
    D --> E[Nested leave-one-battery-out CV]
    E --> F[Headline metrics]
    D --> G[Grouped CV selection + final fit]
    G --> H[v4 model bundle]
    H --> I[FastAPI + exact Shapley]
    I --> J[Streamlit dashboard]
~~~

## Repository map

- `battery_ml/v4.py`, `battery_ml/labels.py`, `battery_ml/curves.py`, `battery_ml/explain.py`: v4 data, labels, features, output policy and Shapley explanations.
- `scripts/train_v4.py`: v4 training, nested CV, explanations and reports → `models/v4/`, `outputs/v4/`.
- `battery_ml/service.py`, `backend/server.py`: read-only v4 inference API with explicit validation.
- `app.py`, `frontend/dashboard.css`, `frontend/history_view.py`: dashboard and Lifecycle laboratory.
- `scripts/train_curve_models.py`, `scripts/train_load_aware_models.py`, `scripts/train_history_models.py`, `scripts/audit_discharge_profiles.py`: the experiments that led to v4 (`outputs/curves/`, `outputs/labels/`, `outputs/history/`).
- `scripts/train_validated_models.py`, `models/validated/`, `outputs/validated/`: superseded v3, kept for traceability (the history experiment reads its split).
- `tests/`: label rules, curve features, leakage, nested-CV bookkeeping, live/offline agreement, API and dashboard tests.
- `SUBMISSION_GUIDE.md`: presentation outline, contributions and viva questions.

- `legacy/`: historical predictors, utilities, phase reports, old pickles, plots and the React placeholder. None of it is imported by the active application; see `legacy/README.md`. Do not cite old reports as current results.

## Validation and remaining limitations

Run `python -m pytest -q`.

Limitations:
- **No untouched test batteries remain**, so the nested-CV figure is the least biased estimate available, not a final accuracy claim.
- **The label rules were designed while inspecting this dataset.**
- **13 evaluated batteries is few**, and cycle rows within a battery are correlated.
- **Censored cells are excluded**, which biases the sample toward cells that faded within the recording.

The next step is validation on an independent dataset (for example CALCE or another NASA/MIT set) using a protocol fixed in advance.
