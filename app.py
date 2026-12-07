"""CellScope: a research dashboard backed exclusively by the validated API."""
import io
import json
import os
from html import escape
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from battery_ml.v4 import stage_report

ROOT = Path(__file__).resolve().parent
API = os.environ.get("BACKEND_URL", "http://127.0.0.1:8001").rstrip("/")
ACCENT = "#087f5b"
PALETTE = ["#087f5b", "#536c85", "#c08035", "#8b6f99", "#5b9b9b", "#ae6574"]
st.set_page_config(page_title="CellScope | Battery intelligence", page_icon=":material/battery_charging_full:", layout="wide")
st.markdown("<style>" + (ROOT / "frontend/dashboard.css").read_text() + "</style>", unsafe_allow_html=True)


def api(path, method="get", **kwargs):
    try:
        response = requests.request(method, API + path, timeout=30, **kwargs)
        response.raise_for_status()
        return response.json()
    except requests.RequestException as exc:
        detail = "The research API is unavailable. Start the backend and try again."
        if getattr(exc, "response", None) is not None:
            try:
                detail = str(exc.response.json().get("detail", detail))
            except ValueError:
                pass
        raise RuntimeError(detail) from exc


@st.cache_data(ttl=60, show_spinner=False)
def get_data(path):
    return api(path)


def heading(title, description):
    st.title(title)
    st.markdown(f'<p class="page-description">{escape(description)}</p>', unsafe_allow_html=True)


def chart(fig, height=340):
    fig.update_layout(
        template="plotly_white", height=height, paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Segoe UI, sans-serif", color="#34463f", size=12),
        margin=dict(l=10, r=15, t=25, b=15), colorway=PALETTE,
        legend=dict(orientation="h", y=-0.2, title_text=""),
        hoverlabel=dict(bgcolor="white", font_size=13),
    )
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor="#e8eeeb", zeroline=False)
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False, "scrollZoom": False})


def metrics(items):
    for column, (label, value, detail) in zip(st.columns(len(items)), items):
        with column:
            with st.container(border=True):
                st.metric(label, value)
                st.caption(detail)


def download_csv(label, df, filename, key=None):
    # Escape spreadsheet formulas in user-supplied text before CSV export.
    safe = df.copy()
    for col in safe.select_dtypes(include=["object", "str"]).columns:
        safe[col] = safe[col].map(lambda v: "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v)
    st.download_button(label, safe.to_csv(index=False).encode(), filename, "text/csv", key=key)


with st.sidebar:
    st.markdown('<div class="brand">Cell<span>Scope</span></div><div class="brand-subtitle">BATTERY RESEARCH WORKSPACE</div>', unsafe_allow_html=True)
    pages = ["Overview", "Predict & compare", "Battery explorer", "Model evaluation", "Batch analysis", "Lifecycle laboratory"]
    active = st.query_params.get("view", "Overview")
    if "workspace_page" not in st.session_state:
        st.session_state["workspace_page"] = active if active in pages else "Overview"
    page = st.radio("Workspace", pages, key="workspace_page")
    st.query_params["view"] = page
    st.divider()
    st.caption("EXPERIMENT")
    st.markdown("**NASA battery aging**")
    st.caption("Load-aware labels, raw-curve features, every battery held out once.")
    st.markdown("**Research prototype**")
    st.caption("Offline cell-level study. Estimates are not certified maintenance guidance.")
    if st.button("Refresh experiment", icon=":material/refresh:", width="stretch"):
        st.cache_data.clear()
        st.rerun()
    st.link_button("API documentation", API + "/api/docs", width="stretch")

try:
    health = api("/api/health")
    if not health["models_loaded"]:
        raise RuntimeError(health.get("detail") or "Models have not been loaded.")
    ev = get_data("/api/evaluation")
    model_info = get_data("/api/models")
    cycles = pd.DataFrame(get_data("/api/cycles"))
except RuntimeError as exc:
    heading("Connect your research workspace", "Start the validated model service to explore the experiment.")
    st.error(str(exc))
    st.code("python scripts/train_v4.py\npython -m uvicorn backend.server:app --host 127.0.0.1 --port 8001")
    if st.button("Retry connection", type="primary"):
        st.cache_data.clear()
        st.rerun()
    st.stop()

selected = ev["selected_model"]
live = ev["live_model"]
head, live_head = ev["headline"]["all"], ev["headline"]["live"]
comparison = pd.DataFrame(ev["results"])
st.markdown('<div class="workspace-bar"><span>RESEARCH / LITHIUM-ION CELLS · v4</span><span class="service-status">API connected</span></div>', unsafe_allow_html=True)


def overview():
    heading("Battery intelligence, grounded in evidence.", "Explore degradation, estimate remaining life, and inspect performance on batteries the model never saw.")
    metrics([
        ("Batteries in source", str(ev["source_batteries"]), f'{ev["source_rows"]:,} usable discharges'),
        ("End of life seen", str(ev["observed_eol_batteries"]), "80% of reference capacity at the same load"),
        ("Evaluated", str(len(ev["evaluated_batteries"])), "each held out once (nested CV)"),
        ("Held-out error", f'{head["macro_MAE"]:.1f}', f'cycles per unseen battery · pooled R² {head["R2"]:.2f}'),
    ])
    left, right = st.columns([2.1, 1], gap="large")
    with left, st.container(border=True):
        st.subheader("Capacity over a battery’s life")
        st.caption("Evaluated batteries through their load-aware end of life. State of health is relative to the reference capacity at the same load.")
        frame = cycles[cycles.split.eq("evaluated") & (cycles.cycle <= cycles.eol_cycle) & cycles.valid_discharge].copy()
        frame["State of health (%)"] = 100 * frame.capacity / frame.initial_capacity
        fig = px.line(frame, x="cycle", y="State of health (%)", color="battery_id", color_discrete_sequence=PALETTE, labels={"cycle": "Discharge cycle", "battery_id": "Battery"})
        fig.add_hline(y=80, line_dash="dash", line_color="#a36c28", annotation_text="80% EOL")
        chart(fig, 350)
    with right, st.container(border=True):
        st.subheader("Experiment snapshot")
        st.caption("SELECTED BY GROUPED VALIDATION")
        st.markdown(f"**{selected}**")
        st.caption("Best overall; needs a raw discharge curve.")
        st.markdown(f"**{live}**")
        st.caption("Used for manual predictions.")
        st.divider()
        for key, label in [("evaluated_batteries", "Evaluated"), ("censored_batteries", "Censored"), ("excluded_batteries", "Excluded (erratic)")]:
            st.markdown(f"**{label}** · {len(ev[key])} batteries")
            st.caption(", ".join(ev[key]))
    left, right = st.columns([1.2, 1], gap="large")
    with left, st.container(border=True):
        st.subheader("What the model can tell you")
        st.write("An estimate of cycles remaining until capacity first stays at or below 80% of its reference at the same load, from the current cycle, capacity, reference capacity, ambient temperature and load current.")
        st.info(f"v4 replaces v3 labels: {ev['changed_labels_vs_v3']} of {ev['source_batteries']} batteries changed, including three v3 test batteries whose 'end of life' was a load switch.")
    with right, st.container(border=True):
        st.subheader("What remains uncertain")
        st.write(f"{len(ev['censored_batteries'])} batteries never reach the threshold in their recording and are excluded from accuracy claims.")
        st.caption("Every battery was inspected during development, so no untouched test set remains. An external dataset is needed for a final accuracy claim.")


def prediction():
    heading("Estimate remaining useful life", "Enter a current measurement. Compare scenarios without implying a causal effect on battery aging.")
    left, right = st.columns([1, 1.6], gap="large")
    with left, st.container(border=True):
        st.subheader("Battery measurements")
        recorded = cycles[cycles.valid_discharge & cycles.load_current.notna()]
        sample_id = st.selectbox("Load a recorded battery", ["Manual input"] + sorted(recorded.battery_id.unique().tolist()))
        defaults = {"cycle": 60, "capacity": 1.7, "initial_capacity": 1.86, "temperature": 24.0, "load_current": 2.0}
        if sample_id != "Manual input":
            cell = recorded[recorded.battery_id == sample_id]
            sample = cell.iloc[len(cell) // 2]
            defaults = {k: sample[k] for k in defaults}
            st.caption("Loaded the midpoint measurement and its reference at the same load. You can adjust any input before running.")
        with st.form("prediction_form"):
            cycle = st.number_input("Discharge cycle", min_value=1, max_value=10000, value=int(defaults["cycle"]), step=1)
            capacity = st.number_input("Current measured capacity (Ah)", min_value=0.01, max_value=100.0, value=float(defaults["capacity"]), step=0.01, format="%.3f")
            load = st.number_input("Discharge load current (A)", min_value=0.1, max_value=20.0, value=float(defaults["load_current"]), step=0.5)
            initial = st.number_input("Reference capacity at this load (Ah)", min_value=0.01, max_value=100.0, value=float(defaults["initial_capacity"]), step=0.01, format="%.3f", help="Median of the first three valid discharges at the same load current, after any warm-up cycles.")
            temp = st.number_input("Ambient temperature (°C)", min_value=-20.0, max_value=70.0, value=float(defaults["temperature"]), step=1.0)
            model = st.selectbox("Prediction model", model_info["models"], index=model_info["models"].index(live))
            submitted = st.form_submit_button("Estimate remaining life", type="primary", icon=":material/analytics:", width="stretch")
        if submitted:
            with st.spinner("Estimating remaining life…"):
                try:
                    payload = {"cycle": cycle, "capacity": capacity, "initial_capacity": initial, "temperature": temp, "load_current": load}
                    result = api("/api/predict", "post", json={**payload, "model": model})
                    st.session_state["prediction"] = result
                    st.session_state["model_range"] = {m: result["predicted_rul_cycles"] if m == model else api("/api/predict", "post", json={**payload, "model": m})["predicted_rul_cycles"] for m in model_info["models"]}
                    history = st.session_state.setdefault("scenarios", [])
                    history.append({"Scenario": f"Scenario {len(history)+1}", **result["inputs"], "RUL (cycles)": result["predicted_rul_cycles"], "Model": model})
                    st.session_state["scenarios"] = history[-8:]
                except RuntimeError as exc:
                    st.error(str(exc))
    with right:
        result = st.session_state.get("prediction")
        if result is None:
            with st.container(border=True):
                st.subheader("Your estimate appears here")
                st.write("Start with a recorded battery or enter your own measurements, then select Estimate remaining life.")
                st.caption("Five measured inputs. Every estimate comes with an exact Shapley explanation.")
            return
        with st.container(border=True):
            st.caption("LAST SUBMITTED MEASUREMENT")
            st.markdown(f'<div class="rul-value">{result["predicted_rul_cycles"]:,.1f}<span> cycles remaining</span></div>', unsafe_allow_html=True)
            st.write(result["battery_health"])
            st.caption(f'Model: {result["model_used"]}')
            spread = st.session_state.get("model_range") or {}
            if len(spread) > 1:
                low, high = min(spread.values()), max(spread.values())
                st.markdown(f"**Range across live models: {low:,.1f} – {high:,.1f} cycles**")
                errors = {f"{r['model']} / {r['variant']}": r["macro_MAE"] for r in ev["results"]}
                st.dataframe(pd.DataFrame([{"Model": m, "RUL (cycles)": v, "Held-out error per battery (cycles)": round(errors.get(m, float("nan")), 1), "Default": "✓" if m == live else ""} for m, v in spread.items()]), hide_index=True, width="stretch")
                st.caption("Models disagreeing is a sign of uncertainty. The default was chosen by grouped validation before final scoring; held-out errors come from nested leave-one-battery-out.")
            st.divider()
            a, b = st.columns(2)
            a.metric("State of health", f'{result["soh_percent"]:.1f}%')
            b.metric("Linear baseline", f'{result["linear_baseline_cycles"]:.1f} cycles')
            st.caption("The analytic baseline assumes constant capacity fade and is capped at 1,000 cycles.")
            if result["out_of_range_features"]:
                st.warning("Outside training ranges: " + ", ".join(result["out_of_range_features"]) + ". Treat this estimate cautiously.")
            else:
                st.success("Inputs are within the training feature ranges.")
            st.caption(result["confidence_explanation"])
            if result["validation_absolute_error_p90"] is not None:
                st.info(f'Held-out reference: 90% of absolute errors on unseen batteries were at most {result["validation_absolute_error_p90"]:.1f} cycles. This is not a calibrated interval for this prediction.')
            st.caption(result["recommendation"])
            st.download_button("Download prediction", json.dumps(result, indent=2), "cellscope_prediction.json", "application/json", icon=":material/download:")
        if result.get("explanation"):
            with st.container(border=True):
                st.markdown("**Why this estimate?**")
                ex = result["explanation"]
                contrib = pd.DataFrame(ex["contributions"].items(), columns=["Input", "Contribution (cycles)"]).sort_values("Contribution (cycles)")
                chart(px.bar(contrib, x="Contribution (cycles)", y="Input", orientation="h", color_discrete_sequence=[ACCENT]), 260)
                st.caption(f'Average prediction {ex["base_value"]:.1f} cycles + contributions = raw model output. {ex["method"]}')
        with st.expander("Inspect submitted inputs and derived features"):
            st.json(result["inputs"])
            st.dataframe(pd.DataFrame(result["features"].items(), columns=["Feature", "Value"]), hide_index=True, width="stretch")
    history = pd.DataFrame(st.session_state.get("scenarios", []))
    if not history.empty:
        st.subheader("Scenario comparison")
        st.caption("Last eight submitted scenarios. Changes reflect model sensitivity, not a controlled aging experiment.")
        st.dataframe(history, hide_index=True, width="stretch")
        download_csv("Download scenarios", history, "scenarios.csv")
        if st.button("Clear scenarios"):
            st.session_state["scenarios"] = []
            st.rerun()


def explorer():
    heading("Explore the source measurements", "Inspect complete trajectories, load regimes, and which outcomes are observed, censored or excluded.")
    a, b = st.columns([1, 2])
    with a:
        battery = st.selectbox("Battery", sorted(cycles.battery_id.unique()))
    frame = cycles[cycles.battery_id == battery].sort_values("cycle").copy()
    first = frame.iloc[0]
    with b:
        st.caption("DATA PARTITION")
        st.write(str(first["split"]).capitalize() + " · " + str(first["la_status"]).capitalize())
    loads = ", ".join(f"{int(v)} A" for v in sorted(frame.regime.unique()))
    metrics([
        ("Recorded discharges", str(len(frame)), f"Loads: {loads}"),
        ("Invalid discharges", str(int((~frame.valid_discharge).sum())), "Aborted runs or spikes"),
        ("Latest capacity", f"{frame.capacity.iloc[-1]:.3f} Ah", "Last recorded discharge"),
        ("Load-aware EOL", str(int(first.eol_cycle)) if first.eol_observed else "Not observed",
         f"v3: {int(first.v3_eol_cycle)}" if pd.notna(first.v3_eol_cycle) else "v3: not observed"),
    ])
    with st.container(border=True):
        frame["Load"] = frame.regime.astype(int).astype(str) + " A"
        frame["Discharge"] = frame.valid_discharge.map({True: "valid", False: "invalid"})
        fig = px.scatter(frame, x="cycle", y="capacity", color="Load", symbol="Discharge", symbol_map={"valid": "circle", "invalid": "x"},
                         color_discrete_sequence=PALETTE, labels={"cycle": "Discharge cycle", "capacity": "Capacity (Ah)"})
        if first.eol_observed:
            fig.add_vline(x=first.eol_cycle, line_dash="dash", line_color="#087f5b", annotation_text="load-aware EOL")
        if pd.notna(first.v3_eol_cycle):
            fig.add_vline(x=first.v3_eol_cycle, line_dash="dot", line_color="#ae6574", annotation_text="v3 EOL", annotation_position="bottom right")
        chart(fig, 380)
    if not first.eol_observed:
        st.warning("This battery has no observed load-aware EOL. It is excluded from training and accuracy metrics.")
    st.subheader("Cycle-level data")
    st.dataframe(frame[["cycle", "capacity", "load_current", "initial_capacity", "temperature", "valid_discharge", "rul", "filename"]].rename(columns={"initial_capacity": "reference_capacity"}), hide_index=True, width="stretch", height=300)
    download_csv("Download battery measurements", frame, f"{battery}_measurements.csv")


def evaluation():
    heading("Evaluate the evidence", "Nested leave-one-battery-out validation: every number below comes from a battery the model never saw.")
    st.caption(f"Best overall: {selected} · Manual predictions: {live}")
    metrics([
        ("Held-out error", f'{head["macro_MAE"]:.2f}', "cycles · mean of per-battery MAE"),
        ("Pooled MAE", f'{head["MAE"]:.1f}', f'cycles · RMSE {head["RMSE"]:.1f}; long-lived cells weigh more'),
        ("Pooled R²", f'{head["R2"]:.3f}', f'live model: {live_head["R2"]:.3f}'),
        ("Held-out rows", str(int(head["samples"])), f'{len(ev["evaluated_batteries"])} batteries'),
    ])
    st.info("No untouched test batteries remain: all were inspected during development. Each fold repeats model selection without its held-out battery, which is the least biased estimate available here.")
    tab1, tab2, tab3, tab4 = st.tabs(["Model comparison", "Prediction errors", "Features & folds", "Protocol & limitations"])
    with tab1:
        with st.container(border=True):
            fig = px.bar(comparison, x="model", y="macro_MAE", color="variant", barmode="group", color_discrete_sequence=PALETTE, labels={"macro_MAE": "Held-out MAE per battery (cycles)", "model": "", "variant": "Features"})
            chart(fig, 330)
        st.dataframe(comparison.rename(columns={"macro_MAE": "MAE per battery", "MAE": "Pooled MAE", "RMSE": "Pooled RMSE", "R2": "Pooled R²"}), hide_index=True, width="stretch")
        st.caption("Each fixed recipe evaluated leave-one-battery-out. Picking the best row of this table after the fact is optimistic; the headline uses nested selection instead.")
        download_csv("Download comparison", comparison, "model_comparison.csv")
    with tab2:
        predictions = pd.DataFrame(get_data("/api/test-predictions"))
        names = predictions.model.unique().tolist()
        choice = st.selectbox("Inspect model", names, index=names.index("Nested selection / all"))
        part = predictions[predictions.model == choice].copy()
        left, right = st.columns(2)
        with left, st.container(border=True):
            st.subheader("Actual vs predicted")
            fig = px.scatter(part, x="rul", y="prediction", color="battery_id", opacity=.7, color_discrete_sequence=PALETTE, labels={"rul": "Actual RUL (cycles)", "prediction": "Predicted RUL (cycles)"})
            limit = max(part.rul.max(), part.prediction.max())
            fig.add_shape(type="line", x0=0, y0=0, x1=limit, y1=limit, line=dict(dash="dash", color="#96a69d"))
            chart(fig)
        with right, st.container(border=True):
            st.subheader("Error by cycle")
            part["Error (cycles)"] = part.prediction - part.rul
            chart(px.scatter(part, x="cycle", y="Error (cycles)", color="battery_id", color_discrete_sequence=PALETTE, labels={"cycle": "Discharge cycle"}))
        report = stage_report(part)
        st.subheader("Error by life stage")
        st.caption("Same bands as the 3rd-semester report. Bias above zero means the model predicts too much remaining life.")
        stages, spread = st.columns([2, 1])
        stages.dataframe(pd.DataFrame(report["stages"]).round(1).rename(columns={"stage": "Life stage", "rows": "Rows", "batteries": "Batteries", "MAE": "MAE (cycles)", "bias": "Bias (cycles)"}), hide_index=True, width="stretch")
        spread.metric("Prediction spread", f'{report["spread"]["ratio"]:.0%} of actual', help="Standard deviation of predictions divided by that of the true RUL. Near 0% means the model predicts almost the same value every time (prediction collapse).")
        spread.caption(f'Predicted SD {report["spread"]["prediction_std"]:.1f} vs actual SD {report["spread"]["actual_std"]:.1f} cycles.')
        st.subheader("Nested selection: per-battery performance")
        st.dataframe(pd.DataFrame(ev["per_battery"]), hide_index=True, width="stretch")
        download_csv("Download held-out predictions", part, "heldout_predictions.csv")
    with tab3:
        imp = pd.DataFrame(ev["permutation_importance"]).sort_values("MAE_increase").tail(12)
        st.subheader(f"Which features matter? ({selected})")
        st.caption("Increase in MAE on each held-out battery when a feature is shuffled, weighted by rows. Correlated features share information; not a causal explanation.")
        chart(px.bar(imp, y="feature", x="MAE_increase", orientation="h", color_discrete_sequence=[ACCENT], labels={"MAE_increase": "MAE increase (cycles)", "feature": ""}), 360)
        st.subheader("Nested folds")
        st.caption("One fold per battery. The chosen model is picked by inner grouped CV on the other batteries only.")
        st.dataframe(pd.DataFrame(ev["group_cv"]), hide_index=True, width="stretch")
        st.subheader("Explain individual predictions")
        try:
            explanations = get_data("/api/explanations")
            st.caption(explanations["note"])
            options = [f"{r['battery_id']} · cycle {r['cycle']}" for r in explanations["examples"]]
            pick = st.selectbox("Shapley example", options)
            example = explanations["examples"][options.index(pick)]
            st.write(f"Actual: {example['actual_rul']:.1f} cycles · Held-out prediction: {example['displayed_prediction']:.1f} cycles")
            contributions = pd.DataFrame(example["contributions"].items(), columns=["Input", "Contribution (cycles)"]).sort_values("Contribution (cycles)")
            chart(px.bar(contributions, x="Contribution (cycles)", y="Input", orientation="h", color_discrete_sequence=[ACCENT]), 280)
            st.caption(f"{explanations['method']}. Background expectation {example['base_value']:.2f} + contributions = raw prediction {example['raw_prediction']:.2f} cycles.")
        except RuntimeError as exc:
            st.info(str(exc))
    with tab4:
        st.markdown("**Target:** first valid discharge whose capacity is at or below 80% of the reference at the same load, persists for three discharges and never recovers above 90%. RUL = that cycle minus the current cycle.")
        st.markdown("**Validation:** outer leave-one-battery-out; inner leave-one-battery-out CV selects among Ridge, Random Forest, XGBoost and their average, with snapshot + load or snapshot + curve features.")
        st.markdown(f"**Labels changed from v3:** {ev['changed_labels_vs_v3']} batteries. See Lifecycle laboratory → Load-aware labels.")
        for limitation in ev["limitations"]:
            st.write("• " + limitation)
        st.download_button("Download experiment manifest", json.dumps(ev, indent=2), "evaluation_manifest.json", "application/json")
        st.caption("Source SHA-256: " + ev["source_sha256"])
        st.json(ev["versions"], expanded=False)


def batch():
    heading("Analyze a batch of measurements", "Upload up to 1,000 rows. Download predictions with clear row-level validation results.")
    left, right = st.columns([1, 1.7], gap="large")
    with left, st.container(border=True):
        st.subheader("Prepare your CSV")
        st.write("Required columns: cycle, capacity, initial_capacity, temperature, load_current.")
        st.caption("Capacities in Ah (initial_capacity = reference at the same load); temperature in °C; load current in A. Optional columns: battery_id and model.")
        template = "battery_id,cycle,capacity,initial_capacity,temperature,load_current\nsample_cell,60,1.70,1.86,24,2\n"
        st.download_button("Download CSV template", template, "battery_template.csv", "text/csv", icon=":material/download:")
        upload = st.file_uploader("Battery measurements", type=["csv"], help="Maximum 2 MB. Each row is validated independently.")
        if st.button("Run batch analysis", type="primary", disabled=upload is None, width="stretch"):
            with st.spinner("Analyzing measurements…"):
                try:
                    result = api("/api/predict/batch", "post", files={"file": (upload.name, upload.getvalue(), "text/csv")})
                    st.session_state["batch_result"] = result
                    st.session_state["batch_name"] = upload.name
                except RuntimeError as exc:
                    st.error(str(exc))
    with right:
        result = st.session_state.get("batch_result")
        if result is None:
            with st.container(border=True):
                st.subheader("Ready for your measurements")
                st.write("Download the template, add one current measurement per row, and upload your CSV. Invalid rows are reported individually.")
        else:
            st.caption("RESULTS FOR " + st.session_state.get("batch_name", "uploaded CSV"))
            metrics([("Rows submitted", str(result["total_rows"]), "CSV records"), ("Successful", str(result["processed_rows"]), "Predictions generated"), ("Needs attention", str(result["total_rows"]-result["processed_rows"]), "Review row errors")])
            frame = pd.DataFrame(result["results"])
            st.dataframe(frame, hide_index=True, width="stretch")
            download_csv("Download batch results", frame, "batch_results.csv")

from frontend.history_view import render as history_view

try:
    {"Lifecycle laboratory": lambda: history_view(api, cycles, chart, metrics), "Overview": overview, "Predict & compare": prediction, "Battery explorer": explorer, "Model evaluation": evaluation, "Batch analysis": batch}[page]()
except RuntimeError as exc:
    st.error(str(exc))
st.divider()
st.caption("CellScope · NASA battery aging research · Reproducible experiments, transparent limitations.")
