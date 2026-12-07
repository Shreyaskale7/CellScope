"""Interactive research view for the history experiment."""
import io
import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
ROOT = Path(__file__).resolve().parents[1]
COLUMNS = ["battery_id", "cycle", "capacity", "initial_capacity", "temperature"]
TEMPLATE = ",".join(COLUMNS) + "\ncell_a,1,1.86,1.86,24\ncell_a,2,1.85,1.86,24\ncell_a,3,1.85,1.86,24\n"


def evidence(result, history, chart, metrics):
    """Evidence-focused view of one history-based estimate."""
    st.subheader(f"Battery {result['battery_id']}")
    metrics([
        ("Cycles left", f"{result['predicted_rul']:.1f}", result["selected_model"]),
        ("Health", f"{result['soh_percent']:.1f}%", f"State of health at cycle {result['cycle']}"),
        ("Fade", f"{1000*result['recent_slope']:.2f}", f"mAh/cycle, last 5 obs. (20 obs.: {1000*result['longer_slope']:.2f})"),
        ("History", str(result["observations"]), "measurements used"),
    ])
    for warning in result["warnings"]:
        st.warning(warning)
    left, right = st.columns([1.6, 1], gap="large")
    with left, st.container(border=True):
        st.markdown("**Measured capacity**")
        fig = px.line(history, x="cycle", y="capacity", markers=True, labels={"cycle": "Discharge cycle", "capacity": "Capacity (Ah)"})
        fig.add_hline(y=.8 * history.initial_capacity.iloc[0], line_dash="dash", line_color="#a36c28", annotation_text="80% EOL")
        chart(fig, 320)
    with right, st.container(border=True):
        st.markdown("**Model comparison**")
        comp = pd.DataFrame(result["comparisons"])
        chart(px.bar(comp, x="predicted_rul", y="model", orientation="h", labels={"predicted_rul": "Remaining cycles", "model": ""}), 320)
        spread = comp.predicted_rul.max() - comp.predicted_rul.min()
        st.caption(f"Models disagree by {spread:.1f} cycles. Disagreement is not a calibrated uncertainty interval.")
    with st.expander("Quality flags and past-only features"):
        st.dataframe(pd.DataFrame([result["quality"]]), hide_index=True, width="stretch")
        st.dataframe(pd.DataFrame(result["features"].items(), columns=["Feature", "Value"]), hide_index=True, width="stretch")
    st.caption(result["interpretation"])


def predict_tab(api, cycles, chart, metrics):
    with st.container(border=True):
        st.subheader("Battery history")
        left, right = st.columns(2, gap="large")
        with left:
            source = st.radio("Source", ["Recorded battery", "Upload CSV"], horizontal=True, key="history_source")
            if source == "Recorded battery":
                battery = st.selectbox("Battery", sorted(cycles.battery_id.unique()), key="history_battery")
                cell = cycles[cycles.battery_id == battery].sort_values("cycle")
            else:
                st.download_button("Download history template", TEMPLATE, "battery_history_template.csv", "text/csv", icon=":material/download:")
                st.caption("One row per discharge: battery_id, cycle, capacity (Ah), initial_capacity (Ah, constant per battery), temperature (°C). Up to 1,000 rows, 2 MB.")
        with right:
            if source == "Recorded battery":
                through = st.select_slider("Use measurements through cycle", cell.cycle.tolist(), value=cell.cycle.iloc[len(cell)//2], key="history_through")
                payload = cell[cell.cycle <= through][COLUMNS].to_csv(index=False).encode()
                st.caption("Only measurements up to this cycle are sent. Recorded batteries include training cells, so this is a demonstration, not accuracy evidence.")
            else:
                upload = st.file_uploader("History CSV", type=["csv"], key="history_upload")
                payload = upload.getvalue() if upload else None
            experiment = api("/api/history/experiment")
            names = [r["model"] for r in experiment["results"]]
            model = st.selectbox("Model", names, index=names.index(experiment["selected"]), key="history_model")
        if st.button("Estimate from history", type="primary", disabled=payload is None, width="stretch"):
            try:
                result = api("/api/history/predict", "post", params={"model": model}, files={"file": ("history.csv", payload, "text/csv")})
                st.session_state["history_result"] = result
                st.session_state["history_frame"] = pd.read_csv(io.BytesIO(payload))
            except RuntimeError as exc:
                st.session_state.pop("history_result", None)
                st.error(str(exc))
    result = st.session_state.get("history_result")
    if result is None:
        st.caption("Choose a recorded battery or upload your own history, then select Estimate from history. Evidence appears here.")
        return
    frame = st.session_state["history_frame"]
    options = [r["battery_id"] for r in result["results"]]
    pick = st.selectbox("Uploaded battery", options) if len(options) > 1 else options[0]
    chosen = result["results"][options.index(pick)]
    evidence(chosen, frame[frame.battery_id.astype(str) == pick].sort_values("cycle"), chart, metrics)
    st.download_button("Download evidence (JSON)", json.dumps(result, indent=2), "history_evidence.json", "application/json", icon=":material/download:")


def curves_tab(chart, cycles):
    root = ROOT / "outputs/curves"
    if not (root / "experiment.json").exists():
        st.info("Run python scripts/train_curve_models.py to prepare this experiment."); return
    exp = json.loads((root / "experiment.json").read_text())
    scores = pd.DataFrame(exp["results"])
    st.write("Do features from the raw voltage/current/temperature curve improve estimates? Selected by grouped validation: **" + exp["selected"] + "**")
    with st.container(border=True):
        chart(px.bar(scores, x="model", y="grouped_macro_MAE", color="variant", barmode="group",
                     labels={"grouped_macro_MAE": "Grouped validation MAE (cycles)", "model": "", "variant": "Features"}), 320)
    st.dataframe(scores, hide_index=True, width="stretch")
    st.caption("Diagnostic MAE uses the three already-inspected v3 test batteries and is not used for selection. 'snapshot + load current' is an ablation: load current alone does not explain the gain.")
    oof = pd.read_csv(root / "oof_predictions.csv")
    oof["error"] = (oof.prediction - oof.rul).abs()
    family = st.selectbox("Model family", ["XGBoost", "Random Forest", "Ridge Regression"], key="curve_family")
    paired = oof[oof.model.isin([f"{family} / snapshot", f"{family} / snapshot + curve"])].groupby(["battery_id", "model"]).error.mean().reset_index()
    left, right = st.columns(2, gap="large")
    with left, st.container(border=True):
        st.markdown("**Per-battery validation error**")
        chart(px.bar(paired, x="battery_id", y="error", color="model", barmode="group", labels={"error": "MAE (cycles)", "battery_id": ""}), 320)
    with right, st.container(border=True):
        st.markdown("**What the curve model uses (XGBoost gain)**")
        imp = pd.DataFrame(exp["xgboost_curve_importance"]).head(10).sort_values("gain_share")
        chart(px.bar(imp, x="gain_share", y="feature", orientation="h", labels={"gain_share": "Share of gain", "feature": ""}), 320)
    st.subheader("Inspect discharge curves")
    battery = st.selectbox("Battery", sorted(cycles.battery_id.unique()), key="curve_battery")
    cell = cycles[cycles.battery_id == battery].sort_values("cycle")
    picks = cell.iloc[sorted({0, len(cell) // 2, len(cell) - 1})]
    curves = []
    for rec in picks.itertuples():
        raw = pd.read_csv(ROOT / "nasa_dataset/cleaned_dataset/data" / rec.filename)
        raw = raw[-raw.Current_measured > 0.1]
        raw["Discharged (Ah)"] = (-raw.Current_measured * raw.Time.diff().fillna(0) / 3600).cumsum()
        curves.append(raw.assign(Cycle=f"cycle {rec.cycle}"))
    curves = pd.concat(curves)
    with st.container(border=True):
        chart(px.line(curves, x="Discharged (Ah)", y="Voltage_measured", color="Cycle", labels={"Voltage_measured": "Voltage (V)"}), 340)
    st.caption("Aging shortens the curve (less charge) and lowers the plateau (higher resistance). The incremental-capacity peak measures how much charge sits on the plateau; its ratio to the first discharge is the strongest feature.")


def labels_tab(chart):
    root = ROOT / "outputs/labels"
    if not (root / "experiment.json").exists():
        st.info("Run python scripts/train_load_aware_models.py to prepare this experiment."); return
    exp = json.loads((root / "experiment.json").read_text())
    audit = pd.read_csv(root / "label_audit.csv")
    st.write("v3 compares every discharge with the first one, whatever the load. Capacity depends on discharge rate, so a switch from 2 A to 4 A can look like sudden end of life. "
             "Load-aware labels compare each discharge only with discharges at the same load, skip warm-up and aborted runs, and require the 80% crossing to persist and not recover.")
    counts = exp["label_counts"]
    metrics_row = st.columns(3)
    metrics_row[0].metric("Labels changed", f'{exp["changed_labels"]} of {len(audit)}')
    metrics_row[1].metric("Observed EOL", str(counts.get("observed", 0)), help="v3: 15")
    metrics_row[2].metric("Excluded (erratic)", str(counts.get("excluded: erratic capacity", 0)))
    st.dataframe(audit, hide_index=True, width="stretch")
    st.download_button("Download label audit", audit.to_csv(index=False), "label_audit.csv", "text/csv")
    st.subheader("Inspect a battery")
    battery = st.selectbox("Battery", audit.battery_id.tolist(), index=audit.battery_id.tolist().index("B0042"), key="label_battery")
    frame = _labelled()
    cell = frame[frame.battery_id == battery].assign(Load=lambda d: d.regime.astype(str) + " A",
                                                      Discharge=lambda d: d.valid_discharge.map({True: "valid", False: "invalid"}))
    fig = px.scatter(cell, x="cycle", y="capacity", color="Load", symbol="Discharge", symbol_map={"valid": "circle", "invalid": "x"},
                     labels={"cycle": "Discharge cycle", "capacity": "Capacity (Ah)"})
    row = audit[audit.battery_id == battery].iloc[0]
    if pd.notna(row.v3_eol):
        fig.add_vline(x=row.v3_eol, line_dash="dot", line_color="#ae6574", annotation_text="v3 EOL")
    if pd.notna(row.load_aware_eol):
        fig.add_vline(x=row.load_aware_eol, line_dash="dash", line_color="#087f5b", annotation_text="load-aware EOL", annotation_position="bottom right")
    with st.container(border=True):
        chart(fig, 340)
    st.caption(row.reason)
    st.subheader("Models under load-aware labels")
    scores = pd.DataFrame(exp["results"])
    st.write("Selected by grouped validation: **" + exp["selected"] + "**")
    st.dataframe(scores, hide_index=True, width="stretch")
    st.caption("Errors are not directly comparable with v3: the labels and the evaluated batteries changed. Diagnostic MAE covers "
               + (", ".join(exp["diagnostic_batteries"]) or "no batteries") + " only, with very few rows.")


@st.cache_data(show_spinner=False)
def _labelled():
    from battery_ml.data import load_cycles
    from battery_ml.curves import load_curve_features
    from battery_ml.labels import load_aware_labels
    return load_aware_labels(load_curve_features(load_cycles()))


def render(api=None, cycles=None, chart=None, metrics=None):
    st.title("Lifecycle laboratory")
    root = ROOT / 'outputs/history'
    if not (root / 'experiment.json').exists():
        st.info("Run python scripts/train_history_models.py to prepare this experiment."); return
    manifest = json.loads((root / 'experiment.json').read_text())
    st.info(manifest['protocol'])
    tabs = st.tabs(['Predict from history', 'Lifecycle playback', 'Data quality', 'History vs snapshot', 'Raw curve features', 'Load-aware labels'])
    with tabs[4]:
        curves_tab(chart, cycles)
    with tabs[5]:
        labels_tab(chart)
    with tabs[0]:
        predict_tab(api, cycles, chart, metrics)
    with tabs[1]:
        frame = pd.read_csv(root / 'playback.csv')
        model = st.selectbox('Experiment model', list(frame.model.unique()), index=list(frame.model.unique()).index(manifest['selected']))
        battery = st.selectbox('Playback battery', sorted(frame.battery_id.unique()))
        cell = frame[(frame.model == model) & (frame.battery_id == battery)].sort_values('cycle')
        cycle = st.select_slider('Reveal measurements through cycle', options=cell.cycle.tolist())
        visible = cell[cell.cycle <= cycle]; current = visible.iloc[-1]
        st.caption('Diagnostic holdout battery' if current.diagnostic_holdout else 'Development battery: fitted predictions, not independent accuracy evidence')
        a, b, c = st.columns(3)
        a.metric('Estimated remaining cycles', f'{current.prediction:.1f}')
        b.metric('Measured capacity', f'{current.capacity:.3f} Ah')
        c.metric('Available observations', len(visible))
        fig = px.line(visible, x='cycle', y='capacity', labels={'cycle': 'Observed cycle', 'capacity': 'Capacity (Ah)'})
        fig.add_hline(y=.8 * current.initial_capacity, line_dash='dash', annotation_text='EOL threshold')
        st.plotly_chart(fig, width='stretch')
        st.caption('Only measurements up to the selected cycle are shown. History features use past observations only. No calibrated prediction interval is claimed.')
        if st.checkbox('Reveal eventual outcome and prediction error'):
            if current.eol_observed:
                st.write(f"Recorded RUL: {current.rul:.0f} cycles. Absolute error: {abs(current.prediction-current.rul):.1f} cycles.")
            else: st.warning('End of life was not observed; an actual prediction error cannot be calculated.')
        st.download_button('Download visible history', visible.to_csv(index=False), 'visible_history.csv', 'text/csv')
    with tabs[2]:
        quality = pd.read_csv(root / 'quality.csv')
        st.write('Flags identify records requiring investigation; they do not automatically delete measurements or establish physical failure.')
        st.dataframe(quality, hide_index=True, width='stretch')
        st.download_button('Download quality audit', quality.to_csv(index=False), 'quality.csv', 'text/csv')
        st.subheader('Raw discharge-profile audit')
        if (root / 'profile_summary.csv').exists():
            profiles = pd.read_csv(root / 'profile_summary.csv')
            observed = profiles[profiles.eol_observed]
            st.write(f"{int(observed.eol_on_flagged_cycle.sum())} of {len(observed)} observed EOL labels fall on a flagged discharge.")
            st.caption('Capacity mismatch: integrated discharge current differs from the reported capacity by more than 5% (the reported value stops at a cutoff voltage the cell discharged past). '
                       'Load regime change: load current differs from the battery median by more than 20%. Early termination: minimum voltage 0.2 V above the battery median.')
            st.dataframe(profiles, hide_index=True, width='stretch')
            st.download_button('Download profile audit', profiles.to_csv(index=False), 'profile_summary.csv', 'text/csv')
        else:
            st.info('Run python scripts/audit_discharge_profiles.py to audit raw discharge profiles.')
    with tabs[3]:
        scores = pd.DataFrame(manifest['results'])
        st.write('Selected by mean per-battery validation MAE: ' + manifest['selected'])
        st.plotly_chart(px.bar(scores, x='model', y='grouped_macro_MAE', labels={'grouped_macro_MAE': 'Grouped validation MAE (cycles)'}), width='stretch')
        st.dataframe(scores, hide_index=True, width='stretch')
        st.caption(manifest['features'])
        with st.expander('Reproducibility'):
            st.markdown(f"**Command:** `{manifest.get('reproduce', 'python scripts/train_history_models.py')}`")
            st.json({k: manifest.get(k) for k in ['seed', 'source_sha256', 'versions', 'development_batteries', 'diagnostic_batteries', 'validation_folds', 'eol_rule', 'windows', 'hyperparameters']}, expanded=False)

    with tabs[3]:
        st.subheader('Predict from your measured history')
        st.write('Upload one or more cells. Capacities must be in Ah and ambient temperature in degrees Celsius. Initial capacity must be constant per cell.')
        template='battery_id,cycle,capacity,initial_capacity,temperature\ncell_A,1,1.86,1.86,24\ncell_A,2,1.85,1.86,24\ncell_A,3,1.84,1.86,24\n'
        st.download_button('Download historical CSV template',template,'history_template.csv','text/csv')
        upload=st.file_uploader('Historical measurements',type=['csv'],key='history_upload')
        selected=st.selectbox('Model for uploaded history',list(frame.model.unique()),index=list(frame.model.unique()).index(manifest['selected']))
        if st.button('Analyze uploaded history',type='primary',disabled=upload is None):
            with st.spinner('Validating history and comparing models…'):
                try:
                    result=api('/api/history/predict','post',params={'model':selected},files={'file':(upload.name,upload.getvalue(),'text/csv')})
                    st.session_state['history_result']=result
                    st.session_state['history_source']=upload.name
                except RuntimeError as exc:
                    st.session_state.pop('history_result',None)
                    st.error(str(exc))
        result=st.session_state.get('history_result')
        if result:
            st.caption('Results for '+st.session_state['history_source'])
            for cell in result['results']:
                with st.container(border=True):
                    st.subheader(cell['battery_id'])
                    a,b,c=st.columns(3)
                    a.metric('Estimated remaining cycles',f"{cell['predicted_rul']:.1f}")
                    b.metric('State of health',f"{cell['soh_percent']:.1f}%")
                    c.metric('Measurements available',cell['observations'])
                    st.write('Model: '+cell['selected_model'])
                    st.write(f"Recent capacity slope: {cell['recent_slope']:.5f} Ah/cycle. Longer-window slope: {cell['longer_slope']:.5f} Ah/cycle.")
                    for warning in cell['warnings']:st.warning(warning)
                    st.caption(cell['interpretation'])
                    st.dataframe(pd.DataFrame(cell['comparisons']),hide_index=True,width='stretch')
                    with st.expander('Inspect exact features and quality flags'):
                        st.json({'features':cell['features'],'quality':cell['quality']})
            st.download_button('Download historical prediction evidence',json.dumps(result,indent=2),'history_evidence.json','application/json')
