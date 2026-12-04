from pathlib import Path
import numpy as np, pandas as pd, joblib
import plotly.express as px
import plotly.graph_objects as go
from sklearn.tree import export_text
import streamlit as st
import train as T

st.set_page_config(page_title="Manufacturing Efficiency AI", page_icon="🏭", layout="wide")
CSV = next((p for p in ["Thales_Group_Manufacturing.csv", "data/Thales_Group_Manufacturing.csv"] if Path(p).exists()), None)
if CSV is None:
    st.error("Thales_Group_Manufacturing.csv not found next to app.py"); st.stop()
COL = {"Low": "#d64545", "Medium": "#f2a93b", "High": "#2e9e6b"}


@st.cache_resource(show_spinner="Loading models and data...")
def load_all():
    if not (Path("models.joblib").exists() and Path("predictions.csv").exists()):
        T.main(CSV, ".")
    try:
        B = joblib.load("models.joblib")
    except Exception:
        T.main(CSV, "."); B = joblib.load("models.joblib")
    d = T.load(CSV)
    P = pd.read_csv("predictions.csv")
    d = d.merge(P[["Record", "pred", "confidence"]], on="Record")
    d["NetworkReliability"] = T.engineer(d[T.RAW])["NetworkReliability"]
    d["NetQuality"] = pd.qcut(d["NetworkReliability"].rank(method="first"), 3, labels=["Poor", "Fair", "Good"]).astype(str)
    d["Day"] = d["Timestamp_dt"].dt.date
    return B, d, pd.read_csv("metrics.csv"), pd.read_csv("variant_metrics.csv"), pd.read_csv("importance.csv"), pd.read_csv("group_importance.csv")


B, D, METRICS, VARIANTS, IMP, GIMP = load_all()
FINAL, RULE, REF, RNG = B["final"], B["rule"], B["ref"], B["ranges"]

# ------------------------------------------------ sidebar filters
st.sidebar.header("Filters")
d0, d1 = D.Day.min(), D.Day.max()
win = st.sidebar.date_input("Time window", (d0, d1), min_value=d0, max_value=d1)
if len(win) != 2: st.stop()
machines = st.sidebar.multiselect("Machines", sorted(D.Machine_ID.unique()))
mode_f = st.sidebar.selectbox("Operation mode", ["All"] + sorted(D[T.MODE].unique()))
netq = st.sidebar.select_slider("Network quality", ["All", "Poor", "Fair", "Good"], value="All")
F = D[(D.Day >= win[0]) & (D.Day <= win[1])]
if machines: F = F[F.Machine_ID.isin(machines)]
if mode_f != "All": F = F[F[T.MODE] == mode_f]
if netq != "All": F = F[F.NetQuality == netq]
if F.empty:
    st.warning("No records match these filters."); st.stop()

with st.sidebar.expander("Metric sensitivity (what-if)", expanded=False):
    vals = {}
    for c in T.RAW_NUM:
        lo, hi, med = RNG[c]
        vals[c] = st.slider(c, float(lo), float(hi), float(med), key="s_" + c)
    vals[T.MODE] = st.selectbox("Scenario operation mode", sorted(D[T.MODE].unique()), key="s_mode")

st.title("🏭 AI-Based Manufacturing Efficiency Classification")
st.caption(f"{len(D):,} machine readings, {D.Machine_ID.nunique()} machines, {D.Day.min()} to {D.Day.max()} | "
           "model: Gradient Boosting (class-weighted) | readings in view: " + f"{len(F):,}")
t1, t2, t3, t4 = st.tabs(["Efficiency prediction", "Machine-level insights", "Explainability", "Operational monitoring"])

# ------------------------------------------------ 1 prediction
with t1:
    row = pd.DataFrame([vals])[T.RAW]
    proba = FINAL.predict_proba(row)[0]
    cls = list(FINAL.classes_)
    lab, conf = cls[int(proba.argmax())], float(proba.max())
    a, b, c = st.columns([1, 1, 1.2])
    a.markdown(f"### Predicted efficiency: <span style='color:{COL[lab]}'>{lab}</span>", unsafe_allow_html=True)
    a.caption("Set the values with the sidebar sliders (Metric sensitivity).")
    g = go.Figure(go.Indicator(mode="gauge+number", value=conf * 100, number={"suffix": "%"}, title={"text": "Prediction confidence"},
                               gauge={"axis": {"range": [0, 100]}, "bar": {"color": COL[lab]}}))
    g.update_layout(height=260, margin=dict(t=60, b=10)); b.plotly_chart(g, width="stretch")
    pb = pd.DataFrame({"Class": cls, "Probability": proba}).set_index("Class").reindex(T.CLASSES).reset_index()
    c.plotly_chart(px.bar(pb, x="Class", y="Probability", color="Class", color_discrete_map=COL, range_y=[0, 1], title="Class probabilities").update_layout(height=260, showlegend=False), width="stretch")
    st.info("Why: " + " , ".join(T.tree_reasons(RULE.named_steps["m"], T.RAW_NUM, row[T.RAW_NUM])) +
            f"  ->  **{RULE.predict(row)[0]}**")
    k = st.columns(5)
    sh = F.pred.value_counts(normalize=True)
    k[0].metric("Readings", f"{len(F):,}")
    for i, cl in enumerate(["High", "Medium", "Low"]): k[i + 1].metric(f"{cl} efficiency", f"{sh.get(cl, 0):.1%}")
    k[4].metric("Mean confidence", f"{F.confidence.mean():.1%}")
    st.subheader("Latest readings in the selected window")
    last = F.sort_values("Timestamp_dt", ascending=False).head(15)
    st.dataframe(last[["Timestamp_dt", "Machine_ID", T.MODE, "Production_Speed_units_per_hr", "Error_Rate_%", "pred", "confidence", "Efficiency_Status"]].rename(
        columns={"Timestamp_dt": "Time", "pred": "Predicted", "Efficiency_Status": "Actual"}).round(3), width="stretch", hide_index=True)
    st.plotly_chart(px.histogram(F.sample(min(len(F), 20000), random_state=1), x="confidence", nbins=30, title="Prediction confidence of readings in view"), width="stretch")

# ------------------------------------------------ 2 machine insights
with t2:
    m = st.selectbox("Machine", sorted(F.Machine_ID.unique()))
    fm = F[F.Machine_ID == m]
    day = pd.crosstab(fm.Day, fm.pred, normalize="index").reindex(columns=T.CLASSES, fill_value=0).mul(100).reset_index().melt(id_vars="Day", var_name="Class", value_name="Share %")
    st.plotly_chart(px.line(day, x="Day", y="Share %", color="Class", color_discrete_map=COL, title=f"Machine {m}: daily share of readings by predicted class"), width="stretch")
    fm = fm.sort_values("Timestamp_dt").copy()
    fm["Temp stability (rolling std of 20 readings)"] = fm["Temperature_C"].rolling(20).std()
    st.plotly_chart(px.line(fm.dropna(), x="Timestamp_dt", y="Temp stability (rolling std of 20 readings)", title=f"Machine {m}: sensor stability indicator"), width="stretch")
    prof = F.groupby("Machine_ID").agg(Readings=("Record", "count"), Avg_speed=("Production_Speed_units_per_hr", "mean"),
                                       Avg_error=("Error_Rate_%", "mean"), High=("pred", lambda x: (x == "High").mean() * 100),
                                       Medium=("pred", lambda x: (x == "Medium").mean() * 100), Low=("pred", lambda x: (x == "Low").mean() * 100)).reset_index()
    st.subheader("Machine efficiency profile")
    st.plotly_chart(px.bar(prof.sort_values("Low").tail(15), x="Machine_ID", y="Low", title="15 machines with the highest share of Low-efficiency readings (%)").update_xaxes(type="category"), width="stretch")
    st.dataframe(prof.round(1), width="stretch", hide_index=True)

# ------------------------------------------------ 3 explainability
with t3:
    a, b = st.columns(2)
    a.plotly_chart(px.bar(GIMP[::-1], x="F1_drop", y="Group", orientation="h", title="Impact of each feature group (drop in macro-F1 when shuffled)"), width="stretch")
    b.plotly_chart(px.bar(IMP.head(10)[::-1], x="F1_drop", y="Feature", orientation="h", title="Top individual drivers"), width="stretch")
    st.subheader("Rules learned by the interpretable model")
    st.code(export_text(RULE.named_steps["m"], feature_names=T.RAW_NUM, max_depth=4))
    st.subheader("Explain one reading")
    default = int(F.sort_values("Timestamp_dt").Record.iloc[-1])
    rec = int(st.number_input("Record number", 0, int(D.Record.max()), default, 1))
    r = D[D.Record == rec].iloc[0]
    X1 = D.loc[D.Record == rec, T.RAW]
    pr = FINAL.predict_proba(X1)[0]; pc = list(FINAL.classes_)[int(pr.argmax())]
    st.write(f"Machine **{r.Machine_ID}** at **{r.Timestamp_dt}**: predicted **{pc}** (confidence {pr.max():.1%}), recorded status **{r.Efficiency_Status}**.")
    _, contrib = T.explain_one(FINAL, X1, REF, T.RAW, pc)
    cs = contrib[contrib.abs() > 0.001].sort_values()
    if len(cs):
        st.plotly_chart(px.bar(x=cs.values, y=[f"{k} = {X1[k].iloc[0]:.2f}" if k != T.MODE else f"{k} = {X1[k].iloc[0]}" for k in cs.index], orientation="h",
                               labels={"x": f"Change in probability of '{pc}' versus a typical value", "y": ""}, title="Which inputs drive this classification"), width="stretch")
    else:
        st.caption("No single input moves the probability noticeably on its own.")
    st.write("Decision path: " + " , ".join(T.tree_reasons(RULE.named_steps["m"], T.RAW_NUM, X1[T.RAW_NUM])))
    prev = D[(D.Machine_ID == r.Machine_ID) & (D.Record < rec)]
    if len(prev):
        p0 = prev.iloc[-1]
        verb = "stayed at" if p0.Efficiency_Status == r.Efficiency_Status else ("improved from" if T.CLASSES.index(r.Efficiency_Status) > T.CLASSES.index(p0.Efficiency_Status) else "dropped from")
        st.markdown(f"**Versus this machine's previous reading ({p0.Timestamp_dt}):** efficiency {verb} **{p0.Efficiency_Status}** to **{r.Efficiency_Status}**.")
        dl = pd.DataFrame({"Previous": [p0[c] for c in T.RAW_NUM], "Current": [r[c] for c in T.RAW_NUM]}, index=T.RAW_NUM)
        dl["Change"] = dl.Current - dl.Previous
        st.dataframe(dl.loc[["Production_Speed_units_per_hr", "Error_Rate_%"] + [c for c in T.RAW_NUM if c not in ("Production_Speed_units_per_hr", "Error_Rate_%")]].round(2), width="stretch")
    st.subheader("Model comparison (chronological test window: last 20% of the time line)")
    st.dataframe(METRICS[["Model", "Accuracy", "F1_macro", "CV_F1_mean", "CV_F1_std", "Mean_confidence", "Interpretability"]].round(4), width="stretch", hide_index=True)
    st.caption("Stability = standard deviation of macro-F1 across 5 forward-in-time cross-validation folds (smaller is steadier).")

# ------------------------------------------------ 4 operational monitoring
with t4:
    a, b = st.columns(2)
    om = pd.crosstab(F[T.MODE], F.pred, normalize="index").reindex(columns=T.CLASSES, fill_value=0).mul(100).reset_index().melt(id_vars=T.MODE, var_name="Class", value_name="Share %")
    a.plotly_chart(px.bar(om, x=T.MODE, y="Share %", color="Class", color_discrete_map=COL, title="Efficiency by operation mode (%)"), width="stretch")
    nq = pd.crosstab(F.NetQuality, F.pred, normalize="index").reindex(columns=T.CLASSES, fill_value=0).mul(100).reindex(["Poor", "Fair", "Good"]).dropna(how="all").reset_index().melt(id_vars="NetQuality", var_name="Class", value_name="Share %")
    b.plotly_chart(px.bar(nq, x="NetQuality", y="Share %", color="Class", color_discrete_map=COL, title="Efficiency by network quality (%)"), width="stretch")
    st.subheader("Network vs sensor impact")
    st.plotly_chart(px.bar(GIMP[::-1], x="F1_drop", y="Group", orientation="h", title="Which data groups does the classifier rely on?"), width="stretch")
    st.dataframe(VARIANTS.drop(columns=["Majority_baseline_accuracy"]).round(3), width="stretch", hide_index=True)
    st.caption("Models trained on network-only or sensor-only data score near chance (macro-F1 about 0.25 to 0.26), while production and quality data alone reach 0.997. "
               "In this dataset, efficiency is governed by production speed and error rate; network and sensor readings add no measurable signal.")
    lat = F.assign(LatencyBand=pd.qcut(F["Network_Latency_ms"], 5, duplicates="drop").astype(str))
    lb = lat.groupby("LatencyBand").pred.apply(lambda x: (x == "Low").mean() * 100).reset_index(name="Low share %")
    st.plotly_chart(px.bar(lb, x="LatencyBand", y="Low share %", title="Share of Low-efficiency readings by network latency band"), width="stretch")
