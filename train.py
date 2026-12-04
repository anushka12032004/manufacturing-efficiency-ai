"""Manufacturing efficiency classification (High / Medium / Low).
Run: python train.py [csv]   -> models.joblib, predictions.csv, metrics.csv, variant_metrics.csv,
importance.csv, group_importance.csv, summary.json, figures/*.png"""
import sys, json, warnings
from pathlib import Path
import numpy as np, pandas as pd, joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, log_loss,
                             confusion_matrix)

warnings.filterwarnings("ignore")
SEED = 42
CLASSES = ["Low", "Medium", "High"]
MODE = "Operation_Mode"
RAW_NUM = ["Temperature_C", "Vibration_Hz", "Power_Consumption_kW", "Network_Latency_ms", "Packet_Loss_%",
           "Quality_Control_Defect_Rate_%", "Production_Speed_units_per_hr", "Predictive_Maintenance_Score", "Error_Rate_%"]
RAW = RAW_NUM + [MODE]
ENGN = ["EnergyEfficiency", "ErrorToOutput", "DefectToOutput", "NetworkReliability", "SensorDeviation"]
FULL_NUM = RAW_NUM + ENGN
SENS = ["Temperature_C", "Vibration_Hz", "Power_Consumption_kW", "Predictive_Maintenance_Score", "SensorDeviation"]
NET = ["Network_Latency_ms", "Packet_Loss_%", "NetworkReliability"]
PROD = ["Production_Speed_units_per_hr", "Error_Rate_%", "Quality_Control_Defect_Rate_%",
        "EnergyEfficiency", "ErrorToOutput", "DefectToOutput"]
VARIANTS = {"All features": (FULL_NUM, [MODE]),
            "Sensors + network + mode (no production or quality data)": (SENS + NET, [MODE]),
            "Network only": (NET, []), "Sensors only": (SENS, []),
            "Production + quality only": (PROD, [])}
GROUPS = {"Production output (speed, error rate)": ["Production_Speed_units_per_hr", "Error_Rate_%"],
          "Quality (defect rate)": ["Quality_Control_Defect_Rate_%"],
          "Sensors (temperature, vibration, power, maintenance)": ["Temperature_C", "Vibration_Hz", "Power_Consumption_kW", "Predictive_Maintenance_Score"],
          "Network (latency, packet loss)": ["Network_Latency_ms", "Packet_Loss_%"],
          "Operation mode": [MODE]}


def engineer(X):
    X = X.copy()
    sp = X["Production_Speed_units_per_hr"]
    X["EnergyEfficiency"] = sp / X["Power_Consumption_kW"]                       # units per kW
    X["ErrorToOutput"] = X["Error_Rate_%"] * 100 / sp                            # error % per 100 units/hr
    X["DefectToOutput"] = X["Quality_Control_Defect_Rate_%"] * 100 / sp
    X["NetworkReliability"] = 100 * (1 - 0.5 * X["Network_Latency_ms"] / 50 - 0.5 * X["Packet_Loss_%"] / 5).clip(0, 1)
    X["SensorDeviation"] = ((X["Temperature_C"] - 60).abs() / 30 + (X["Vibration_Hz"] - 2.55).abs() / 2.45 +
                            (X["Power_Consumption_kW"] - 5.75).abs() / 4.25) / 3      # 0 = stable, 1 = extreme
    return X


def select_raw(X):
    return X[RAW_NUM]


def make_pipe(model, num, cat):
    parts = [("num", StandardScaler(), num)]
    if cat:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat))
    return Pipeline([("fe", FunctionTransformer(engineer, validate=False)),
                     ("pre", ColumnTransformer(parts)), ("m", model)])


def zoo():
    return {"Logistic Regression": LogisticRegression(max_iter=3000, class_weight="balanced"),
            "Decision Tree (depth 4)": None,
            "Random Forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=2, class_weight="balanced_subsample",
                                                    n_jobs=-1, random_state=SEED),
            "Gradient Boosting": HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, class_weight="balanced",
                                                                random_state=SEED)}


def tree_pipe():
    return Pipeline([("fe", FunctionTransformer(select_raw, validate=False)),
                     ("m", DecisionTreeClassifier(max_depth=4, random_state=SEED))])


def build_pipe(name, num=None, cat=None):
    if name == "Decision Tree (depth 4)":
        return tree_pipe()
    return make_pipe(zoo()[name], num or FULL_NUM, [MODE] if cat is None else cat)


def load(csv):
    d = pd.read_csv(csv)
    d["Timestamp_dt"] = pd.to_datetime(d["Date"] + " " + d["Timestamp"], format="%d-%m-%Y %H:%M:%S")
    d = d.sort_values("Timestamp_dt", kind="stable").reset_index(drop=True)
    d.insert(0, "Record", np.arange(len(d)))
    return d


def rule_label(speed, err):
    return np.where((speed > 400) & (err <= 2), "High", np.where((speed > 200) & (err <= 5), "Medium", "Low"))


def tree_reasons(tree, feats, row):
    """Human-readable decision path of the rule tree for one record (1-row DataFrame of RAW_NUM)."""
    t = tree.tree_
    out = []
    for n in tree.decision_path(row).indices:
        if t.children_left[n] == t.children_right[n]:
            continue
        f, thr = feats[t.feature[n]], t.threshold[n]
        v = float(row[f].iloc[0])
        out.append(f"{f} = {v:.2f} " + ("<=" if v <= thr else ">") + f" {thr:.2f}")
    return out


def explain_one(model, X1, ref, cols, cls):
    """Occlusion: change in probability of class `cls` when one input is replaced by its typical value."""
    base = model.predict_proba(X1)[0, list(model.classes_).index(cls)]
    rows = []
    for c in cols:
        Xm = X1.copy(); Xm[c] = ref[c]
        rows.append((c, base - model.predict_proba(Xm)[0, list(model.classes_).index(cls)]))
    return base, pd.Series(dict(rows))


def reference_row(X):
    return {c: (X[c].mode().iloc[0] if c == MODE else X[c].median()) for c in X.columns}


def metr(y, p, proba=None, classes=None):
    r = dict(Accuracy=accuracy_score(y, p), Precision_macro=precision_score(y, p, average="macro"),
             Recall_macro=recall_score(y, p, average="macro"), F1_macro=f1_score(y, p, average="macro"))
    f1c = f1_score(y, p, average=None, labels=CLASSES)
    r.update({f"F1_{c}": v for c, v in zip(CLASSES, f1c)})
    if proba is not None:
        r["LogLoss"] = log_loss(y, proba, labels=classes)
    return r


def savefig(out, name):
    plt.tight_layout(); plt.savefig(out / "figures" / name, dpi=150); plt.close()


def main(csv, out="."):
    out = Path(out); (out / "figures").mkdir(exist_ok=True)
    d = load(csv)
    X, y = d[RAW], d["Efficiency_Status"]
    cut = int(len(d) * 0.8)
    Xtr, Xte, ytr, yte = X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]
    tss = TimeSeriesSplit(5)
    rows, fitted, summ = [], {}, {}
    summ["split"] = {"train_rows": cut, "test_rows": len(d) - cut, "train_end": str(d.Timestamp_dt.iloc[cut - 1]),
                     "test_start": str(d.Timestamp_dt.iloc[cut])}
    summ["rule_agreement"] = float((rule_label(d["Production_Speed_units_per_hr"], d["Error_Rate_%"]) == y).mean())
    print("Rule agreement:", summ["rule_agreement"])
    for name in zoo():
        pipe = build_pipe(name).fit(Xtr, ytr)
        p = pipe.predict(Xte); proba = pipe.predict_proba(Xte)
        cv = cross_validate(build_pipe(name), X, y, cv=tss, scoring=["accuracy", "f1_macro"], n_jobs=1)
        r = dict(Model=name, **metr(yte, p, proba, list(pipe.classes_)),
                 CV_F1_mean=cv["test_f1_macro"].mean(), CV_F1_std=cv["test_f1_macro"].std(),
                 CV_Acc_mean=cv["test_accuracy"].mean(), Mean_confidence=float(proba.max(1).mean()))
        rows.append(r); fitted[name] = pipe
        print(name, {k: round(v, 4) for k, v in r.items() if k != "Model"})
    metrics = pd.DataFrame(rows)
    metrics.insert(1, "Interpretability", ["High (coefficients)", "Very high (readable rules)", "Medium", "Medium-low"])

    # ---- what carries the signal? variants and grouped permutation
    vrows = []
    base_acc = float((yte == yte.mode().iloc[0]).mean())
    for vname, (num, cat) in VARIANTS.items():
        pipe = make_pipe(zoo()["Gradient Boosting"], num, cat).fit(Xtr, ytr)
        p = pipe.predict(Xte)
        vrows.append(dict(Features=vname, Accuracy=accuracy_score(yte, p), F1_macro=f1_score(yte, p, average="macro"),
                          Majority_baseline_accuracy=base_acc))
    variants = pd.DataFrame(vrows); print(variants.round(4).to_string(index=False))
    gb = fitted["Gradient Boosting"]; rng = np.random.default_rng(SEED)
    base_f1 = f1_score(yte, gb.predict(Xte), average="macro")
    gi, fi = [], []
    for g, cols in GROUPS.items():
        drops = []
        for _ in range(5):
            Xp = Xte.copy(); perm = rng.permutation(len(Xte))
            Xp[cols] = Xte[cols].values[perm]
            drops.append(base_f1 - f1_score(yte, gb.predict(Xp), average="macro"))
        gi.append(dict(Group=g, F1_drop=float(np.mean(drops))))
    for c in RAW:
        drops = []
        for _ in range(5):
            Xp = Xte.copy(); Xp[c] = Xte[c].values[rng.permutation(len(Xte))]
            drops.append(base_f1 - f1_score(yte, gb.predict(Xp), average="macro"))
        fi.append(dict(Feature=c, F1_drop=float(np.mean(drops))))
    group_imp = pd.DataFrame(gi).sort_values("F1_drop", ascending=False)
    imp = pd.DataFrame(fi).sort_values("F1_drop", ascending=False)

    # ---- final models on all data
    final = build_pipe("Gradient Boosting").fit(X, y)
    rule = tree_pipe().fit(X, y)
    proba = final.predict_proba(X)
    pred = final.classes_[proba.argmax(1)]
    preds = pd.DataFrame({"Record": d.Record, "pred": pred, "confidence": proba.max(1).round(4)})
    for i, c in enumerate(final.classes_):
        preds[f"p_{c}"] = proba[:, i].round(4)
    preds.to_csv(out / "predictions.csv", index=False)
    joblib.dump({"final": final, "rule": rule, "ref": reference_row(X), "raw": RAW, "feats": RAW_NUM,
                 "ranges": {c: [float(d[c].min()), float(d[c].max()), float(d[c].median())] for c in RAW_NUM}}, out / "models.joblib")
    metrics.round(4).to_csv(out / "metrics.csv", index=False)
    variants.round(4).to_csv(out / "variant_metrics.csv", index=False)
    imp.round(5).to_csv(out / "importance.csv", index=False); group_imp.round(5).to_csv(out / "group_importance.csv", index=False)

    # ---- summary + figures
    E = engineer(X)
    summ["rows"], summ["machines"], summ["start"], summ["end"] = len(d), int(d.Machine_ID.nunique()), str(d.Timestamp_dt.min()), str(d.Timestamp_dt.max())
    summ["class_share"] = y.value_counts(normalize=True).round(4).to_dict(); summ["class_counts"] = y.value_counts().to_dict()
    ymap = y.map({"Low": 0, "Medium": 1, "High": 2})
    summ["corr_with_class"] = pd.concat([X[RAW_NUM], E[ENGN]], axis=1).corrwith(ymap).round(3).sort_values().to_dict()
    summ["mean_by_class"] = d.groupby("Efficiency_Status")[["Production_Speed_units_per_hr", "Error_Rate_%", "Quality_Control_Defect_Rate_%", "Network_Latency_ms", "Temperature_C"]].mean().round(2).to_dict()
    summ["mode_share"] = pd.crosstab(d[MODE], y, normalize="index").round(3).to_dict("index")
    nq = pd.qcut(E["NetworkReliability"], 3, labels=["Poor", "Fair", "Good"])
    summ["network_quality_share"] = pd.crosstab(nq, y, normalize="index").round(3).to_dict("index")
    mach = pd.crosstab(d.Machine_ID, y, normalize="index")
    summ["machine_low_share"] = {"min": float(mach.Low.min()), "max": float(mach.Low.max()), "best_machine": int(mach.Low.idxmin()), "worst_machine": int(mach.Low.idxmax()),
                                 "high_max": float(mach.High.max()), "high_best_machine": int(mach.High.idxmax())}
    daily = pd.crosstab(d.Timestamp_dt.dt.date, y, normalize="index")
    summ["daily_low_share"] = {"min": float(daily.Low.min()), "max": float(daily.Low.max())}
    summ["confusion_gb"] = confusion_matrix(yte, gb.predict(Xte), labels=CLASSES).tolist()
    summ["group_importance"] = group_imp.round(4).to_dict("records"); summ["top_importance"] = imp.head(5).round(4).to_dict("records")
    summ["variants"] = variants.round(4).to_dict("records"); summ["metrics"] = metrics.round(4).to_dict("records")
    summ["tree_rules"] = None
    from sklearn.tree import export_text
    summ["tree_rules"] = export_text(rule.named_steps["m"], feature_names=RAW_NUM, max_depth=4)
    summ["tree_train_acc"] = float(rule.score(X, y)); summ["out_of_order_rows"] = int((d.Timestamp_dt.diff() < pd.Timedelta(0)).sum())
    json.dump(summ, open(out / "summary.json", "w"), indent=1, default=str)

    y.value_counts().reindex(CLASSES).plot.bar(figsize=(5, 4), title="Efficiency class distribution"); savefig(out, "01_class_distribution.png")
    s = d.sample(8000, random_state=1)
    plt.figure(figsize=(7, 5))
    for c, col in zip(CLASSES, ["#d64545", "#f2a93b", "#2e9e6b"]):
        q = s[s.Efficiency_Status == c]; plt.scatter(q["Production_Speed_units_per_hr"], q["Error_Rate_%"], s=5, alpha=.6, c=col, label=c)
    plt.xlabel("Production speed (units/hr)"); plt.ylabel("Error rate (%)"); plt.legend(markerscale=3); plt.title("Efficiency class by speed and error rate"); savefig(out, "02_speed_error_scatter.png")
    c = pd.concat([X[RAW_NUM], ymap.rename("Efficiency (0-2)")], axis=1).corr()
    plt.figure(figsize=(8, 6.5)); plt.imshow(c, cmap="coolwarm", vmin=-1, vmax=1); plt.colorbar()
    plt.xticks(range(len(c)), c.columns, rotation=70, ha="right", fontsize=7); plt.yticks(range(len(c)), c.columns, fontsize=7); plt.title("Correlation matrix"); savefig(out, "03_correlation.png")
    cm = np.array(summ["confusion_gb"]); plt.figure(figsize=(4.8, 4)); plt.imshow(cm, cmap="Blues"); plt.colorbar()
    for (i, j), v in np.ndenumerate(cm): plt.text(j, i, v, ha="center", va="center", fontsize=8)
    plt.xticks(range(3), CLASSES); plt.yticks(range(3), CLASSES); plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Confusion matrix: Gradient Boosting (test)"); savefig(out, "04_confusion.png")
    metrics.set_index("Model")[["Accuracy", "F1_macro"]].plot.bar(figsize=(7, 4), title="Model comparison (chronological test window)"); plt.ylim(0, 1.05); savefig(out, "05_model_comparison.png")
    group_imp[::-1].plot.barh(x="Group", y="F1_drop", legend=False, figsize=(8, 3.8), title="Impact of each feature group (drop in macro-F1 when shuffled)"); savefig(out, "06_group_importance.png")
    pd.crosstab(d[MODE], y, normalize="index")[CLASSES].mul(100).plot.bar(stacked=True, figsize=(6, 4), title="Efficiency by operation mode (%)", color=["#d64545", "#f2a93b", "#2e9e6b"]); savefig(out, "07_mode_efficiency.png")
    daily[CLASSES].mul(100).plot(figsize=(9, 4), title="Daily efficiency class share (%)", color=["#d64545", "#f2a93b", "#2e9e6b"]); savefig(out, "08_daily_trend.png")
    print(json.dumps({k: summ[k] for k in ("rule_agreement", "class_share", "corr_with_class", "network_quality_share", "group_importance", "tree_train_acc")}, indent=1))
    print(summ["tree_rules"])


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "Thales_Group_Manufacturing.csv")
