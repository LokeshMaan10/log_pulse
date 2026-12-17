"""Supervised window classifier, kept separate from the label-free detectors (D1-D3 are unchanged).

Target: the hourly window has >= 1 alert line. Labels are used ONLY to build that target and to evaluate; no
ground-truth column is ever a feature. This is detection of what is already in the window, not prediction.

Chronological: fit = first 75% of the TRAIN timeline, validation = last 25% of TRAIN, TEST reported once.
Every transform (log1p, constant-column drop, scaling, imbalance handling) is fitted on the fit part only.
"""
import argparse
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.detect.anomalies import intervals, merge_windows  # noqa: E402
from src.detect.common import Paths, read_json, write_json  # noqa: E402
from src.detect.evaluate import load_episodes, match_matrix, score  # noqa: E402

FIT_FRAC = 0.75
NUMERIC = ["log_count", "error_count", "distinct_templates", "new_templates", "restart_ct", "timeout_ct",
           "n_hosts_active", "n_hosts_error", "max_surprise", "z_log_count", "z_error_count",
           "z_distinct_templates", "z_n_hosts_error", "log_count_med", "error_count_med",
           "distinct_templates_med", "n_hosts_error_med"]
STRATEGIES = ("none", "class_weight", "undersample")
UNDERSAMPLE_RATIO = 1           # normal windows kept per alert window, in the fit part only


def transform(w, cols):
    """The model's input transform: sign-preserving log1p of the named columns."""
    x = w[cols].to_numpy(dtype=float)
    return np.sign(x) * np.log1p(np.abs(x))


def save_models(dev=False):
    """Refit the chosen model per scope (same chronological protocol and choice as run()) and joblib-dump it for serving.
    Labels build the training target only."""
    import joblib
    from src.common import config
    p = Paths(dev)
    meta, report = read_json(p.meta), read_json(p.out / "supervised_report.json")
    split, t0 = pd.Timestamp(meta["split"]), pd.Timestamp(meta["start"])
    cut = (t0 + (split - t0) * FIT_FRAC).floor("h")
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for kind, path in (("all", p.feat_all), ("midplane", p.feat_mid)):
        w, y = load_windows(p, path, kind)
        fit = (w["hour"] < cut).to_numpy()
        x, cols = matrix(w, fit, True)
        info = report["models"][kind]
        model = train_one(info["chosen_model"], info["chosen_imbalance"], x, y, np.flatnonzero(fit), np.random.default_rng(0))
        val = ((w["hour"] >= cut) & (w["hour"] < split)).to_numpy()
        imp = permutation_importance(model, x[val][-3000:], y[val][-3000:], scoring="average_precision", n_repeats=2, random_state=0)
        train = x[(w["hour"] < split).to_numpy()]
        background = train[np.random.default_rng(0).choice(len(train), min(200, len(train)), replace=False)]
        joblib.dump({"model": model, "cols": cols, "threshold": info["threshold"], "train_median": np.median(train, axis=0),
                     "importance": np.maximum(imp.importances_mean, 0), "background": background,
                     "name": info["chosen_model"]}, config.MODELS_DIR / f"gb_{kind}.joblib")
        print(f"saved gb_{kind}: {info['chosen_model']}, {len(cols)} features")


def make_model(name, weight):
    if name == "logistic_regression":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight=weight))
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=150, min_samples_leaf=2, class_weight=weight, random_state=0, n_jobs=-1)
    return HistGradientBoostingClassifier(max_iter=150, learning_rate=0.1, class_weight=weight, early_stopping=False,
                                          random_state=0)


MODELS = ("logistic_regression", "random_forest", "hist_gradient_boosting")


def load_windows(p: Paths, path, kind):
    w = pd.read_parquet(path)
    # ground truth, used only to make the target
    al = duckdb.connect().execute(f"""
        SELECT DISTINCT date_trunc('hour', e.ts) AS h, n.midplane AS mp
        FROM '{p.events.as_posix()}' e LEFT JOIN '{p.nodes.as_posix()}' n ON e.host = n.host
        WHERE e.is_anomalous""").df()
    if kind == "all":
        pos = pd.MultiIndex.from_arrays([["ALL"] * len(al), al["h"].astype(w["hour"].dtype)])
    else:
        al = al.dropna(subset=["mp"])
        pos = pd.MultiIndex.from_arrays([al["mp"], al["h"].astype(w["hour"].dtype)])
    y = pd.MultiIndex.from_frame(w[["scope", "hour"]]).isin(pos).astype(int)
    return w, y


def matrix(w, fit, use_templates):
    cols = NUMERIC + ([c for c in w.columns if c.startswith("t_")] if use_templates else [])
    x = w[cols].to_numpy(dtype=float)
    x = np.sign(x) * np.log1p(np.abs(x))        # log1p on counts, sign kept for the z-scores
    keep = x[fit].std(axis=0) > 0               # constant columns are judged on the fit part only
    return x[:, keep], [c for c, k in zip(cols, keep) if k]


def train_one(name, strategy, x, y, fit_idx, rng):
    idx = fit_idx
    if strategy == "undersample":
        pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
        neg = rng.choice(neg, min(len(neg), UNDERSAMPLE_RATIO * len(pos)), replace=False)
        idx = np.sort(np.concatenate([pos, neg]))
    m = make_model(name, "balanced" if strategy == "class_weight" else None)
    m.fit(x[idx], y[idx])
    return m


def best_threshold(y, prob):
    """Threshold with the best F1 on validation."""
    pr, rc, th = precision_recall_curve(y, prob)
    f1 = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12)
    return float(th[int(np.argmax(f1))])


def window_metrics(y, pred, prob=None):
    tp = int((pred & (y == 1)).sum())
    pr = tp / max(int(pred.sum()), 1)
    rc = tp / max(int((y == 1).sum()), 1)
    return {"window_precision": round(pr, 3), "window_recall": round(rc, 3),
            "window_f1": round(2 * pr * rc / max(pr + rc, 1e-12), 3),
            "pr_auc": None if prob is None else round(float(average_precision_score(y, prob)), 3)}


def to_intervals(w, pred):
    x = pd.DataFrame({"scope": w["scope"], "hour": w["hour"], "d1_fired": pred, "benign": False})
    return intervals(merge_windows(x, use=("d1",)))


def run(dev=False):
    p = Paths(dev)
    meta = read_json(p.meta)
    split = pd.Timestamp(meta["split"])
    t0 = pd.Timestamp(meta["start"])
    cut = (t0 + (split - t0) * FIT_FRAC).floor("h")
    eps = load_episodes(p, meta)
    det = pd.read_parquet(p.det)
    active = det.loc[(det["scope"] == "ALL") & (det["hour"] >= split), "hour"].tolist()

    balance, selection, preds, info = [], [], {}, {}
    for kind, path in (("all", p.feat_all), ("midplane", p.feat_mid)):
        w, y = load_windows(p, path, kind)
        fit = (w["hour"] < cut).to_numpy()
        val = ((w["hour"] >= cut) & (w["hour"] < split)).to_numpy()
        test = (w["hour"] >= split).to_numpy()
        for part, m in (("fit", fit), ("validation", val), ("test", test)):
            balance.append({"scope": kind, "part": part, "windows": int(m.sum()), "alert_windows": int(y[m].sum()),
                            "alert_share": round(float(y[m].mean()), 4)})
        x, cols = matrix(w, fit, True)
        fit_idx, rng = np.flatnonzero(fit), np.random.default_rng(0)
        best = None
        for name in MODELS:
            for strategy in STRATEGIES:
                model = train_one(name, strategy, x, y, fit_idx, rng)
                prob = model.predict_proba(x[val])[:, 1]
                thr = best_threshold(y[val], prob)
                row = {"scope": kind, "model": name, "imbalance": strategy, "val_pr_auc": round(float(
                    average_precision_score(y[val], prob)), 4), "threshold": round(thr, 4),
                    **{k.replace("window_", "val_"): v for k, v in window_metrics(y[val], prob >= thr).items() if k != "pr_auc"}}
                selection.append(row)
                if best is None or row["val_pr_auc"] > best[0]["val_pr_auc"]:
                    best = (row, model, thr)
        row, model, thr = best
        prob = model.predict_proba(x)[:, 1]
        preds[kind] = (w, y, prob, prob >= thr, test)

        imp = permutation_importance(model, x[val], y[val], scoring="average_precision", n_repeats=3, random_state=0)
        order = np.argsort(imp.importances_mean)[::-1][:10]
        tm = pd.read_parquet(p.templates, columns=["template_id", "template"]).set_index("template_id")["template"]
        tops = [{"feature": cols[i], "pr_auc_drop": round(float(imp.importances_mean[i]), 4),
                 "template": str(tm.get(int(cols[i][2:]), "other templates"))[:90] if cols[i].startswith("t_") and cols[i][2:].isdigit() else ""}
                for i in order]

        # ablation: same model and imbalance handling, without the template-count columns
        xa, cols_a = matrix(w, fit, False)
        ma = train_one(row["model"], row["imbalance"], xa, y, fit_idx, np.random.default_rng(0))
        pa = ma.predict_proba(xa)[:, 1]
        ta = best_threshold(y[val], pa[val])
        preds[f"{kind}_noT"] = (w, y, pa, pa >= ta, test)
        info[kind] = {"chosen_model": row["model"], "chosen_imbalance": row["imbalance"], "threshold": row["threshold"],
                      "val_pr_auc": row["val_pr_auc"], "n_features": len(cols), "n_features_ablation": len(cols_a),
                      "test_base_rate": round(float(y[test].mean()), 4), "top_features": tops}

    # TEST, reported once
    def ml_intervals(suffix, scopes):
        return pd.concat([to_intervals(preds[k + suffix][0], preds[k + suffix][3]) for k in scopes], ignore_index=True)

    ml = {"ML supervised (system-wide)": ("", ["all"]),
          "ML supervised (system-wide + midplane)": ("", ["all", "midplane"]),
          "ML ablation: no template counts (system-wide)": ("_noT", ["all"]),
          "ML ablation: no template counts (+ midplane)": ("_noT", ["all", "midplane"])}
    existing = pd.read_csv(p.out / "eval_bgl.csv")
    keep = ["method", "alerts", "flagged_hour_share", "episode_recall", "recall_ge100", "precision",
            "false_alarms_per_active_day", "median_delay_min"]
    base_names = ["LogPulse (D1+D2+D3)", "LogPulse, ALL scope only", "B1: any FATAL/FAILURE in hour", "B2: volume z > 3"]
    rows = existing[existing["method"].isin(base_names)][keep].to_dict("records")

    # window-level scores of the rule methods on the same system-wide TEST windows
    wa, ya, _, _, test_a = preds["all"]
    rule_ivs = {"LogPulse, ALL scope only": det[(det["scope"] == "ALL") & ~det["benign"]
                                                & (det["d1_fired"] | det["d2_fired"] | det["d3_fired"])]["hour"],
                "B1: any FATAL/FAILURE in hour": duckdb.connect().execute(
                    f"SELECT DISTINCT date_trunc('hour', ts) AS h FROM '{p.events.as_posix()}' "
                    "WHERE level IN ('FATAL','FAILURE')").df()["h"],
                "B2: volume z > 3": wa.loc[wa["z_log_count"] > 3, "hour"]}
    for r in rows:
        if r["method"] in rule_ivs:
            pred = wa["hour"].isin(rule_ivs[r["method"]].astype(wa["hour"].dtype)).to_numpy()
            r.update(window_metrics(ya[test_a], pred[test_a]))
    for name, (suffix, scopes) in ml.items():
        r = score(name, ml_intervals(suffix, scopes), eps, split, active)
        r = {k: r[k] for k in keep}
        if scopes == ["all"]:
            w, y, prob, pred, test = preds["all" + suffix]
            r.update(window_metrics(y[test], pred[test], prob[test]))
        rows.append(r)
    pd.DataFrame(rows).to_csv(p.out / "supervised_eval.csv", index=False)

    for kind in ("all", "midplane"):
        for suffix, key in (("", "test_windows"), ("_noT", "test_windows_no_template_counts")):
            w, y, prob, pred, test = preds[kind + suffix]
            info[kind][key] = window_metrics(y[test], pred[test], prob[test])

    # TEST episodes whose alert templates never appeared in any TRAIN alert line (ground truth, evaluation only)
    al = duckdb.connect().execute(
        f"SELECT ts, template_id FROM '{p.events.as_posix()}' WHERE is_anomalous ORDER BY ts").df()
    seen = set(al.loc[al["ts"] < split, "template_id"])
    al["ts"] = al["ts"].astype("datetime64[us]")
    m = pd.merge_asof(al, eps[["start", "episode_id"]].assign(start=eps["start"].astype("datetime64[us]")),
                      left_on="ts", right_on="start")
    templates = m.dropna(subset=["episode_id"]).groupby("episode_id")["template_id"].agg(set)
    test_eps = eps[eps["start"] >= split]
    novel = test_eps[[not (templates.get(i, set()) & seen) for i in test_eps["episode_id"]]].reset_index(drop=True)
    unseen = {"episodes": int(len(novel)), "of_test_episodes": int(len(test_eps))}
    rule_all = intervals(merge_windows(det))
    methods = {n: ml_intervals(s, sc) for n, (s, sc) in ml.items()}
    methods["LogPulse (D1+D2+D3)"] = rule_all[~rule_all["benign"]]
    methods["LogPulse, ALL scope only"] = rule_all[~rule_all["benign"] & (rule_all["scope"] == "ALL")]
    for name, iv in methods.items():
        iv = iv[iv["start"] >= split].reset_index(drop=True)
        unseen[name] = round(float(match_matrix(iv, novel, pd.Timedelta(0)).any(axis=0).mean()), 3) if len(novel) else None

    pd.DataFrame(selection).to_csv(p.out / "supervised_selection.csv", index=False)
    write_json(p.out / "supervised_report.json", {
        "target": "hourly window has >= 1 alert line", "split": {"fit_before": str(cut), "validation_before": str(split)},
        "class_balance": balance, "models": info, "unseen_template_recall": unseen,
        "undersample_ratio_normal_per_alert": UNDERSAMPLE_RATIO, "smote": "not tried",
        "note": ("Detection, not prediction. Alert templates map almost one-to-one to labels in BGL, so template-count "
                 "features can score high for a trivial reason: read the ablation and unseen-template rows.")})

    print(pd.DataFrame(balance).to_string(index=False))
    s = pd.DataFrame(selection)
    print(s[["scope", "model", "imbalance", "val_pr_auc", "val_precision", "val_recall", "val_f1"]].to_string(index=False))
    for kind, i in info.items():
        print(f"\n{kind}: chose {i['chosen_model']} + {i['chosen_imbalance']}; TEST base rate {i['test_base_rate']:.1%}")
        print("  TEST", i["test_windows"], "\n  TEST without template counts", i["test_windows_no_template_counts"])
        print("  top features:", ", ".join(f"{t['feature']}({t['pr_auc_drop']})" for t in i["top_features"][:6]))
    print()
    print(pd.DataFrame(rows).to_string(index=False))
    print("unseen-template TEST episodes:", unseen)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    run(ap.parse_args().dev)
