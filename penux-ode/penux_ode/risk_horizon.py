"""Deterioration risk at a chosen horizon (default 3 h) from every model's forecast trajectory. Research use only.

Deterioration is defined from what this cohort records hourly:
  primary    any observed MAP < 65 mmHg in (t, t+H]
  composite  any observed MAP < 65 mmHg or SpO2 < 90% in (t, t+H]
A time point is scored only if the patient is not deteriorated now (last MAP at t or t-1 >= 65; for the
composite also no SpO2 < 90 at t or t-1) and at least one relevant value is observed in (t, t+H].
Organ-failure labels are not available in this cohort, so this is physiological deterioration, not organ failure.

Each model's out-of-fold forecast is turned into a probability by one shared logistic layer (forecast minimum
MAP and SpO2 within H, last values, 24-h mean MAP, hours since the last MAP), fitted on the other four folds only.
"""
from __future__ import annotations
import argparse, json, os
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import GroupKFold
from .data import VARS
from .windows import TARGETS
from .alert import episodes, apply_policy
from .metrics import boot, NAMES

MAP_I, SPO2_I = VARS.index("MAP"), VARS.index("SpO2")
NAMES = {**NAMES, "fnode": "Fractional latent neural ODE", "fmech": "Fractional mechanistic ODE",
         "fpde": "Time-fractional latent PDE", "locf": "No dynamics (last value)"}


def labels(X, hours, rows, H, composite):
    n = len(rows); y = np.zeros(n); elig = np.zeros(n, bool)
    for k, (i, t) in enumerate(rows):
        T = int(hours[i]); m_now = X[i, max(0, t - 1): t + 1, MAP_I]; m_now = m_now[np.isfinite(m_now)]
        if not len(m_now) or (m_now < 65).any():
            continue
        fm = X[i, t + 1: min(T, t + 1 + H), MAP_I]
        bad = (fm[np.isfinite(fm)] < 65).any(); obs = np.isfinite(fm).any()
        if composite:
            s_now = X[i, max(0, t - 1): t + 1, SPO2_I]
            if (s_now[np.isfinite(s_now)] < 90).any():
                continue
            fs = X[i, t + 1: min(T, t + 1 + H), SPO2_I]
            bad = bad or (fs[np.isfinite(fs)] < 90).any(); obs = obs or np.isfinite(fs).any()
        if obs:
            elig[k] = True; y[k] = float(bad)
    return y, elig


def static_feats(X, rows):
    f = np.zeros((len(rows), 4))
    for k, (i, t) in enumerate(rows):
        m = X[i, max(0, t - 23): t + 1, MAP_I]; s = X[i, max(0, t - 23): t + 1, SPO2_I]
        om = np.where(np.isfinite(m))[0]; os_ = np.where(np.isfinite(s))[0]
        f[k] = [m[om[-1]] if len(om) else 80.0, np.nanmean(m) if len(om) else 80.0,
                (len(m) - 1 - om[-1]) if len(om) else 24.0, s[os_[-1]] if len(os_) else 97.0]
    return f


def run(cohort, res, out, H=3, models=None, refractory=None):
    X = np.load(cohort + "_X.npy"); meta = pd.read_csv(cohort + "_meta.csv"); hours = meta.hours.values
    O = dict(np.load(os.path.join(res, "oof.npz"))); rows, groups = O["rows"], O["groups"]
    models = models or [m[3:] for m in O if m.startswith("fc_") and m != "fc_fdeint"]
    models = ["locf"] + [m for m in models if m != "locf"]
    refractory = H // 2 if refractory is None else refractory
    folds = np.zeros(len(rows), int)
    for f, (_, te) in enumerate(GroupKFold(n_splits=5).split(rows, groups=groups)):
        folds[te] = f
    S = static_feats(X, rows)
    eps = episodes(X, hours, min_hours=2); pos = {tuple(r): k for k, r in enumerate(rows)}
    pdays = meta.hours.sum() / 24.0
    table, probs = [], {}
    for comp in (False, True):
        y, elig = labels(X, hours, rows, H, comp)
        for m in models:
            fc = O[f"fc_{m}"]
            F = np.column_stack([np.nanmin(fc[:, :H, TARGETS.index("MAP")], 1), np.nanmin(fc[:, :H, TARGETS.index("SpO2")], 1), S])
            F = np.nan_to_num(F, nan=0.0)
            p = np.full(len(rows), np.nan)
            for f in range(5):
                tr = (folds != f) & elig; te = folds == f
                p[te] = LogisticRegression(max_iter=3000).fit(F[tr], y[tr]).predict_proba(F[te])[:, 1]
            ye, pe, ge = y[elig], p[elig], groups[elig]
            row = {"horizon_h": H, "outcome": "MAP<65 or SpO2<90" if comp else "MAP<65", "model": m,
                   "n_eligible": int(elig.sum()), "prevalence": float(ye.mean()),
                   "auroc": float(roc_auc_score(ye, pe)), "auroc_ci": boot(ge, lambda ii: roc_auc_score(ye[ii], pe[ii])).tolist(),
                   "auprc": float(average_precision_score(ye, pe)), "brier": float(np.mean((pe - ye) ** 2))}
            probs.setdefault(comp, {})[m] = p
            if m != "locf" and "locf" in probs.get(comp, {}):
                q = probs[comp]["locf"][elig]
                row["dauroc_vs_no_dynamics"] = row["auroc"] - float(roc_auc_score(ye, q))
                row["dauroc_vs_no_dynamics_ci"] = boot(ge, lambda ii: roc_auc_score(ye[ii], pe[ii]) - roc_auc_score(ye[ii], q[ii])).tolist()
            if not comp:
                # alerts at 70% sensitivity, thresholds from the other folds, refractory H/2 h
                thr = np.zeros(len(rows))
                for f in range(5):
                    o = (folds != f) & elig & (y == 1); thr[folds == f] = np.quantile(p[o], 0.3)
                pa = np.where(elig, p, np.nan); alert = np.zeros(len(rows), bool)
                for f in range(5):
                    kk = folds == f; alert[kk] = apply_policy(rows[kk], pa[kk], thr[kk][0], refractory)
                caught, leads = 0, []
                for i, e in eps:
                    hits = [e - t for t in range(max(0, e - H), e) if (i, t) in pos and alert[pos[(i, t)]]]
                    if hits:
                        caught += 1; leads.append(max(hits))
                rng = np.random.default_rng(0); rnd = []
                for _ in range(20):
                    ra = np.zeros(len(rows), bool)
                    for i in np.unique(rows[:, 0]):
                        cand = np.where((rows[:, 0] == i) & elig)[0]; na = int(alert[rows[:, 0] == i].sum())
                        if na and len(cand):
                            ra[rng.choice(cand, min(na, len(cand)), replace=False)] = True
                    rnd.append(sum(any((i, t) in pos and ra[pos[(i, t)]] for t in range(max(0, e - H), e)) for i, e in eps) / len(eps))
                row.update({"alerts_per_patient_day": float(alert.sum() / pdays), "alert_ppv": float((alert & (y == 1) & elig).sum() / max(1, alert.sum())),
                            "episodes": len(eps), "episode_sensitivity": caught / len(eps), "chance_episode_sensitivity": float(np.mean(rnd)),
                            "median_lead_h": float(np.median(leads)) if leads else None})
            table.append(row)
    df = pd.DataFrame(table); df.to_csv(os.path.join(out, f"table_risk_{H}h.csv"), index=False)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cohort", required=True); ap.add_argument("--res", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--horizon", type=int, default=3)
    a = ap.parse_args()
    df = run(a.cohort, a.res, a.out, a.horizon)
    cols = ["outcome", "model", "n_eligible", "prevalence", "auroc", "auroc_ci", "alerts_per_patient_day", "alert_ppv", "episode_sensitivity", "chance_episode_sensitivity", "median_lead_h"]
    print(df[[c for c in cols if c in df]].round(3).to_string(index=False))
