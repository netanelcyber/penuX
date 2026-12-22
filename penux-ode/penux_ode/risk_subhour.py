"""Deterioration risk at sub-hour and fractional-hour horizons (30, 45, 90 min) using raw chart times.

The model inputs stay hourly. Only the label uses the raw MAP timestamps: a prediction made at the end of hour t
(time t+1 h after ICU admission) is positive if any MAP < 65 mmHg is charted in (t+1, t+1+H]. It is scored only if the
current hourly MAP is >= 65 and at least one MAP is charted inside the window. Median MAP charting interval in these
data is 60 minutes, so short windows are scored mainly at moments of frequent charting: those results come from a
selected, sicker subset and are reported with their counts. Research use only.
"""
from __future__ import annotations
import argparse, os
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from .data import load_source, CHART_ITEMS, RANGES, VARS
from .windows import TARGETS
from .risk_horizon import static_feats
from .metrics import boot

MAP_I = VARS.index("MAP")


def raw_map_hours(meta, sources):
    """dict stay index -> sorted array of (hours since ICU admission, MAP) from raw charting."""
    out = {}
    for root, version in sources:
        icu, ch, *_ = load_source(root, version)
        icu["intime"] = pd.to_datetime(icu["intime"])
        ch = ch[ch["itemid"].isin(CHART_ITEMS["MAP"])].dropna(subset=["valuenum", "stay_id"])
        lo, hi = RANGES["MAP"]; ch = ch[(ch.valuenum >= lo) & (ch.valuenum <= hi)].copy()
        ch["charttime"] = pd.to_datetime(ch["charttime"])
        t0 = dict(zip(icu.stay_id, icu.intime))
        for sid, g in ch.groupby("stay_id"):
            src = f"mimic-{version}"
            idx = meta.index[(meta.stay_id == sid) & (meta.source == src)]
            if len(idx):
                h = (g.charttime - t0[sid]).dt.total_seconds().values / 3600
                o = np.argsort(h); out[int(idx[0])] = np.stack([h[o], g.valuenum.values[o]], 1)
    return out


def run(cohort, res, out, m4, m3, horizons_min=(30, 45, 90), models=None):
    X = np.load(cohort + "_X.npy"); meta = pd.read_csv(cohort + "_meta.csv")
    O = dict(np.load(os.path.join(res, "oof.npz"))); rows, groups = O["rows"], O["groups"]
    models = models or ["locf", "ou", "fde", "gru", "mech", "pde", "fpde"]
    raw = raw_map_hours(meta, [(m4, "iv"), (m3, "iii")])
    folds = np.zeros(len(rows), int)
    for f, (_, te) in enumerate(GroupKFold(n_splits=5).split(rows, groups=groups)):
        folds[te] = f
    S = static_feats(X, rows)
    cur = X[rows[:, 0], rows[:, 1], MAP_I]
    table = []
    for Hm in horizons_min:
        H = Hm / 60.0
        y = np.zeros(len(rows)); elig = np.zeros(len(rows), bool)
        for k, (i, t) in enumerate(rows):
            if not np.isfinite(cur[k]) or cur[k] < 65 or i not in raw:
                continue
            r = raw[i]; w = r[(r[:, 0] > t + 1) & (r[:, 0] <= t + 1 + H)]
            if len(w):
                elig[k] = True; y[k] = float((w[:, 1] < 65).any())
        nh = int(np.ceil(H))
        for m in models:
            fc = O[f"fc_{m}"]
            F = np.nan_to_num(np.column_stack([np.nanmin(fc[:, :nh, TARGETS.index("MAP")], 1),
                                               np.nanmin(fc[:, :nh, TARGETS.index("SpO2")], 1), S]), nan=0.0)
            p = np.full(len(rows), np.nan)
            for f in range(5):
                tr = (folds != f) & elig; te = folds == f
                p[te] = LogisticRegression(max_iter=3000).fit(F[tr], y[tr]).predict_proba(F[te])[:, 1]
            ye, pe, ge = y[elig], p[elig], groups[elig]
            table.append({"horizon_min": Hm, "model": m, "n_eligible": int(elig.sum()),
                          "eligible_share_of_scored_hours": float(elig.sum() / max(1, (np.isfinite(cur) & (cur >= 65)).sum())),
                          "n_patients": int(len(np.unique(ge))), "prevalence": float(ye.mean()),
                          "auroc": float(roc_auc_score(ye, pe)), "auroc_ci": boot(ge, lambda ii: roc_auc_score(ye[ii], pe[ii])).tolist()})
    df = pd.DataFrame(table); df.to_csv(os.path.join(out, "table_risk_subhour.csv"), index=False)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for k in ("cohort", "res", "out", "mimic4", "mimic3"):
        ap.add_argument("--" + k, required=True)
    a = ap.parse_args()
    print(run(a.cohort, a.res, a.out, a.mimic4, a.mimic3).round(3).to_string(index=False))
