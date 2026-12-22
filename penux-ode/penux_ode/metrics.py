"""Score out-of-fold predictions with subject-level bootstrap CIs. Research use only."""
from __future__ import annotations
import argparse, json, os
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from .windows import TIDX, TARGETS, HOR

FC_MODELS = ["locf", "ou", "fde", "gru", "node", "fnode", "mech", "fmech", "hybrid", "pde", "fpde"]
CLS_MODELS = ["lr", "ou", "fde", "gru", "node", "fnode", "mech", "fmech", "hybrid", "pde", "fpde"]
NAMES = {"locf": "Last value carried forward", "lr": "Logistic regression (tabular)", "ou": "Linear mean-reversion ODE",
         "gru": "GRU (discrete time)", "node": "Latent neural ODE", "mech": "Mechanistic latent ODE",
         "hybrid": "Hybrid mechanistic + neural ODE",
         "pde": "Latent advection-diffusion PDE", "fde": "Fractional-order mean reversion",
         "fnode": "Fractional latent neural ODE", "fmech": "Fractional mechanistic ODE", "fpde": "Time-fractional latent PDE"}


def ece(y, p, bins=10):
    e = np.clip((p * bins).astype(int), 0, bins - 1); out = 0.0
    for b in range(bins):
        m = e == b
        if m.any():
            out += m.mean() * abs(y[m].mean() - p[m].mean())
    return out


def boot(groups, stat, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups); idx = {g: np.where(groups == g)[0] for g in ug}
    vals = []
    for _ in range(B):
        s = rng.choice(ug, len(ug), replace=True)
        ii = np.concatenate([idx[g] for g in s])
        try:
            vals.append(stat(ii))
        except ValueError:
            pass
    return np.percentile(np.array(vals), [2.5, 97.5], axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True); ap.add_argument("--res", required=True)
    a = ap.parse_args()
    X = np.load(a.cohort + "_X.npy"); meta = pd.read_csv(a.cohort + "_meta.csv"); hours = meta.hours.values
    O = dict(np.load(os.path.join(a.res, "oof.npz")))
    FC_MODELS[:] = [m for m in FC_MODELS if f"fc_{m}" in O]; CLS_MODELS[:] = [m for m in CLS_MODELS if f"p_{m}" in O]
    rows, y, elig, groups = O["rows"], O["y"], O["elig"].astype(bool), O["groups"]
    fi = rows[:, 1][:, None] + np.arange(1, HOR + 1)[None]
    inside = fi < hours[rows[:, 0]][:, None]
    fut = X[rows[:, 0][:, None], np.minimum(fi, X.shape[1] - 1)][:, :, TIDX]
    fut = np.where(inside[..., None], fut, np.nan)
    out = {"forecast": {}, "classification": {}, "n_windows": int(len(rows)), "n_subjects": int(len(np.unique(groups))),
           "n_eligible": int(elig.sum()), "n_pos": int(y[elig].sum()), "n_subjects_eligible": int(len(np.unique(groups[elig])))}
    ae = {m: np.abs(O[f"fc_{m}"] - fut) for m in FC_MODELS}
    for m in FC_MODELS:
        r = {}
        for j, v in enumerate(TARGETS):
            r[v] = {"h1": float(np.nanmean(ae[m][:, 0, j])), "h6": float(np.nanmean(ae[m][:, 5, j])),
                    "all": float(np.nanmean(ae[m][:, :, j]))}
        for v in ["MAP", "HR"]:
            j = TARGETS.index(v)
            r[v]["all_ci"] = boot(groups, lambda ii: np.nanmean(ae[m][ii, :, j])).tolist()
            twin = {"fde": "ou", "fnode": "node", "fmech": "mech", "fpde": "pde"}.get(m)
            if twin and f"fc_{twin}" in O:
                r[v]["diff_vs_integer_twin"] = float(np.nanmean(ae[m][:, :, j]) - np.nanmean(ae[twin][:, :, j]))
                r[v]["diff_vs_integer_twin_ci"] = boot(groups, lambda ii: np.nanmean(ae[m][ii, :, j]) - np.nanmean(ae[twin][ii, :, j])).tolist()
            if m == "fde":
                r[v]["diff_vs_ou"] = float(np.nanmean(ae[m][:, :, j]) - np.nanmean(ae["ou"][:, :, j]))
                r[v]["diff_vs_ou_ci"] = boot(groups, lambda ii: np.nanmean(ae[m][ii, :, j]) - np.nanmean(ae["ou"][ii, :, j])).tolist()
            if m != "locf":
                r[v]["diff_vs_locf_ci"] = boot(groups, lambda ii: np.nanmean(ae[m][ii, :, j]) - np.nanmean(ae["locf"][ii, :, j])).tolist()
            if m not in ("gru", "locf"):
                r[v]["diff_vs_gru"] = float(np.nanmean(ae[m][:, :, j]) - np.nanmean(ae["gru"][:, :, j]))
                r[v]["diff_vs_gru_ci"] = boot(groups, lambda ii: np.nanmean(ae[m][ii, :, j]) - np.nanmean(ae["gru"][ii, :, j])).tolist()
        out["forecast"][m] = r
    ye, ge = y[elig], groups[elig]
    for m in CLS_MODELS:
        p = O[f"p_{m}"][elig]
        r = {"auroc": float(roc_auc_score(ye, p)), "auprc": float(average_precision_score(ye, p)),
             "brier": float(np.mean((p - ye) ** 2)), "ece": float(ece(ye, p))}
        r["auroc_ci"] = boot(ge, lambda ii: roc_auc_score(ye[ii], p[ii])).tolist()
        r["auprc_ci"] = boot(ge, lambda ii: average_precision_score(ye[ii], p[ii])).tolist()
        twin = {"fde": "ou", "fnode": "node", "fmech": "mech", "fpde": "pde"}.get(m)
        for ref in ("lr", "gru", "ou") + ((twin,) if twin else ()):
            if m != ref:
                q = O[f"p_{ref}"][elig]
                r[f"dauroc_vs_{ref}"] = r["auroc"] - float(roc_auc_score(ye, q))
                r[f"dauroc_vs_{ref}_ci"] = boot(ge, lambda ii: roc_auc_score(ye[ii], p[ii]) - roc_auc_score(ye[ii], q[ii])).tolist()
        out["classification"][m] = r
    json.dump(out, open(os.path.join(a.res, "metrics.json"), "w"), indent=1)
    print(json.dumps({k: out[k] for k in ["n_windows", "n_subjects", "n_eligible", "n_pos", "n_subjects_eligible"]}))
    print("\nForecast MAE (all horizons) MAP | HR | RR | SpO2  ; MAP h1 / h6")
    for m in FC_MODELS:
        r = out["forecast"][m]
        print(f"{NAMES[m]:34s} {r['MAP']['all']:.2f} {r['MAP']['all_ci']} | {r['HR']['all']:.2f} | {r['RR']['all']:.2f} | {r['SpO2']['all']:.2f} ; {r['MAP']['h1']:.2f}/{r['MAP']['h6']:.2f}  dGRU={r['MAP'].get('diff_vs_gru_ci')}")
    print("\nHypotension within 6 h")
    for m in CLS_MODELS:
        r = out["classification"][m]
        print(f"{NAMES[m]:34s} AUROC {r['auroc']:.3f} {np.round(r['auroc_ci'],3)} AUPRC {r['auprc']:.3f} Brier {r['brier']:.3f} ECE {r['ece']:.3f} dLR {r.get('dauroc_vs_lr_ci')} dGRU {r.get('dauroc_vs_gru_ci')}")


if __name__ == "__main__":
    main()
