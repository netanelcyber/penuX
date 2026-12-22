"""Tables and figures for the manuscript from saved results. Research use only."""
import json, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from .metrics import NAMES, FC_MODELS
from .windows import TARGETS, TIDX, HOR

res, cohort, out = sys.argv[1], sys.argv[2], sys.argv[3]
X = np.load(cohort + "_X.npy"); meta = pd.read_csv(cohort + "_meta.csv"); hours = meta.hours.values
O = dict(np.load(os.path.join(res, "oof.npz"))); rows = O["rows"]
FC = [m for m in FC_MODELS if f"fc_{m}" in O]
fi = rows[:, 1][:, None] + np.arange(1, HOR + 1)[None]
fut = X[rows[:, 0][:, None], np.minimum(fi, X.shape[1] - 1)][:, :, TIDX]
fut = np.where((fi < hours[rows[:, 0]][:, None])[..., None], fut, np.nan)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
for k, v in enumerate(["MAP", "HR"]):
    j = TARGETS.index(v)
    for m, st in zip([m for m in FC if m in ("locf", "ou", "fde", "gru", "node", "mech", "pde")], ["k:", "C0-", "C6-", "C1--", "C2-.", "C3-", "C5-."]):
        ax[k].plot(range(1, 7), np.nanmean(np.abs(O[f"fc_{m}"][:, :, j] - fut[:, :, j]), 0), st, label=NAMES[m], marker="o", ms=3)
    ax[k].set_xlabel("Forecast horizon (hours)"); ax[k].set_ylabel(f"MAE, {v} ({'mmHg' if v=='MAP' else 'beats/min'})")
    ax[k].set_title(v)
ax[1].legend(fontsize=7, frameon=False)
plt.tight_layout(); plt.savefig(os.path.join(out, "fig1_forecast_mae.png"), dpi=200)
# per-horizon table
tab = []
for m in FC:
    for v in ["MAP", "HR", "RR", "SpO2"]:
        j = TARGETS.index(v); e = np.abs(O[f"fc_{m}"][:, :, j] - fut[:, :, j])
        tab.append({"model": NAMES[m], "var": v, **{f"h{h+1}": round(float(np.nanmean(e[:, h])), 2) for h in range(6)}, "mean": round(float(np.nanmean(e)), 2)})
pd.DataFrame(tab).to_csv(os.path.join(out, "table_forecast_mae.csv"), index=False)
# synthetic figure + table
S = json.load(open(os.path.join(out, "synthetic_results.json")))
df = pd.DataFrame(S["runs"])
summ = df.groupby("n_train").agg(**{f"{m}_auroc_{s}": (f"{m}_auroc", s) for m in ["gru", "mech", "node", "pde"] if f"{m}_auroc" in df for s in ["mean", "std"]},
                                 **({"pde_rmse": ("pde_forecast_rmse", "mean")} if "pde_forecast_rmse" in df else {}),
                                 mech_rmse=("mech_forecast_rmse", "mean"), node_rmse=("node_forecast_rmse", "mean"),
                                 mech_D_corr_min=("mech_D_corr", "min"), mech_D_corr_max=("mech_D_corr", "max"))
summ.round(3).to_csv(os.path.join(out, "table_synthetic.csv"))
print(summ.round(3).to_string())
th = np.array(df["mech_theta_corr"].tolist()); print("theta corr mean per param", np.round(th.mean(0), 2), "max abs", np.round(np.abs(th).max(), 2))
plt.figure(figsize=(4.5, 3.4))
for m, lab in [("gru", "GRU trained on the label"), ("mech", "Mechanistic latent ODE"), ("node", "Latent neural ODE"), ("pde", "Latent advection-diffusion PDE")]:
    if f"{m}_auroc" not in df:
        continue
    plt.errorbar(summ.index, summ[f"{m}_auroc_mean"], yerr=summ[f"{m}_auroc_std"], marker="o", capsize=3, label=lab)
plt.xscale("log"); plt.xticks([50, 200, 800], ["50", "200", "800"]); plt.minorticks_off(); plt.xlabel("Synthetic training patients"); plt.ylabel("Test AUROC (n = 1000)"); plt.legend(fontsize=7, frameon=False)
plt.title("Persistent dysfunction from first 12 h (synthetic)", fontsize=9); plt.tight_layout(); plt.savefig(os.path.join(out, "fig2_synthetic_auroc.png"), dpi=200)
# OU decay rates
L = json.load(open(os.path.join(out, "train_log.json")))
k = np.array([f["ou_k"] for f in L["folds"]])
print("OU k per hour (fold median):", dict(zip(TARGETS, np.round(np.median(k, 0), 3))), "half-life h:", dict(zip(TARGETS, np.round(np.log(2) / np.median(k, 0), 1))))
print(meta.groupby("source").agg(stays=("stay_id", "size"), subjects=("subject_id", "nunique"), hours=("hours", "sum"), ap=("ap_dx", "sum"), deaths=("hosp_death", "sum")))
print("median LOS h", meta.hours.median(), "IQR", meta.hours.quantile([.25, .75]).tolist())
