"""Figure and table: deterioration (MAP < 65 mmHg) prediction across horizons from 30 min to 6 h."""
import sys, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

res = sys.argv[1]
MODELS = [("locf", "Current values only", "k", "o"), ("ou", "Linear mean-reversion ODE", "C0", "s"),
          ("fde", "Fractional mean reversion", "C6", "D"), ("gru", "GRU", "C1", "^"), ("fpde", "Time-fractional PDE", "C5", "v")]
rows = []
for H in (1, 2, 3, 6):
    d = pd.read_csv(os.path.join(res, f"table_risk_{H}h.csv")); d = d[d.outcome == "MAP<65"]
    for _, r in d.iterrows():
        rows.append(dict(minutes=60 * H, label_time="hourly grid", **{k: r[k] for k in ["model", "n_eligible", "prevalence", "auroc", "auroc_ci",
                    "alerts_per_patient_day", "alert_ppv", "episode_sensitivity", "chance_episode_sensitivity", "median_lead_h"]}))
s = pd.read_csv(os.path.join(res, "table_risk_subhour.csv"))
for _, r in s.iterrows():
    rows.append(dict(minutes=r.horizon_min, label_time="raw chart time", model=r.model, n_eligible=r.n_eligible, prevalence=r.prevalence,
                     auroc=r.auroc, auroc_ci=r.auroc_ci))
T = pd.DataFrame(rows).sort_values(["minutes", "model"])
T.to_csv(os.path.join(res, "table_horizons.csv"), index=False)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for m, lab, c, mk in MODELS:
    d = T[T.model == m].sort_values("minutes")
    ci = np.array([eval(x) for x in d.auroc_ci])
    ax[0].plot(d.minutes, d.auroc, color=c, marker=mk, ms=4, label=lab, lw=1.2)
    raw = d.label_time == "raw chart time"
    ax[0].scatter(d.minutes[raw], d.auroc[raw], facecolors="white", edgecolors=c, marker=mk, s=28, zorder=3)
ax[0].set_xscale("log"); ax[0].set_xticks([30, 45, 60, 90, 120, 180, 360]); ax[0].set_xticklabels(["30m", "45m", "1h", "90m", "2h", "3h", "6h"])
ax[0].minorticks_off(); ax[0].set_xlabel("Prediction horizon"); ax[0].set_ylabel("AUROC (MAP < 65 mmHg)")
ax[0].set_title("Discrimination by horizon (open markers: raw chart-time labels; 95% CIs about +/-0.025)", fontsize=7.5); ax[0].legend(fontsize=7, frameon=False)
g = T[(T.model == "ou") & (T.label_time == "hourly grid")].sort_values("minutes")
x = np.arange(len(g)); w = 0.38
ax[1].bar(x - w / 2, 100 * g.episode_sensitivity, w, label="Linear ODE alerts", color="C0")
ax[1].bar(x + w / 2, 100 * g.chance_episode_sensitivity, w, label="Same number of random alerts", color="0.7")
for xi, (_, r) in zip(x, g.iterrows()):
    ax[1].text(xi, 100 * r.episode_sensitivity + 2, f"{r.alerts_per_patient_day:.1f}/day\nlead {r.median_lead_h:.0f} h", ha="center", fontsize=6.5)
ax[1].set_xticks(x); ax[1].set_xticklabels([f"{int(m // 60)} h" for m in g.minutes]); ax[1].set_ylim(0, 90)
ax[1].set_ylabel("Sustained episodes warned in time (%)"); ax[1].set_xlabel("Prediction horizon")
ax[1].set_title("Alerts at 70% target sensitivity", fontsize=8); ax[1].legend(fontsize=7, frameon=False, loc="upper left")
plt.tight_layout(); plt.savefig(os.path.join(res, "fig3_horizons.png"), dpi=200)
print(T[T.model.isin(["locf", "ou", "fde", "gru", "fpde"])][["minutes", "label_time", "model", "n_eligible", "prevalence", "auroc"]].round(3).to_string(index=False))
