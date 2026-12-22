"""Sensitivity check: is the fitted fractional order pinned at the 0.5 boundary? Refit with alpha down to 0.1."""
import sys, json
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from . import fde as FDE
from .windows import make_windows, featurize, TIDX, TARGETS

cohort, out = sys.argv[1], sys.argv[2]
X = np.load(cohort + "_X.npy"); meta = pd.read_csv(cohort + "_meta.csv"); hours = meta.hours.values
rows = make_windows(X, hours); groups = meta.subject_id.values[rows[:, 0]]; D = X.shape[2]
res = {"alpha_grid": [0.1, 2.5], "folds": []}
err_sum = None
for f, (tri, tei) in enumerate(GroupKFold(n_splits=5).split(rows, groups=groups)):
    st = np.unique(rows[tri, 0]); mean = np.nanmean(X[st].reshape(-1, D), 0); std = np.nanstd(X[st].reshape(-1, D), 0) + 1e-6
    d = featurize(X, hours, rows, mean, std); sub = lambda i: {k: d[k][i] for k in ["fut", "last", "hist_raw"]}
    al = np.round(np.arange(0.1, 2.501, 0.1), 2)
    prm, surf = FDE.fit(sub(tri), alphas=al)
    fc, _ = FDE.predict(sub(tei), prm)
    fut = d["fut"][tei]; mae = [float(np.nanmean(np.abs(fc[:, :, j] - fut[:, :, j])) * std[TIDX][j]) for j in range(len(TIDX))]
    res["folds"].append({"params": [[float(a), float(k)] for a, k in prm], "test_mae": dict(zip(TARGETS, mae))})
    best_over_k = np.nanmin(surf, 2)  # (targets, alphas)
    err_sum = best_over_k if err_sum is None else err_sum + best_over_k
res["profile_alpha"] = al.tolist()
res["profile_map_mse_train"] = (err_sum[TARGETS.index("MAP")] / 5).tolist()
json.dump(res, open(out, "w"), indent=1)
for fo in res["folds"]:
    print([p[0] for p in fo["params"]], {k: round(v, 3) for k, v in fo["test_mae"].items() if k in ("MAP", "HR")})
prof = np.array(res["profile_map_mse_train"]); print("MAP training MSE by alpha:", dict(zip(al[:10], np.round(prof[:10], 4))))
