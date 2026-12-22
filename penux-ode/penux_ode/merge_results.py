"""Merge out-of-fold predictions from separate runs on the same windows and folds. Usage: base extra out_dir."""
import os, sys, shutil, json
import numpy as np
base, extra, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
A, B = dict(np.load(os.path.join(base, "oof.npz"))), dict(np.load(os.path.join(extra, "oof.npz")))
assert (A["rows"] == B["rows"]).all() and (A["groups"] == B["groups"]).all(), "different windows"
for k, v in B.items():
    if (k.startswith("fc_") or k.startswith("p_")) and k not in A:
        A[k] = v
np.savez_compressed(os.path.join(out, "oof.npz"), **A)
shutil.copy(os.path.join(base, "scale.npz"), out)
la, lb = json.load(open(os.path.join(base, "train_log.json"))), json.load(open(os.path.join(extra, "train_log.json")))
for fa, fb in zip(la["folds"], lb["folds"]):
    fa["models"].update(fb["models"])
    for k in ("fde_params", "fde_integer_params"):
        if k in fb:
            fa[k] = fb[k]
json.dump(la, open(os.path.join(out, "train_log.json"), "w"), indent=1)
print("merged:", sorted(k for k in A if k.startswith(("fc_", "p_"))))
