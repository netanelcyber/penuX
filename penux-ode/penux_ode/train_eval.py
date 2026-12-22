"""Grouped 5-fold evaluation of ODE models vs baselines on the MIMIC demo cohort. Research use only."""
from __future__ import annotations
import argparse, json, os, time
import numpy as np, pandas as pd
import jax, jax.numpy as jnp, optax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from . import models as M
from . import fde as FDE
from .data import VARS
from .windows import make_windows, featurize, hypotension_labels, TIDX, TARGETS, MAP_I, HOR


def train_neural(kind, tr, va, d_in, seed, epochs=30, bs=256, lr=3e-3, patience=5):
    key = jax.random.PRNGKey(seed)
    p = M.init_params(key, kind, d_in)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(lr))
    st = opt.init(p)

    @jax.jit
    def step(p, st, b):
        (l, aux), g = jax.value_and_grad(M.loss_fn, has_aux=True)(p, kind, b)
        u, st = opt.update(g, st, p)
        return optax.apply_updates(p, u), st, l

    @jax.jit
    def evl(p, b):
        return M.loss_fn(p, kind, b)[0]

    rng = np.random.default_rng(seed)
    best, best_p, bad, hist = np.inf, p, 0, []
    n = len(tr["inp"])
    for ep in range(epochs):
        perm = rng.permutation(n)
        for s in range(0, n - bs + 1, bs):
            idx = perm[s:s + bs]
            p, st, l = step(p, st, {k: v[idx] for k, v in tr.items()})
        vl = float(np.mean([evl(p, {k: v[s:s + 1024] for k, v in va.items()}) for s in range(0, len(va["inp"]), 1024)]))
        hist.append(vl)
        if not np.isfinite(vl):
            break
        if vl < best - 1e-4:
            best, best_p, bad = vl, p, 0
        else:
            bad += 1
            if bad >= patience:
                break
    return best_p, hist


def predict_neural(p, kind, d):
    f = jax.jit(lambda p, i, l: M.forward(p, kind, i, l)[:2])
    fcs, lg = [], []
    for s in range(0, len(d["inp"]), 1024):
        a, b = f(p, d["inp"][s:s + 1024], d["last"][s:s + 1024]); fcs.append(np.asarray(a)); lg.append(np.asarray(b))
    return np.concatenate(fcs), 1 / (1 + np.exp(-np.concatenate(lg)))


def ou_fit(d, ks=np.logspace(-3, 1, 41)):
    mu = np.nanmean(d["hist_raw"][:, :, TIDX], 1)
    mu = np.where(np.isfinite(mu), mu, d["last"])
    h = np.arange(1, HOR + 1)[None, :, None]
    best = []
    for j in range(len(TIDX)):
        errs = []
        for k in ks:
            pr = mu[:, None, j] + (d["last"][:, None, j] - mu[:, None, j]) * np.exp(-k * h[..., 0])
            e = (pr - d["fut"][:, :, j]) ** 2
            errs.append(np.nanmean(e))
        best.append(ks[int(np.argmin(errs))])
    return np.array(best)


def ou_predict(d, k):
    mu = np.nanmean(d["hist_raw"][:, :, TIDX], 1)
    mu = np.where(np.isfinite(mu), mu, d["last"])
    h = np.arange(1, HOR + 1)[None, :, None]
    return mu[:, None, :] + (d["last"] - mu)[:, None, :] * np.exp(-k[None, None, :] * h), mu


def tab_features(d, D):
    ff_last = d["inp"][:, -1, :D]; age = d["inp"][:, -1, 2 * D:]
    hm = d["hist_raw"]
    with np.errstate(all="ignore"):
        mmap = np.nanmean(hm[:, :, MAP_I], 1); minmap = np.nanmin(hm[:, :, MAP_I], 1); mhr = np.nanmean(hm[:, :, 0], 1)
    extra = np.nan_to_num(np.stack([mmap, minmap, mhr], 1), nan=0.0)
    return np.concatenate([ff_last, age, extra], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--models", default="gru,node,mech,hybrid")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    X = np.load(a.cohort + "_X.npy"); meta = pd.read_csv(a.cohort + "_meta.csv")
    hours = meta.hours.values
    rows = make_windows(X, hours)
    y, elig = hypotension_labels(X, hours, rows)
    groups = meta.subject_id.values[rows[:, 0]]
    D = X.shape[2]
    kinds = a.models.split(",")
    use_fde = "fde" in kinds; kinds = [k for k in kinds if k != "fde"]
    oof = {k: np.full((len(rows), HOR, len(TIDX)), np.nan, np.float32) for k in ["locf", "ou"] + kinds}
    if use_fde:
        oof["fde"] = np.full((len(rows), HOR, len(TIDX)), np.nan, np.float32)
    oofp = {k: np.full(len(rows), np.nan) for k in ["lr", "ou"] + kinds + (["fde"] if use_fde else [])}
    log = {"n_windows": int(len(rows)), "n_eligible": int(elig.sum()), "pos_rate": float(y[elig].mean()), "folds": []}
    gkf = GroupKFold(n_splits=5)
    fold_std = []
    for f, (tri, tei) in enumerate(gkf.split(rows, groups=groups)):
        t0 = time.time()
        tr_stays = np.unique(rows[tri, 0])
        mean = np.nanmean(X[tr_stays].reshape(-1, D), 0); std = np.nanstd(X[tr_stays].reshape(-1, D), 0) + 1e-6
        fold_std.append(std[TIDX])
        d = featurize(X, hours, rows, mean, std)
        d["y"] = y; d["elig"] = elig.astype(np.float32)
        sub = lambda idx: {k: d[k][idx] for k in ["inp", "fut", "last", "y", "elig", "hist_raw"]}
        # inner validation split by subject
        rs = np.random.default_rng(f)
        ug = np.unique(groups[tri]); vg = set(rs.choice(ug, size=max(1, int(0.15 * len(ug))), replace=False))
        isv = np.array([g in vg for g in groups[tri]])
        trn, val, te = sub(tri[~isv]), sub(tri[isv]), sub(tei)
        un = lambda z: z * std[TIDX] + mean[TIDX]
        oof["locf"][tei] = un(np.repeat(te["last"][:, None, :], HOR, 1))
        k = ou_fit(trn); fc_ou_te, mu_te = ou_predict(te, k); oof["ou"][tei] = un(fc_ou_te)
        _, mu_tr = ou_predict(trn, k); fc_tr = ou_predict(trn, k)[0]
        e_tr = trn["elig"] > 0
        F_ou = lambda dd, fc, mu: np.stack([fc[:, :, 1].min(1), dd["last"][:, 1], mu[:, 1], dd["inp"][:, -1, 2 * D + MAP_I]], 1)
        lr_ou = LogisticRegression(max_iter=2000).fit(F_ou(trn, fc_tr, mu_tr)[e_tr], trn["y"][e_tr])
        oofp["ou"][tei] = lr_ou.predict_proba(F_ou(te, fc_ou_te, mu_te))[:, 1]
        lr = LogisticRegression(max_iter=5000, C=1.0).fit(tab_features(trn, D)[e_tr], trn["y"][e_tr])
        oofp["lr"][tei] = lr.predict_proba(tab_features(te, D))[:, 1]
        finfo = {"fold": f, "ou_k": k.tolist(), "models": {}}
        if use_fde:
            prm, _ = FDE.fit(trn)
            fc_f_tr, mu_f_tr = FDE.predict(trn, prm); fc_f_te, mu_f_te = FDE.predict(te, prm)
            oof["fde"][tei] = un(fc_f_te)
            lr_f = LogisticRegression(max_iter=2000).fit(F_ou(trn, fc_f_tr, mu_f_tr)[e_tr], trn["y"][e_tr])
            oofp["fde"][tei] = lr_f.predict_proba(F_ou(te, fc_f_te, mu_f_te))[:, 1]
            finfo["fde_params"] = [[float(al), float(kk)] for al, kk in prm]
            # integer-order control: same model restricted to alpha in {1, 2}
            prm_i, _ = FDE.fit(trn, alphas=np.array([1.0, 2.0]))
            finfo["fde_integer_params"] = [[float(al), float(kk)] for al, kk in prm_i]
            oof.setdefault("fdeint", np.full((len(rows), HOR, len(TIDX)), np.nan, np.float32))
            oof["fdeint"][tei] = un(FDE.predict(te, prm_i)[0])
        trj = {kk: trn[kk] for kk in ["inp", "fut", "last", "y", "elig"]}; vaj = {kk: val[kk] for kk in ["inp", "fut", "last", "y", "elig"]}
        for kind in kinds:
            fcs, ps = [], []
            for s in range(a.seeds):
                p, hist = train_neural(kind, trj, vaj, d["inp"].shape[2], seed=100 * f + s, epochs=a.epochs)
                fc, pr = predict_neural(p, kind, te); fcs.append(fc); ps.append(pr)
                finfo["models"].setdefault(kind, []).append({"epochs": len(hist), "best_val": float(np.nanmin(hist))})
                if kind.startswith("f"):
                    finfo["models"][kind][-1]["alpha"] = float(0.5 + 2 / (1 + np.exp(-float(p["alpha_raw"]))))
                if kind in ("mech", "hybrid") and s == 0:
                    th = np.asarray(M.forward(p, kind, jnp.asarray(te["inp"][:2048]), jnp.asarray(te["last"][:2048]))[2]["theta"])
                    np.save(os.path.join(a.out, f"theta_{kind}_fold{f}.npy"), th)
            oof[kind][tei] = un(np.mean(fcs, 0)); oofp[kind][tei] = np.mean(ps, 0)
        finfo["seconds"] = time.time() - t0
        log["folds"].append(finfo); print(json.dumps(finfo), flush=True)
    # forecasts are stored in original units
    np.savez_compressed(os.path.join(a.out, "oof.npz"), rows=rows, y=y, elig=elig, groups=groups,
                        **{f"fc_{k}": v for k, v in oof.items()}, **{f"p_{k}": v for k, v in oofp.items()})
    # true future in a fixed global standardization for scoring
    mean = np.nanmean(X.reshape(-1, D), 0); std = np.nanstd(X.reshape(-1, D), 0) + 1e-6
    np.savez(os.path.join(a.out, "scale.npz"), mean=mean, std=std, fold_std=np.array(fold_std))
    json.dump(log, open(os.path.join(a.out, "train_log.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
