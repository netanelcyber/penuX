"""Simulation study (synthetic data only): can the mechanistic latent ODE recover hidden organ-damage
dynamics and predict persistent dysfunction from the first 12 h, and how does that depend on training size?

Ground truth is generated with the same 4-compartment model used in models.mech_rhs, observed through an
unknown linear map with noise, patient-specific offsets and 25% missing values. The label mimics the
Revised Atlanta definition of persistence: hidden damage D above a threshold for the whole of 24-72 h.
Research use only. No patient data.
"""
from __future__ import annotations
import argparse, json, os
import numpy as np
import jax, jax.numpy as jnp, optax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from . import models as M

T_OBS, T_END, NCH = 12, 72, 6


def mech_np(z, th):
    P, N, D, C = [np.maximum(z[:, i], 0) for i in range(4)]
    kpg, kpn, knp, knd, mun, kdn, mud, kcn, muc = [np.exp(th[:, i]) for i in range(9)]
    inh = 1 / (1 + C ** 2); R = inh * (knp * P + knd * D + N); fN = inh * N
    return np.stack([kpg * P * (1 - P) - kpn * fN * P, R / (1 + R) - mun * N,
                     kdn * fN ** 2 / (0.25 + fN ** 2) - mud * D, kcn * (N + D) / (1 + N + D) - muc * C], 1)


def simulate(n, seed, W=None, d_thr=None):
    rng = np.random.default_rng(seed)
    th = M.MECH_DEFAULT[None, :] + rng.normal(0, 0.35, (n, 9))
    z = np.stack([rng.uniform(0.05, 0.6, n), np.full(n, 0.05), np.zeros(n), np.full(n, 0.05)], 1)
    dt, traj = 0.1, []
    for s in range(int(T_END / dt) + 1):
        if s % 10 == 0:
            traj.append(z.copy())
        k1 = mech_np(z, th); k2 = mech_np(z + dt / 2 * k1, th); k3 = mech_np(z + dt / 2 * k2, th); k4 = mech_np(z + dt * k3, th)
        z = z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    Z = np.stack(traj, 1)[:, :T_END]  # (n, 72, 4), hourly
    if W is None:
        W = np.random.default_rng(12345).normal(0, 1, (4, NCH))
    base = rng.normal(0, 1, (n, 1, NCH))
    Xc = base + Z @ W
    X = Xc + rng.normal(0, 0.15, Xc.shape)
    X[rng.random(X.shape) < 0.25] = np.nan
    Dmin = Z[:, 24:, 2].min(1)
    return dict(X=X.astype(np.float32), Z=Z, theta=th, Dmin=Dmin, W=W)


def inputs(X):
    """GRU inputs from the first 12 h: forward-filled values, mask, hours since last observation."""
    n = X.shape[0]; m = np.isfinite(X)
    ff = np.zeros_like(X); age = np.zeros_like(X); last = np.zeros((n, NCH)); a = np.full((n, NCH), 12.0); seen = np.zeros((n, NCH), bool)
    for t in range(X.shape[1]):
        o = m[:, t]; last[o] = X[:, t][o]; a[o] = 0; seen |= o
        ff[:, t] = np.where(seen, last, 0); age[:, t] = a; a = a + 1
    return np.concatenate([ff[:, :T_OBS], m[:, :T_OBS], age[:, :T_OBS] / 12], -1).astype(np.float32), ff[:, T_OBS - 1].astype(np.float32)


def init(key, kind):
    k = jax.random.split(key, 6)
    p = {"enc": M.init_gru(k[0], 3 * NCH, M.H)}
    if kind == "gru":
        p["cls"] = M._dense(k[1], M.H, 1, 0.1); return p
    if kind == "pde":
        L = M.PDE_C * M.PDE_N
        p["z0"] = M._dense(k[1], M.H, L, 0.1); p["W"] = jax.random.normal(k[2], (L, NCH)) * 0.05
        p["pde"] = {"c": jnp.zeros(M.PDE_C), "D": jnp.zeros(M.PDE_C), "lam": jnp.zeros(M.PDE_C),
                    "r1": M._dense(k[3], M.PDE_C, 16), "r2": M._dense(k[4], 16, M.PDE_C, 0.01)}
        return p
    L = 4 if kind == "mech" else 8
    p["z0"] = M._dense(k[1], M.H, L, 0.1); p["W"] = jax.random.normal(k[2], (L, NCH)) * 0.1
    if kind == "mech":
        p["theta_mu"] = jnp.asarray(M.MECH_DEFAULT); p["theta"] = M._dense(k[3], M.H, 9, 0.01)
    else:
        p["f1"] = M._dense(k[3], L, 32); p["f2"] = M._dense(k[4], 32, L, 0.1)
    return p


def rollout(p, kind, inp, last, steps=int((T_END - T_OBS) / M.DT)):
    h = M.encode(p, inp); z0 = M._apply(p["z0"], h)
    if kind == "mech":
        th = p["theta_mu"] + 2 * jnp.tanh(M._apply(p["theta"], h)); z0 = jax.nn.softplus(z0)
        f = lambda z, a: M.mech_rhs(z, a)
    elif kind == "pde":
        B = z0.shape[0]; th = p["pde"]
        f = lambda z, a: M.pde_rhs(z.reshape(B, M.PDE_C, M.PDE_N), a).reshape(B, -1)
    else:
        th = None; f = lambda z, a: M._apply(p["f2"], jnp.tanh(M._apply(p["f1"], z)))
    zs = M.rk4_path(f, z0, th, n_steps=steps)  # hours 13..72
    x = last[:, None, :] + jnp.einsum("bhl,lc->bhc", zs - z0[:, None, :], p["W"])
    return x, zs, th, z0


def loss(p, kind, b):
    if kind == "gru":
        lg = M._apply(p["cls"], M.encode(p, b["inp"]))[:, 0]
        return -(b["y"] * jax.nn.log_sigmoid(lg) + (1 - b["y"]) * jax.nn.log_sigmoid(-lg)).mean()
    x, *_ = rollout(p, kind, b["inp"], b["last"])
    m = jnp.isfinite(b["fut"])
    return jnp.where(m, (x - jnp.nan_to_num(b["fut"])) ** 2, 0).sum() / m.sum()


def fit(kind, tr, seed, steps=1500, lr=3e-3):
    p = init(jax.random.PRNGKey(seed), kind)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(lr)); st = opt.init(p)

    @jax.jit
    def step(p, st, b):
        l, g = jax.value_and_grad(loss)(p, kind, b); u, st = opt.update(g, st, p); return optax.apply_updates(p, u), st, l
    rng = np.random.default_rng(seed); n = len(tr["inp"]); bs = min(64, n)
    epochs = int(np.ceil(steps / max(1, n // bs)))  # same number of gradient steps for every training size
    for _ in range(epochs):
        perm = rng.permutation(n)
        for s in range(0, n - bs + 1, bs):
            p, st, l = step(p, st, {k: v[perm[s:s + bs]] for k, v in tr.items()})
    return p


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", default="50,200,800"); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--kinds", default="gru,mech,node")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    pool = simulate(4000, 0)
    d_thr = float(np.quantile(pool["Dmin"], 0.75))  # top quartile = "persistent dysfunction"
    te = simulate(1000, 999)
    res = {"d_threshold": d_thr, "test_n": 1000, "test_prevalence": float((te["Dmin"] > d_thr).mean()), "runs": []}
    te_inp, te_last = inputs(te["X"]); yte = (te["Dmin"] > d_thr).astype(np.float32)
    for n in [int(s) for s in a.sizes.split(",")]:
        for s in range(a.seeds):
            tr = simulate(n, 1000 + 17 * n + s); ytr = (tr["Dmin"] > d_thr).astype(np.float32)
            inp, last = inputs(tr["X"])
            b = {"inp": inp, "last": last, "fut": tr["X"][:, T_OBS:], "y": ytr}
            row = {"n_train": n, "seed": s, "train_pos": int(ytr.sum())}
            for kind in a.kinds.split(","):
                if kind == "gru" and ytr.sum() < 2:
                    continue
                p = fit(kind, b, seed=s)
                if kind == "gru":
                    pr = np.asarray(jax.nn.sigmoid(M._apply(p["cls"], M.encode(p, te_inp))[:, 0]))
                else:
                    xs = np.asarray(rollout(p, kind, inp, last)[0])
                    f_tr = np.concatenate([xs[:, 11:].mean(1), xs[:, 11:].min(1), xs[:, 11:].max(1)], 1)
                    ro = rollout(p, kind, te_inp, te_last); xt, zt = np.asarray(ro[0]), np.asarray(ro[1])
                    tht = np.asarray(ro[2]) if kind == "mech" else None
                    f_te = np.concatenate([xt[:, 11:].mean(1), xt[:, 11:].min(1), xt[:, 11:].max(1)], 1)
                    clf = LogisticRegression(max_iter=5000).fit(f_tr, ytr) if 0 < ytr.sum() < n else None
                    pr = clf.predict_proba(f_te)[:, 1] if clf is not None else np.full(len(yte), ytr.mean())
                    m = np.isfinite(te["X"][:, T_OBS:])
                    row[f"{kind}_forecast_rmse"] = float(np.sqrt(np.mean((xt - np.nan_to_num(te["X"][:, T_OBS:]))[m] ** 2)))
                    if kind == "mech":
                        # alignment of the model's damage compartment with the hidden true damage (hours 13-72)
                        row["mech_D_corr"] = float(np.corrcoef(zt[:, :, 2].ravel(), te["Z"][:, T_OBS:, 2].ravel())[0, 1])
                        row["mech_theta_corr"] = [float(np.corrcoef(tht[:, k], te["theta"][:, k])[0, 1]) for k in range(9)]
                row[f"{kind}_auroc"] = float(roc_auc_score(yte, pr)); row[f"{kind}_auprc"] = float(average_precision_score(yte, pr))
            print(json.dumps(row), flush=True); res["runs"].append(row)
    json.dump(res, open(os.path.join(a.out, "synthetic_results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
