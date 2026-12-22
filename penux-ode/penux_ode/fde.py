"""Fractional-order mean-reversion model (Caputo derivative of order alpha in [0.5, 2.5]). Research use only.

Each vital sign y = x - mu (mu = its 24-hour mean) follows   D^alpha y = -k y   (Caputo), with
  y(0) = current deviation,  y'(0) = recent slope (used when alpha > 1),  y''(0) = 0 (when alpha > 2).
alpha < 1 gives slower-than-exponential, power-law relaxation (long memory); alpha = 1 is the linear
mean-reversion ODE; 1 < alpha <= 2 adds inertia and can overshoot or oscillate; alpha = 2 is an undamped
oscillator. alpha and k are fitted per variable on the training folds by grid search.

The equation is solved with the fractional Adams-Bashforth-Moulton predictor-corrector of Diethelm, Ford and
Freed (2002). Because it is linear, the solution is y(t) = y0 g0(t) + s g1(t) + 0, and the basis functions
g0, g1 are computed once for each (alpha, k).
"""
from __future__ import annotations
import math
import numpy as np
from .windows import TIDX, HOR

H_STEP = 0.25                                   # hours
ALPHAS = np.round(np.arange(0.5, 2.501, 0.1), 2)
KS = np.logspace(-3, 1, 33)


def abm_linear(alpha, k, ics, T=HOR, h=H_STEP):
    """Solve D^alpha y = -k y (Caputo) on [0, T]; ics = [y(0), y'(0), y''(0)] (only ceil(alpha) used)."""
    m = math.ceil(alpha - 1e-12); n_steps = int(round(T / h))
    t = h * np.arange(n_steps + 1)
    taylor = sum(t ** j / math.factorial(j) * ics[j] for j in range(m))
    y = np.zeros(n_steps + 1); y[0] = ics[0]; f = np.zeros(n_steps + 1); f[0] = -k * y[0]
    ga1, ga2 = math.gamma(alpha + 1), math.gamma(alpha + 2)
    for n in range(n_steps):
        j = np.arange(n + 1)
        b = (h ** alpha / alpha) * ((n + 1 - j) ** alpha - (n - j) ** alpha)
        yp = taylor[n + 1] + (b @ f[: n + 1]) / math.gamma(alpha)
        a = np.empty(n + 1)
        a[0] = n ** (alpha + 1) - (n - alpha) * (n + 1) ** alpha
        jj = j[1:]
        a[1:] = (n - jj + 2) ** (alpha + 1) + (n - jj) ** (alpha + 1) - 2 * (n - jj + 1) ** (alpha + 1)
        y[n + 1] = taylor[n + 1] + h ** alpha / ga2 * (-k * yp + a @ f[: n + 1])
        f[n + 1] = -k * y[n + 1]
    del ga1
    keep = np.arange(1, HOR + 1) * int(round(1 / h))
    return y[keep]                                # values at 1..HOR hours


_CACHE = {}


def basis(alpha, k):
    key = (float(alpha), float(k))
    if key not in _CACHE:
        _CACHE[key] = (abm_linear(alpha, k, [1.0, 0.0, 0.0]), abm_linear(alpha, k, [0.0, 1.0, 0.0]))
    return _CACHE[key]


def state(d):
    """Deviation from 24-h mean and recent slope (standardized units per hour) for each target."""
    hist = d["hist_raw"][:, :, TIDX]
    mu = np.nanmean(hist, 1); mu = np.where(np.isfinite(mu), mu, d["last"])
    y0 = d["last"] - mu
    # slope: least squares over observed values in the last 4 hours, 0 if fewer than 2
    w = hist[:, -4:, :]; tt = np.arange(4)[None, :, None] * np.ones_like(w)
    ok = np.isfinite(w); n = ok.sum(1)
    tm = np.where(ok, tt, 0).sum(1) / np.maximum(n, 1); wm = np.where(ok, w, 0).sum(1) / np.maximum(n, 1)
    cov = np.where(ok, (tt - tm[:, None]) * (np.nan_to_num(w) - wm[:, None]), 0).sum(1)
    var = np.where(ok, (tt - tm[:, None]) ** 2, 0).sum(1)
    s = np.where((n >= 2) & (var > 0), cov / np.maximum(var, 1e-9), 0.0)
    return mu, y0, s


def predict(d, params):
    mu, y0, s = state(d)
    out = np.empty((len(mu), HOR, len(TIDX)))
    for j, (al, k) in enumerate(params):
        g0, g1 = basis(al, k)
        out[:, :, j] = mu[:, None, j] + y0[:, None, j] * g0[None] + (s[:, None, j] * g1[None] if al > 1 else 0.0)
    return out, mu


def fit(d, alphas=ALPHAS, ks=KS):
    """Grid search per target; returns [(alpha, k)], and the error surface for reporting."""
    mu, y0, s = state(d)
    params, surf = [], []
    for j in range(len(TIDX)):
        fut = d["fut"][:, :, j]; m = np.isfinite(fut)
        best, err = None, np.full((len(alphas), len(ks)), np.nan)
        for a_i, al in enumerate(alphas):
            for k_i, k in enumerate(ks):
                g0, g1 = basis(al, k)
                pr = mu[:, None, j] + y0[:, None, j] * g0[None] + (s[:, None, j] * g1[None] if al > 1 else 0.0)
                e = np.mean((pr[m] - fut[m]) ** 2); err[a_i, k_i] = e
                if np.isfinite(e) and (best is None or e < best[0]):
                    best = (e, al, k)
        params.append((best[1], best[2])); surf.append(err)
    return params, np.array(surf)
