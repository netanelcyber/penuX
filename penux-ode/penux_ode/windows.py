"""Turn hourly ICU series into (history, future) prediction windows. Research use only."""
from __future__ import annotations
import numpy as np
from .data import VARS

TARGETS = ["HR", "MAP", "SBP", "RR", "SpO2", "TempC"]
TIDX = [VARS.index(v) for v in TARGETS]
MAP_I = VARS.index("MAP")
HIST, HOR = 24, 6


def make_windows(X, hours, min_t=5):
    """X: (N, Tmax, D) raw with NaN. Returns dict of arrays, one row per (stay, hour t)."""
    rows = []
    for i in range(X.shape[0]):
        for t in range(min_t, int(hours[i]) - 1):
            rows.append((i, t))
    rows = np.array(rows)
    return rows


def featurize(X, hours, rows, mean, std):
    N, Tm, D = X.shape
    Z = (X - mean) / std
    mask = np.isfinite(Z).astype(np.float32)
    ff = np.zeros_like(Z); since = np.zeros_like(Z)
    for i in range(N):
        last = np.zeros(D); age = np.full(D, 48.0); seen = np.zeros(D, bool)
        for t in range(int(hours[i])):
            o = mask[i, t] > 0
            last[o] = Z[i, t, o]; age[o] = 0; seen |= o
            ff[i, t] = np.where(seen, last, 0.0); since[i, t] = np.minimum(age, 48.0)
            age = age + 1
    pad = HIST
    Zp = np.pad(Z, ((0, 0), (pad, HOR), (0, 0)), constant_values=np.nan)
    ffp = np.pad(ff, ((0, 0), (pad, HOR), (0, 0)))
    sp = np.pad(since, ((0, 0), (pad, HOR), (0, 0)), constant_values=48.0)
    mp = np.pad(mask, ((0, 0), (pad, HOR), (0, 0)))
    ii, tt = rows[:, 0], rows[:, 1] + pad
    hidx = tt[:, None] + np.arange(-HIST + 1, 1)[None, :]
    fidx = tt[:, None] + np.arange(1, HOR + 1)[None, :]
    inp = np.concatenate([ffp[ii[:, None], hidx], mp[ii[:, None], hidx], sp[ii[:, None], hidx] / 24.0], -1)
    fut = Zp[ii[:, None], fidx][:, :, TIDX]
    # valid future must also lie inside the stay
    inside = (rows[:, 1][:, None] + np.arange(1, HOR + 1)[None, :]) < hours[ii][:, None]
    fut = np.where(inside[..., None], fut, np.nan)
    last = ffp[ii, tt][:, TIDX]
    return dict(inp=inp.astype(np.float32), fut=fut.astype(np.float32), last=last.astype(np.float32),
                hist_raw=Zp[ii[:, None], hidx].astype(np.float32))


def hypotension_labels(X, hours, rows):
    """y=1 if any observed MAP<65 in (t, t+6]; eligible if a MAP>=65 was observed at t or t-1,
    none <65 in [t-1, t], and >=1 MAP observation in (t, t+6] within the stay."""
    m = X[..., MAP_I]
    y = np.zeros(len(rows), np.float32); elig = np.zeros(len(rows), bool)
    for k, (i, t) in enumerate(rows):
        now = m[i, max(0, t - 1): t + 1]; now = now[np.isfinite(now)]
        fut = m[i, t + 1: min(int(hours[i]), t + 1 + HOR)]; fut = fut[np.isfinite(fut)]
        if len(now) and (now >= 65).all() and len(fut):
            elig[k] = True; y[k] = float((fut < 65).any())
    return y, elig
