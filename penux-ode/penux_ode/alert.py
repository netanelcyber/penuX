"""Hourly hypotension early warning: risk score, alert rule and alert-burden evaluation. Research use only.

The alert engine uses the linear mean-reversion ODE, the best model in the cross-validated comparison:
each vital sign relaxes toward its 24-hour mean, dx/dt = -k (x - mu); a logistic model turns the forecast
MAP trajectory into the probability of MAP < 65 mmHg within 6 h. It needs only numpy at run time, and every
alert carries a readable reason (the forecast minimum MAP and when it is expected).

Commands
  evaluate  alert policies on the cross-validated predictions (thresholds chosen on other folds only)
  fit       fit the engine on a whole cohort and save it as JSON
  score     score one patient's recent hourly vitals (CSV with columns hour, HR, MAP, SBP, RR, SpO2, TempC)
"""
from __future__ import annotations
import argparse, json, os
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from .data import VARS
from .windows import make_windows, featurize, hypotension_labels, TARGETS, TIDX, MAP_I, HOR, HIST

HYPO = 65.0


# ---------------------------------------------------------------- evaluation of alert policies
def episodes(X, hours, min_hours=1):
    """Onsets of hypotension: hour with observed MAP < 65 whose previous observed MAP was >= 65.
    With min_hours=2 the next observed hour must also be < 65 (sustained episodes only)."""
    out = []
    for i in range(X.shape[0]):
        m = X[i, : int(hours[i]), MAP_I]; t_obs = np.where(np.isfinite(m))[0]
        for a, b in zip(t_obs[:-1], t_obs[1:]):
            if m[a] >= HYPO and m[b] < HYPO:
                nxt = t_obs[t_obs > b]
                if min_hours == 1 or (len(nxt) and nxt[0] == b + 1 and m[nxt[0]] < HYPO):
                    out.append((i, int(b)))
    return out


def apply_policy(rows, score, thr, refractory):
    """Alert when score >= thr, then stay silent for `refractory` hours in that stay."""
    alert = np.zeros(len(rows), bool); last = {}
    order = np.lexsort((rows[:, 1], rows[:, 0]))
    for k in order:
        i, t = rows[k]
        if np.isfinite(score[k]) and score[k] >= thr and t - last.get(i, -10 ** 9) > refractory:
            alert[k] = True; last[i] = t
    return alert


def evaluate(cohort, res, out, models=("ou", "fde", "mech", "fmech", "pde", "fpde", "lr"), target_sens=(0.6, 0.7, 0.8), refractory=2, min_hours=1):
    X = np.load(cohort + "_X.npy"); meta = pd.read_csv(cohort + "_meta.csv"); hours = meta.hours.values
    O = dict(np.load(os.path.join(res, "oof.npz"))); models = [m for m in models if f"p_{m}" in O]; rows, y, elig, groups = O["rows"], O["y"], O["elig"].astype(bool), O["groups"]
    folds = np.zeros(len(rows), int)
    for f, (_, te) in enumerate(GroupKFold(n_splits=5).split(rows, groups=groups)):
        folds[te] = f
    pos = {(i, t): k for k, (i, t) in enumerate(map(tuple, rows))}
    eps = episodes(X, hours, min_hours)
    patient_days = meta.hours.sum() / 24.0
    results = []
    for m in models:
        p = np.where(elig, O[f"p_{m}"], np.nan)  # score only while MAP is currently >= 65
        for s in target_sens:
            thr = np.zeros(len(rows))
            for f in range(5):  # threshold from the other folds' out-of-sample scores: no peeking at fold f
                o = (folds != f) & elig & (y == 1)
                thr[folds == f] = np.quantile(p[o], 1 - s)
            alert = np.zeros(len(rows), bool)
            for f in range(5):
                k = folds == f
                alert[k] = apply_policy(rows[k], p[k], thr[k][0], refractory)
            ae = alert[elig]; ye = y[elig] > 0
            # episode-level: was there an alert in the 6 h before onset (not counting the onset hour)?
            caught, leads = 0, []
            for i, e in eps:
                hits = [e - t for t in range(max(0, e - HOR), e) if (i, t) in pos and alert[pos[(i, t)]]]
                if hits:
                    caught += 1; leads.append(max(hits))
            # chance baseline: the same number of alerts per stay placed at random eligible hours (20 draws)
            rng = np.random.default_rng(0); rnd = []
            for _ in range(20):
                ra = np.zeros(len(rows), bool)
                for i in np.unique(rows[:, 0]):
                    cand = np.where((rows[:, 0] == i) & elig)[0]; n_al = int(alert[rows[:, 0] == i].sum())
                    if n_al and len(cand):
                        ra[rng.choice(cand, min(n_al, len(cand)), replace=False)] = True
                c = sum(any((i, t) in pos and ra[pos[(i, t)]] for t in range(max(0, e - HOR), e)) for i, e in eps)
                rnd.append(c / max(1, len(eps)))
            results.append({"episode_min_hours": min_hours, "model": m, "chance_episode_sensitivity": float(np.mean(rnd)), "target_sensitivity": s, "threshold_median": float(np.median(thr)),
                            "alerts": int(alert.sum()), "alerts_per_patient_day": float(alert.sum() / patient_days),
                            "window_sensitivity": float((ae & ye).sum() / ye.sum()),
                            "alert_ppv": float((ae & ye).sum() / max(1, ae.sum())),
                            "episodes": len(eps), "episodes_warned": caught,
                            "episode_sensitivity": float(caught / max(1, len(eps))),
                            "median_lead_h": float(np.median(leads)) if leads else None})
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(out, f"table_alert_policies_min{min_hours}h.csv"), index=False)
    return df


# ---------------------------------------------------------------- deployable engine
class AlertEngine:
    def __init__(self, mean, std, k, coef, intercept, threshold, refractory=2):
        self.mean, self.std, self.k = np.asarray(mean), np.asarray(std), np.asarray(k)
        self.coef, self.intercept = np.asarray(coef), float(intercept)
        self.threshold, self.refractory = float(threshold), int(refractory)

    @staticmethod
    def _features(last, mu, age_map, k):
        h = np.arange(1, HOR + 1)
        fc = mu[:, None, :] + (last - mu)[:, None, :] * np.exp(-k[None, None, :] * h[None, :, None])
        return fc, np.stack([fc[:, :, 1].min(1), last[:, 1], mu[:, 1], age_map], 1)

    @classmethod
    def fit(cls, cohort, target_sensitivity=0.7):
        from .train_eval import ou_fit
        X = np.load(cohort + "_X.npy"); meta = pd.read_csv(cohort + "_meta.csv"); hours = meta.hours.values
        D = X.shape[2]; mean = np.nanmean(X.reshape(-1, D), 0); std = np.nanstd(X.reshape(-1, D), 0) + 1e-6
        rows = make_windows(X, hours); y, elig = hypotension_labels(X, hours, rows)
        d = featurize(X, hours, rows, mean, std)
        k = ou_fit(d)
        mu = np.nanmean(d["hist_raw"][:, :, TIDX], 1); mu = np.where(np.isfinite(mu), mu, d["last"])
        _, F = cls._features(d["last"], mu, d["inp"][:, -1, 2 * D + MAP_I], k)
        lr = LogisticRegression(max_iter=2000).fit(F[elig], y[elig])
        p = lr.predict_proba(F[elig])[:, 1]
        thr = float(np.quantile(p[y[elig] == 1], 1 - target_sensitivity))
        return cls(mean[TIDX], std[TIDX], k, lr.coef_[0], lr.intercept_[0], thr)

    def to_json(self, path):
        json.dump({"targets": TARGETS, "mean": self.mean.tolist(), "std": self.std.tolist(), "k_per_hour": self.k.tolist(),
                   "coef": self.coef.tolist(), "intercept": self.intercept, "threshold": self.threshold,
                   "refractory_hours": self.refractory, "note": "Research use only. Not a medical device."},
                  open(path, "w"), indent=1)

    @classmethod
    def from_json(cls, path):
        j = json.load(open(path))
        return cls(j["mean"], j["std"], j["k_per_hour"], j["coef"], j["intercept"], j["threshold"], j["refractory_hours"])

    def score(self, hist: pd.DataFrame):
        """hist: hourly rows (oldest first, up to 24) with columns TARGETS; NaN where not measured.
        Returns a dict with risk, alert flag, forecast and a plain-language reason."""
        h = hist[TARGETS].astype(float).to_numpy()[-HIST:]
        z = (h - self.mean) / self.std
        obs = np.isfinite(z)
        last = np.array([z[obs[:, j], j][-1] if obs[:, j].any() else 0.0 for j in range(len(TARGETS))])
        mu = np.array([np.nanmean(z[:, j]) if obs[:, j].any() else last[j] for j in range(len(TARGETS))])
        map_obs = np.where(obs[:, 1])[0]
        age_map = (len(z) - 1 - map_obs[-1]) / 24.0 if len(map_obs) else 2.0
        fc, F = self._features(last[None], mu[None], np.array([age_map]), self.k)
        risk = float(1 / (1 + np.exp(-(F[0] @ self.coef + self.intercept))))
        fc_map = fc[0, :, 1] * self.std[1] + self.mean[1]
        cur = h[map_obs[-1], 1] if len(map_obs) else np.nan
        scored = np.isfinite(cur) and cur >= HYPO
        t_min = int(np.argmin(fc_map)) + 1
        return {"risk": round(risk, 3), "alert": bool(scored and risk >= self.threshold), "threshold": round(self.threshold, 3),
                "current_map": None if not np.isfinite(cur) else round(float(cur), 1),
                "forecast_map_1_6h": [round(float(v), 1) for v in fc_map],
                "reason": ("MAP already below 65 mmHg: no early warning issued" if not scored else
                           f"Risk {risk:.0%} of MAP < 65 within 6 h; forecast minimum MAP {fc_map.min():.0f} mmHg in {t_min} h")}


def main():
    ap = argparse.ArgumentParser(description="PenuX hypotension early warning (research use only)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("evaluate"); e.add_argument("--cohort", required=True); e.add_argument("--res", required=True); e.add_argument("--out", required=True)
    f = sub.add_parser("fit"); f.add_argument("--cohort", required=True); f.add_argument("--out", required=True); f.add_argument("--sensitivity", type=float, default=0.7)
    s = sub.add_parser("score"); s.add_argument("--model", required=True); s.add_argument("--csv", required=True)
    a = ap.parse_args()
    if a.cmd == "evaluate":
        for mh in (1, 2):
            print(evaluate(a.cohort, a.res, a.out, min_hours=mh).round(3).to_string(index=False))
    elif a.cmd == "fit":
        eng = AlertEngine.fit(a.cohort, a.sensitivity); eng.to_json(a.out); print("saved", a.out, "threshold", round(eng.threshold, 3))
    else:
        print(json.dumps(AlertEngine.from_json(a.model).score(pd.read_csv(a.csv)), indent=1))


if __name__ == "__main__":
    main()
