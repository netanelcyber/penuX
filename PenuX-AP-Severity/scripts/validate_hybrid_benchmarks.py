"""Research-only paired landmark comparison. No clinical deployment.
Scores must be computed and audited upstream, as of the stated landmark.
Do not use static LNN records or synthetic replacements for missing scores.
"""
import argparse
import json
import math
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
    log_loss, roc_curve, confusion_matrix, fbeta_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer

LABS = ["wbc", "creatinine", "calcium", "glucose", "ldh",
        "albumin", "crp", "hematocrit"]
HYBRID = ["asap", "mpass1", "bisap", "news", "sofa", "news_calcium"]
PRIMARY = HYBRID + ["sirs", "apache2", "haps_risk", "pass"]
OPTIONAL = ["ranson", "glasgow", "apas", "panc3", "qsofa", "jss", "pop",
            "mpass2", "mpass3", "mpass4", "news2", "mews",
            "ctsi", "mctsi", "balthazar", "epic", "epim"]
# All scores must be risk-oriented (higher = worse), with HAPS encoded as 1=non-harmless.
# Full 24/48 h versions are NEVER allowed at earlier landmarks.
RESERVED = ["patient_id", "minute", "severe", "onset_minute"]

def memory(x, alpha, k, dt=0.5):
    """Implicit Caputo L1, m(0)=x(0); alpha=1 is backward Euler ODE."""
    if not (0 < alpha <= 1 and k > 0 and dt > 0):
        raise ValueError("Invalid memory parameters")
    m = np.empty_like(x, dtype=float)
    m[:, 0] = x[:, 0]
    q = k * math.gamma(2-alpha) * dt**alpha
    a = np.ones(x.shape[1]) if alpha == 1 else np.diff(
        np.arange(x.shape[1]+1, dtype=float)**(1-alpha))
    if alpha == 1:
        a[1:] = 0
    for n in range(1, x.shape[1]):
        history = np.zeros_like(m[:, 0])
        for j in range(1, n):
            history += a[j] * (m[:, n-j] - m[:, n-j-1])
        m[:, n] = (m[:, n-1] - history + q*x[:, n])/(1+q)
    return m[:, -1]

def hinges(z):
    return np.concatenate([z, np.maximum(z, 0), np.maximum(-z, 0)], axis=1)

def estimator(nonlinear):
    steps = [StandardScaler()]
    if nonlinear:
        steps.append(FunctionTransformer(hinges, validate=True))
    steps.append(LogisticRegression(C=1.0, max_iter=2000))
    return make_pipeline(*steps)

def operating_threshold(y, p, target):
    fpr, tpr, thresholds = roc_curve(y, p, drop_intermediate=False)
    ok = np.flatnonzero((tpr >= target-1e-12) & np.isfinite(thresholds))
    if not len(ok):
        raise ValueError("No inner operating point")
    i = min(ok, key=lambda j: (fpr[j], -tpr[j], -thresholds[j]))
    return float(thresholds[i])

def performance(y, p, pred):
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    se, sp = tp/(tp+fn), tn/(tn+fp)
    return dict(auroc=float(roc_auc_score(y, p)),
        auprc=float(average_precision_score(y, p)),
        brier=float(brier_score_loss(y, p)),
        log_loss=float(log_loss(y, p, labels=[0, 1])),
        sensitivity=se, specificity=sp, tp=tp, fp=fp, tn=tn, fn=fn,
        ppv=tp/(tp+fp) if tp+fp else None,
        npv=tn/(tn+fn) if tn+fn else None,
        lr_plus=se/(1-sp) if sp < 1 else None,
        lr_minus=(1-se)/sp if sp > 0 else None,
        **{f"f{b}":float(fbeta_score(y, pred, beta=b, zero_division=0))
           for b in (1, 2, 4)})

def evaluate(x, s, y, names, alphas, rates, target, boot=1000):
    """All models share the same patients, outer/inner folds, and target."""
    if min(np.bincount(y, minlength=2)) < 5:
        raise ValueError("Need at least five records in each outcome class")
    keys = ["penux_logistic", "penux_nonlinear", "penux_ode", "penux_fde",
            "penux_hybrid"] + names
    p = {k:np.full(len(y), np.nan) for k in keys}
    pred = {k:np.zeros(len(y), dtype=bool) for k in keys}
    folds = []
    current = x[:, -1]
    hybrid_scores = s[:, [names.index(k) for k in HYBRID]]
    # Feature construction is per-patient and causal; scaling is inside each fit.
    mem = {(float(a), float(k)):memory(x, float(a), float(k))
           for a in sorted(set(alphas)|{1.0}) for k in rates}
    outer = StratifiedKFold(5, shuffle=True, random_state=42)
    for f, (tr, te) in enumerate(outer.split(x, y)):
        yt = y[tr]
        inner = list(StratifiedKFold(3, shuffle=True, random_state=100+f)
                     .split(x[tr], yt))
        selected = {}
        for key in keys[:5]:
            if key in ("penux_logistic", "penux_nonlinear"):
                candidates = [(None, None, current)]
            else:
                candidates = []
                for (a, k), m in mem.items():
                    if key == "penux_ode" and a != 1:
                        continue
                    z = np.concatenate([current, m], axis=1)
                    if key == "penux_hybrid":
                        z = np.concatenate([z, hybrid_scores], axis=1)
                    candidates.append((a, k, z))
            best = None
            for a, k, z in candidates:
                model = estimator(key != "penux_logistic")
                q = cross_val_predict(model, z[tr], yt, cv=inner,
                                      method="predict_proba")[:, 1]
                loss = float(log_loss(yt, q, labels=[0, 1]))
                order = (loss, abs(a-1) if a is not None else 0,
                         k if k is not None else 0)
                if best is None or order < best[0]:
                    best = (order, a, k, z, q)
            _, a, k, z, q = best
            model = estimator(key != "penux_logistic").fit(z[tr], yt)
            p[key][te] = model.predict_proba(z[te])[:, 1]
            threshold = operating_threshold(yt, q, target)
            pred[key][te] = p[key][te] >= threshold
            selected[key] = dict(alpha=a, k=k, threshold=threshold)
        for j, key in enumerate(names):
            # Preserve raw score discrimination separately. Calibrate each score
            # monotonically using real training labels, never outer test labels.
            q = np.empty(len(tr))
            for it, iv in inner:
                cal = IsotonicRegression(out_of_bounds="clip", y_min=1e-6,
                                         y_max=1-1e-6)
                q[iv] = cal.fit(s[tr[it], j], yt[it]).predict(s[tr[iv], j])
            cal = IsotonicRegression(out_of_bounds="clip", y_min=1e-6,
                                     y_max=1-1e-6)
            p[key][te] = cal.fit(s[tr, j], yt).predict(s[te, j])
            threshold = operating_threshold(yt, q, target)
            pred[key][te] = p[key][te] >= threshold
            selected[key] = dict(calibrated_threshold=threshold)
        folds.append(dict(fold=f+1, n=len(te), events=int(y[te].sum()),
                          selected=selected))
    out = {key:performance(y, p[key], pred[key]) for key in keys}
    # Raw discrimination of the original risk-oriented score, without calibration.
    for j, key in enumerate(names):
        out[key]["raw_score_auroc"] = float(roc_auc_score(y, s[:, j]))
        out[key]["raw_score_auprc"] = float(average_precision_score(y, s[:, j]))
    # Paired fixed-OOF bootstrap: conditional intervals, not full refitting uncertainty.
    rng = np.random.default_rng(1729)
    pos, neg = np.flatnonzero(y==1), np.flatnonzero(y==0)
    rank = {key:(s[:, names.index(key)] if key in names else p[key])
            for key in keys}
    delta = {key:[] for key in keys if key != "penux_hybrid"}
    aucs = {key:[] for key in keys}
    for _ in range(boot):
        ix = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        auc = {key:roc_auc_score(y[ix], q[ix]) for key, q in rank.items()}
        for key in keys:
            aucs[key].append(auc[key])
            if key != "penux_hybrid":
                delta[key].append(auc["penux_hybrid"]-auc[key])
    for key in keys:
        point = float(roc_auc_score(y, rank[key]))
        out[key]["comparison_auroc"] = point
        out[key]["comparison_auroc_ci95"] = np.percentile(aucs[key], [2.5, 97.5]).tolist()
        if key != "penux_hybrid":
            out[key]["hybrid_minus_comparator_auroc"] = (
                float(roc_auc_score(y, p["penux_hybrid"]))-point)
            out[key]["paired_delta_ci95"] = np.percentile(delta[key], [2.5, 97.5]).tolist()
    return dict(models=out, folds=folds)

def run(df, names, landmarks, alphas, rates, target=0.95, boot=1000):
    if len(set(names)) != len(names) or not set(PRIMARY).issubset(names):
        raise ValueError("Provide all primary scores without duplicates")
    if not set(names).issubset(PRIMARY+OPTIONAL):
        raise ValueError("Unknown comparator column")
    if not 0 < target <= 1 or boot < 1:
        raise ValueError("Invalid target or bootstrap count")
    need = RESERVED + LABS + names
    if not set(need).issubset(df):
        raise ValueError("Missing columns: "+str(sorted(set(need)-set(df))))
    df = df[need].copy()
    if df[["patient_id", "minute", "severe"]].isna().any().any():
        raise ValueError("Missing identity/time/outcome")
    if not df.severe.isin([0, 1]).all() or not df.minute.isin(range(0,1441,30)).all():
        raise ValueError("Invalid binary outcome or half-hour grid")
    if df.duplicated(["patient_id", "minute"]).any():
        raise ValueError("Duplicate patient/time")
    g = df.groupby("patient_id", sort=False)
    if (g.severe.nunique()!=1).any() or (g.onset_minute.nunique(dropna=False)!=1).any():
        raise ValueError("Inconsistent outcome or organ-failure onset")
    onset = pd.to_numeric(df.onset_minute, errors="raise")
    if not np.isfinite(onset.dropna()).all():
        raise ValueError("Invalid onset")
    if df.loc[df.severe==1,"onset_minute"].isna().any():
        raise ValueError("SAP outcome requires adjudicated organ-failure onset")
    if any(t not in range(30,1441,30) for t in landmarks):
        raise ValueError("Invalid landmark")
    report = []
    for t in landmarks:
        xs, ss, ys = [], [], []
        excluded = dict(no_landmark_or_grid=0, prior_organ_failure=0, incomplete=0)
        for _, a in g:
            a = a.sort_values("minute")
            onset = a.onset_minute.iloc[0]
            if pd.notna(onset) and float(onset) <= t:
                excluded["prior_organ_failure"] += 1
                continue
            h = a[a.minute<=t]
            if list(h.minute) != list(range(0,t+1,30)):
                excluded["no_landmark_or_grid"] += 1
                continue
            x = h[LABS].to_numpy(dtype=float)
            s = h[names].iloc[-1].to_numpy(dtype=float)
            if not np.isfinite(x).all() or not np.isfinite(s).all():
                excluded["incomplete"] += 1
                continue
            xs.append(x)
            ss.append(s)
            ys.append(int(a.severe.iloc[0]))
        row = dict(minute=t, n=len(ys), events=sum(ys), excluded=excluded)
        if min(sum(ys),len(ys)-sum(ys)) < 5:
            row["status"] = "insufficient_complete_matched_data"
        else:
            row.update(evaluate(np.asarray(xs), np.asarray(ss), np.asarray(ys),
                names, alphas, rates, target, boot))
            row["status"] = "internal_exploratory_only"
        report.append(row)
    return report

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--landmarks", type=int, nargs="+", default=[360,720])
    ap.add_argument("--benchmarks", nargs="*", choices=OPTIONAL, default=[])
    ap.add_argument("--target", type=float, default=.95)
    ap.add_argument("--attest-availability-and-adjudication", action="store_true",
                    help="Confirm upstream time/score/outcome audit; code cannot prove this")
    args = ap.parse_args()
    if not args.attest_availability_and_adjudication:
        ap.error("Upstream clinical score availability and outcome adjudication audit required")
    result = run(pd.read_csv(args.data), PRIMARY+args.benchmarks,
                 args.landmarks, np.arange(75,101)/100, [.1,.35,1.0], args.target)
    with open(args.output,"w") as f:
        json.dump(dict(status="research_only", target=args.target,
            score_versions="as_of_landmark; abbreviated versions are exploratory",
            bootstrap="paired fixed-OOF stratified percentile; conditional, no refit",
            risk_set="no documented organ failure at or before each landmark",
            landmarks=result), f, indent=2, allow_nan=False)
