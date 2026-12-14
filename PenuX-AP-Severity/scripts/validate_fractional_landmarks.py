"""Research-only half-hour SAP landmark validation; no clinical deployment.
Input CSV: patient_id, minute, severe, onset_minute, and explicit numeric features.
minute must be availability time relative to admission; onset_minute is organ
failure onset (blank for non-events). One row per patient per 30-minute grid.
Only patients with complete observed history through each landmark are included.
Labels must be independently adjudicated persistent organ failure (>48h).
"""
import argparse
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (fbeta_score, roc_auc_score, average_precision_score,
                             brier_score_loss, log_loss, confusion_matrix)

def fractional(x, alpha):
    # Truncated causal Grunwald-Letnikov derivative, time measured in hours.
    w = np.ones(x.shape[1])
    for k in range(1, len(w)):
        w[k] = w[k-1] * (k-1-alpha)/k
    return np.concatenate([x[:, -1, :],
        np.einsum('k,nkf->nf', w, x[:, ::-1, :]) / (0.5**alpha)], axis=1)

def model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))

def cv(y, seed):
    n = min(5, int(np.bincount(y, minlength=2).min()))
    if n < 2:
        raise ValueError('Insufficient outcome classes for cross-validation')
    return StratifiedKFold(n_splits=n, shuffle=True, random_state=seed)

def choose_threshold(y, p, min_specificity):
    # An exploratory operating constraint, not a clinically approved target.
    candidates = np.r_[np.arange(0, 101)/100, np.nextafter(1.0, np.inf)]
    best = None
    for threshold in candidates:
        pred = p >= threshold
        specificity = float((~pred[y == 0]).mean())
        if specificity < min_specificity:
            continue
        candidate = (fbeta_score(y, pred, beta=4, zero_division=0),
                     specificity, float(threshold))
        if best is None or candidate > best:
            best = candidate
    if best is None:
        raise ValueError('No threshold meets the exploratory specificity constraint')
    return best[2]

def metrics(y, p, threshold):
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(n=len(y), events=int(y.sum()), threshold=threshold,
        tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn),
        f4=fbeta_score(y,pred,beta=4,zero_division=0),
        auroc=roc_auc_score(y,p), auprc=average_precision_score(y,p),
        brier=brier_score_loss(y,p), log_loss=log_loss(y,p,labels=[0,1]),
        sensitivity=float(tp/(tp+fn)), specificity=float(tn/(tn+fp)))

def evaluate(x, y, min_specificity=0.5):
    results = []
    for train, test in cv(y, 42).split(x,y):
        yt = y[train]
        inner = list(cv(yt, 43).split(x[train], yt))
        best, best_p = None, None
        # Select alpha by proper probabilistic loss, not F4.
        for a in np.arange(75,601)/100:
            z = fractional(x[train], a)
            p = cross_val_predict(model(), z, yt, cv=inner,
                                  method='predict_proba')[:,1]
            candidate = (log_loss(yt,p,labels=[0,1]), abs(a-1), float(a))
            if best is None or candidate < best:
                best, best_p = candidate, p
        loss, _, a = best
        threshold = choose_threshold(yt, best_p, min_specificity)
        fitted = model().fit(fractional(x[train],a),yt)
        p = fitted.predict_proba(fractional(x[test],a))[:,1]
        # Same patient split and tuning protocol for the current-value baseline.
        static_x = x[:, -1, :]
        static_p = cross_val_predict(model(), static_x[train], yt,
                                     cv=inner, method='predict_proba')[:,1]
        static_threshold = choose_threshold(yt, static_p, min_specificity)
        static_model = model().fit(static_x[train], yt)
        static_test = static_model.predict_proba(static_x[test])[:,1]
        baseline = metrics(y[test], static_test, static_threshold)
        result = metrics(y[test], p, threshold)
        result.update(alpha=a, inner_log_loss=float(loss),
                      static_baseline=baseline,
                      all_positive_f4=float(17*y[test].sum()/
                          (17*y[test].sum() + (y[test]==0).sum())))
        results.append(result)
    return results

def run(df, features, min_specificity=0.5):
    if not 0 < min_specificity <= 1:
        raise ValueError('min_specificity must be in (0, 1]')
    reserved = {'patient_id','minute','severe','onset_minute'}
    if not features or reserved.intersection(features) or len(set(features))!=len(features):
        raise ValueError('Explicit unique pre-outcome features required')
    if df[['patient_id','minute','severe']].isna().any().any():
        raise ValueError('Missing identifiers, times or labels')
    if not df.severe.isin([0,1]).all() or not df.minute.isin(range(0,721,30)).all():
        raise ValueError('Expected binary labels and 0-720 minute grid')
    if df.duplicated(['patient_id','minute']).any():
        raise ValueError('Duplicate patient/time rows')
    if (df.groupby('patient_id').severe.nunique()!=1).any():
        raise ValueError('Inconsistent patient outcomes')
    if (df.groupby('patient_id').onset_minute.nunique(dropna=False)!=1).any():
        raise ValueError('Inconsistent onset timestamps')
    if df.loc[df.severe==1,'onset_minute'].isna().any():
        raise ValueError('Positive cases require adjudicated onset time')
    report=[]
    for t in range(30,721,30):
        xs,ys=[],[]
        for _,g in df.groupby('patient_id'):
            g=g.sort_values('minute')
            onset=g.onset_minute.iloc[0]
            if pd.notna(onset) and onset<=t:
                continue
            h=g[g.minute<=t]
            if list(h.minute)!=list(range(0,t+1,30)):
                continue
            x=h[features].to_numpy(dtype=float)
            if not np.isfinite(x).all():
                continue
            xs.append(x); ys.append(int(g.severe.iloc[0]))
        row=dict(minute=t,n=len(ys),events=sum(ys))
        if min(sum(ys),len(ys)-sum(ys))<5:
            row.update(status='insufficient_data')
        else:
            folds=evaluate(np.asarray(xs),np.asarray(ys),min_specificity)
            row.update(status='internal_validation_only',folds=folds,
                alpha_values=[f['alpha'] for f in folds],
                static_mean={k:float(np.mean([f['static_baseline'][k] for f in folds])) for k in
                ['f4','auroc','auprc','brier','log_loss','sensitivity','specificity']},
                mean={k:float(np.mean([f[k] for f in folds])) for k in
                ['f4','auroc','auprc','brier','log_loss','sensitivity','specificity']})
        report.append(row)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',required=True)
    p.add_argument('--features',nargs='+',required=True)
    p.add_argument('--output',required=True)
    p.add_argument('--min-specificity',type=float,default=0.5,
                   help='Exploratory inner-CV operating constraint; not clinically approved')
    a=p.parse_args()
    report=run(pd.read_csv(a.data),a.features,a.min_specificity)
    with open(a.output,'w') as f:
        json.dump({'status':'research_only','alpha_selection':'inner_cv_log_loss',
                   'threshold_selection':'inner_cv_f4_with_minimum_specificity',
                   'min_specificity_exploratory':a.min_specificity,
                   'landmarks':report},f,indent=2,allow_nan=False)
