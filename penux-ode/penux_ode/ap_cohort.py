"""Acute pancreatitis (AP) cohort from MIMIC-IV with hourly time series and Revised Atlanta severity labels.

Research use only. Works on the full credentialed MIMIC-IV (v2.x / v3.x, hosp + icu modules) and, for testing,
on the open MIMIC-IV Clinical Database Demo, which has the same schema. Large tables are read in chunks.

Cohort: hospital admissions with an AP diagnosis code (ICD-9 577.0, ICD-10 K85.*), adults (anchor_age >= 18).
Time zero: hospital admission time. Grid: hourly, first `--hours` hours (default 168 = 7 days).

Organ failure follows the modified Marshall score used by the Revised Atlanta Classification (Banks et al., Gut 2013):
a system has failed when its score is >= 2.
  respiratory     PaO2/FiO2 <= 300 (PaO2 from blood gas, FiO2 from the nearest value in the prior 4 h)
  renal           creatinine >= 1.9 mg/dL (170 umol/L)
  cardiovascular  systolic BP < 90 mmHg in 2 consecutive observed hours, or any vasopressor infusion running
                  (an approximation of "not fluid responsive", which MIMIC does not record directly)
A failure indicator is carried forward from the last measurement for at most 24 h, then counted as unknown.
Labels per admission:
  of_any          any organ failure in the window
  persistent_of   one continuous failure episode (any system) lasting > 48 h  -> severe AP (SAP)
  transient_of    organ failure, none lasting > 48 h                         -> moderately severe at most
  of_onset_h, persistent_from_h   hours from admission
  death_48h_of    died within the window while in organ failure before 48 h could elapse (reported separately;
                  many studies count these as severe, choose explicitly)
Pre-existing chronic kidney disease (ICD-9 585.*, ICD-10 N18.*) is flagged in `ckd_dx`: the Marshall renal score
should then be judged against the patient's baseline, which this rule does not do.
Local complications (necrosis, collections) need imaging reports and are not derived, so mild vs moderately
severe cannot be separated without organ failure; only the SAP / not-SAP split is supported.
"""
from __future__ import annotations
import argparse, gzip, json, os
import numpy as np, pandas as pd
from .data import VARS, RANGES

CHART = {"HR": [220045], "MAP": [220052, 220181], "SBP": [220050, 220179], "RR": [220210, 224690],
         "SpO2": [220277], "TempC": [223762], "TempF": [223761], "FiO2": [223835]}
LABS = {"Lactate": [50813], "Creatinine": [50912], "WBC": [51300, 51301], "Platelets": [51265],
        "Bilirubin": [50885], "PaO2": [50821], "FiO2": [50816], "pH": [50820], "Calcium": [50893], "Hct": [51221]}
VASOPRESSORS = [221906, 221289, 221662, 222315, 221749]  # norepinephrine, epinephrine, dopamine, vasopressin, phenylephrine
EXTRA = ["PaO2", "FiO2", "PF", "pH", "Calcium", "Hct", "Vaso"]
ALL_VARS = VARS + EXTRA
EXTRA_RANGES = {"PaO2": (20, 700), "FiO2": (21, 100), "pH": (6.5, 8.0), "Calcium": (3, 16), "Hct": (10, 70)}
AP_REGEX = r"^(5770|K85)"


def _path(root, *parts):
    p = os.path.join(root, *parts)
    if os.path.exists(p):
        return p
    if os.path.exists(p + ".gz"):
        return p + ".gz"
    raise FileNotFoundError(p)


def _chunks(path, usecols, chunksize=5_000_000):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        for ch in pd.read_csv(f, usecols=usecols, chunksize=chunksize, low_memory=False):
            yield ch


def _small(path, usecols):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return pd.read_csv(f, usecols=usecols, low_memory=False)


def select_admissions(root):
    dx = _small(_path(root, "hosp", "diagnoses_icd.csv"), ["hadm_id", "icd_code", "icd_version"])
    dx["icd_code"] = dx["icd_code"].astype(str).str.strip()
    ap = set(dx.loc[dx["icd_code"].str.match(AP_REGEX), "hadm_id"])
    ckd = set(dx.loc[dx["icd_code"].str.match(r"^(585|N18)"), "hadm_id"])
    adm = _small(_path(root, "hosp", "admissions.csv"), ["subject_id", "hadm_id", "admittime", "dischtime", "deathtime", "hospital_expire_flag"])
    pat = _small(_path(root, "hosp", "patients.csv"), ["subject_id", "anchor_age", "gender"])
    adm = adm[adm["hadm_id"].isin(ap)].merge(pat, on="subject_id", how="left")
    adm = adm[adm["anchor_age"] >= 18].copy()
    adm["ckd_dx"] = adm["hadm_id"].isin(ckd).astype(int)
    for c in ["admittime", "dischtime", "deathtime"]:
        adm[c] = pd.to_datetime(adm[c])
    return adm.reset_index(drop=True)


def collect_events(root, adm, hours):
    hadm = set(adm["hadm_id"]); t0 = dict(zip(adm["hadm_id"], adm["admittime"]))
    i2v_c = {i: v for v, ids in CHART.items() for i in ids}; i2v_l = {i: v for v, ids in LABS.items() for i in ids}
    parts = []
    for name, i2v, cols in [("icu/chartevents.csv", i2v_c, ["hadm_id", "charttime", "itemid", "valuenum"]),
                            ("hosp/labevents.csv", i2v_l, ["hadm_id", "charttime", "itemid", "valuenum"])]:
        for ch in _chunks(_path(root, *name.split("/")), cols):
            ch = ch[ch["hadm_id"].isin(hadm) & ch["itemid"].isin(i2v.keys())].dropna(subset=["valuenum"])
            if len(ch):
                ch = ch.assign(var=ch["itemid"].map(i2v)); parts.append(ch[["hadm_id", "charttime", "var", "valuenum"]])
    ev = pd.concat(parts) if parts else pd.DataFrame(columns=["hadm_id", "charttime", "var", "valuenum"])
    ev["charttime"] = pd.to_datetime(ev["charttime"])
    ev["h"] = ((ev["charttime"] - ev["hadm_id"].map(t0)).dt.total_seconds() // 3600)
    ev = ev[(ev["h"] >= 0) & (ev["h"] < hours)].copy(); ev["h"] = ev["h"].astype(int)
    f = ev["var"] == "TempF"; ev.loc[f, "valuenum"] = (ev.loc[f, "valuenum"] - 32) * 5 / 9; ev.loc[f, "var"] = "TempC"
    f = (ev["var"] == "FiO2") & (ev["valuenum"] <= 1.0); ev.loc[f, "valuenum"] *= 100
    # vasopressor infusions -> hourly flag
    vp = []
    for ch in _chunks(_path(root, "icu", "inputevents.csv"), ["hadm_id", "starttime", "endtime", "itemid"]):
        ch = ch[ch["hadm_id"].isin(hadm) & ch["itemid"].isin(VASOPRESSORS)]
        if len(ch):
            vp.append(ch)
    vaso = pd.concat(vp) if vp else pd.DataFrame(columns=["hadm_id", "starttime", "endtime", "itemid"])
    for c in ["starttime", "endtime"]:
        vaso[c] = pd.to_datetime(vaso[c])
    return ev, vaso


def build_grid(adm, ev, vaso, hours):
    rng = {**RANGES, **EXTRA_RANGES}
    X = np.full((len(adm), hours, len(ALL_VARS)), np.nan)
    idx = {h: i for i, h in enumerate(adm["hadm_id"])}
    ok = ev.apply(lambda r: r["var"] in rng and rng[r["var"]][0] <= r["valuenum"] <= rng[r["var"]][1], axis=1) if len(ev) else []
    ev = ev[ok] if len(ev) else ev
    g = ev.groupby(["hadm_id", "h", "var"])["valuenum"].median().reset_index()
    for r in g.itertuples(index=False):
        X[idx[r.hadm_id], r.h, ALL_VARS.index(r.var)] = r.valuenum
    t0 = dict(zip(adm["hadm_id"], adm["admittime"]))
    vi = ALL_VARS.index("Vaso"); X[:, :, vi] = 0.0
    for r in vaso.itertuples(index=False):
        a = int(max(0, (r.starttime - t0[r.hadm_id]).total_seconds() // 3600))
        b = int(min(hours - 1, (r.endtime - t0[r.hadm_id]).total_seconds() // 3600))
        if b >= a:
            X[idx[r.hadm_id], a:b + 1, vi] = 1.0
    # P/F ratio: PaO2 with the most recent FiO2 in the prior 4 h (no room-air assumption)
    pa, fi, pf = ALL_VARS.index("PaO2"), ALL_VARS.index("FiO2"), ALL_VARS.index("PF")
    for i in range(len(adm)):
        last_f, age = np.nan, 99
        for t in range(hours):
            if np.isfinite(X[i, t, fi]):
                last_f, age = X[i, t, fi], 0
            if np.isfinite(X[i, t, pa]) and age <= 4:
                X[i, t, pf] = X[i, t, pa] / (last_f / 100.0)
            age += 1
    return X


def organ_failure(X, carry=24):
    """Hourly failure state per system: 1 failed, 0 not failed, NaN unknown."""
    n, T, _ = X.shape
    pf = X[:, :, ALL_VARS.index("PF")]; cr = X[:, :, ALL_VARS.index("Creatinine")]
    sbp = X[:, :, ALL_VARS.index("SBP")]; vaso = X[:, :, ALL_VARS.index("Vaso")]
    raw = {"resp": np.where(np.isfinite(pf), (pf <= 300).astype(float), np.nan),
           "renal": np.where(np.isfinite(cr), (cr >= 1.9).astype(float), np.nan)}
    low = np.where(np.isfinite(sbp), (sbp < 90).astype(float), np.nan)
    cv = np.full_like(low, np.nan)
    for i in range(n):
        for t in range(T):
            if vaso[i, t] == 1:
                cv[i, t] = 1.0
            elif np.isfinite(low[i, t]):
                prev = low[i, t - 1] if t > 0 else np.nan
                cv[i, t] = 1.0 if (low[i, t] == 1 and prev == 1) else 0.0
    raw["cardio"] = cv
    out = {}
    for k, a in raw.items():
        b = a.copy()
        for i in range(n):
            last, age = np.nan, carry + 1
            for t in range(T):
                if np.isfinite(a[i, t]):
                    last, age = a[i, t], 0
                elif age <= carry:
                    b[i, t] = last
                age += 1
        out[k] = b
    out["any"] = np.nanmax(np.stack([out["resp"], out["renal"], out["cardio"]]), 0)
    return out


def labels(adm, of, hours):
    rows = []
    t0 = adm["admittime"].values
    for i, r in adm.reset_index(drop=True).iterrows():
        a = of["any"][i]
        failed = np.nan_to_num(a, nan=0.0) == 1
        onset = int(np.argmax(failed)) if failed.any() else None
        # longest continuous run of failure in any system (persistence counted per system, as in Atlanta)
        best, start_best = 0, None
        for k in ("resp", "renal", "cardio"):
            f = np.nan_to_num(of[k][i], nan=0.0) == 1; run = 0
            for t in range(hours):
                run = run + 1 if f[t] else 0
                if run > best:
                    best, start_best = run, t - run + 1
        died_h = None
        if pd.notna(r["deathtime"]):
            died_h = (r["deathtime"] - r["admittime"]).total_seconds() / 3600
        rows.append(dict(hadm_id=int(r["hadm_id"]), subject_id=int(r["subject_id"]), age=int(r["anchor_age"]),
                         gender=r["gender"], ckd_dx=int(r["ckd_dx"]), of_any=int(failed.any()), of_onset_h=onset,
                         longest_of_h=int(best), persistent_of=int(best > 48),
                         persistent_from_h=(start_best if best > 48 else None),
                         transient_of=int(failed.any() and best <= 48),
                         death_48h_of=int(died_h is not None and died_h <= hours and failed.any() and best <= 48),
                         hosp_death=int(r["hospital_expire_flag"]),
                         hours_observed=int(min(hours, np.ceil((r["dischtime"] - r["admittime"]).total_seconds() / 3600)))))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--mimic4", required=True, help="MIMIC-IV root folder containing hosp/ and icu/")
    ap.add_argument("--out", required=True, help="output prefix, e.g. /data/ap_cohort")
    ap.add_argument("--hours", type=int, default=168)
    a = ap.parse_args()
    adm = select_admissions(a.mimic4)
    print(f"AP admissions (adult): {len(adm)} from {adm.subject_id.nunique()} patients", flush=True)
    ev, vaso = collect_events(a.mimic4, adm, a.hours)
    X = build_grid(adm, ev, vaso, a.hours)
    of = organ_failure(X)
    lab = labels(adm, of, a.hours)
    np.save(a.out + "_X.npy", X)
    np.save(a.out + "_of.npy", np.stack([of[k] for k in ("resp", "renal", "cardio", "any")], -1))
    # meta in the format penux_ode.train_eval expects (one row per series), plus the AP labels
    meta = lab.rename(columns={"hadm_id": "stay_id"}).assign(source="mimic-iv-ap", hours=lambda d: d.hours_observed.clip(lower=1))
    meta.to_csv(a.out + "_meta.csv", index=False)
    json.dump({"variables": ALL_VARS, "of_channels": ["resp", "renal", "cardio", "any"], "hours": a.hours},
              open(a.out + "_schema.json", "w"), indent=1)
    s = {"admissions": len(lab), "patients": int(lab.subject_id.nunique()), "of_any": int(lab.of_any.sum()),
         "persistent_of_SAP": int(lab.persistent_of.sum()), "transient_of": int(lab.transient_of.sum()),
         "death_with_of_before_48h": int(lab.death_48h_of.sum()), "hosp_death": int(lab.hosp_death.sum()), "ckd_dx": int(lab.ckd_dx.sum())}
    obs = np.isfinite(X).sum((0, 1)) / max(1, lab.hours_observed.sum())
    s["observed_hour_fraction"] = {v: round(float(o), 3) for v, o in zip(ALL_VARS, obs) if v != "Vaso"}
    print(json.dumps(s, indent=1))


if __name__ == "__main__":
    main()
