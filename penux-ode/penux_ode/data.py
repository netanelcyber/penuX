"""Build hourly, irregularly-observed ICU time series from the open MIMIC-III/IV demo subsets.

Research use only. Output: values (N, T, D) with NaN for missing, plus static metadata.
"""
from __future__ import annotations
import argparse, gzip, os
import numpy as np
import pandas as pd

VARS = ["HR", "MAP", "SBP", "RR", "SpO2", "TempC", "Lactate", "Creatinine", "WBC", "Platelets", "Bilirubin"]
VITALS = VARS[:6]
CHART_ITEMS = {
    "HR": [211, 220045],
    "MAP": [52, 456, 220052, 220181],
    "SBP": [51, 455, 220050, 220179],
    "RR": [618, 615, 220210, 224690],
    "SpO2": [646, 220277],
    "TempC": [676, 223762],
    "TempF": [678, 223761],
}
LAB_ITEMS = {"Lactate": [50813], "Creatinine": [50912], "WBC": [51300, 51301],
             "Platelets": [51265], "Bilirubin": [50885]}
RANGES = {"HR": (20, 250), "MAP": (20, 200), "SBP": (40, 260), "RR": (3, 70), "SpO2": (50, 100),
          "TempC": (30, 43), "Lactate": (0.2, 30), "Creatinine": (0.1, 20), "WBC": (0.1, 200),
          "Platelets": (1, 1500), "Bilirubin": (0.1, 50)}


def _read(path, cols):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return pd.read_csv(f, usecols=lambda c: c.lower() in cols, low_memory=False)


def _lower(df):
    df.columns = [c.lower() for c in df.columns]
    return df


def load_source(root: str, version: str):
    if version == "iv":
        icu = _lower(_read(os.path.join(root, "icu/icustays.csv"), {"subject_id", "hadm_id", "stay_id", "intime", "outtime"}))
        ch = _lower(_read(os.path.join(root, "icu/chartevents.csv"), {"stay_id", "charttime", "itemid", "valuenum"}))
        lab = _lower(_read(os.path.join(root, "hosp/labevents.csv.gz"), {"hadm_id", "charttime", "itemid", "valuenum"}))
        dx = _lower(_read(os.path.join(root, "hosp/diagnoses_icd.csv.gz"), {"hadm_id", "icd_code"}))
        adm = _lower(_read(os.path.join(root, "hosp/admissions.csv.gz"), {"hadm_id", "hospital_expire_flag"}))
    else:
        icu = _lower(_read(os.path.join(root, "ICUSTAYS.csv"), {"subject_id", "hadm_id", "icustay_id", "intime", "outtime"}))
        icu = icu.rename(columns={"icustay_id": "stay_id"})
        ch = _lower(_read(os.path.join(root, "CHARTEVENTS.csv"), {"icustay_id", "charttime", "itemid", "valuenum"}))
        ch = ch.rename(columns={"icustay_id": "stay_id"})
        lab = _lower(_read(os.path.join(root, "LABEVENTS.csv"), {"hadm_id", "charttime", "itemid", "valuenum"}))
        dx = _lower(_read(os.path.join(root, "DIAGNOSES_ICD.csv"), {"hadm_id", "icd9_code"})).rename(columns={"icd9_code": "icd_code"})
        adm = _lower(_read(os.path.join(root, "ADMISSIONS.csv"), {"hadm_id", "hospital_expire_flag"}))
    return icu, ch, lab, dx, adm


def build(sources, max_hours=240):
    vals, meta = [], []
    for root, version in sources:
        icu, ch, lab, dx, adm = load_source(root, version)
        for df in (icu,):
            df["intime"] = pd.to_datetime(df["intime"]); df["outtime"] = pd.to_datetime(df["outtime"])
        ch = ch.dropna(subset=["valuenum", "stay_id"]); ch["charttime"] = pd.to_datetime(ch["charttime"])
        lab = lab.dropna(subset=["valuenum", "hadm_id"]); lab["charttime"] = pd.to_datetime(lab["charttime"])
        item2var = {i: v for v, ids in CHART_ITEMS.items() for i in ids}
        ch = ch[ch["itemid"].isin(item2var)].copy(); ch["var"] = ch["itemid"].map(item2var)
        f = ch["var"] == "TempF"; ch.loc[f, "valuenum"] = (ch.loc[f, "valuenum"] - 32) * 5 / 9; ch.loc[f, "var"] = "TempC"
        lab2var = {i: v for v, ids in LAB_ITEMS.items() for i in ids}
        lab = lab[lab["itemid"].isin(lab2var)].copy(); lab["var"] = lab["itemid"].map(lab2var)
        dx["icd_code"] = dx["icd_code"].astype(str).str.strip()
        ap_hadm = set(dx.loc[dx["icd_code"].str.match(r"^(5770|K85)"), "hadm_id"])
        died = dict(zip(adm["hadm_id"], adm["hospital_expire_flag"]))
        for _, s in icu.iterrows():
            T = int(min(max_hours, np.ceil((s.outtime - s.intime).total_seconds() / 3600)))
            if T < 12:
                continue
            x = np.full((T, len(VARS)), np.nan)
            e1 = ch[ch["stay_id"] == s.stay_id]
            e2 = lab[(lab["hadm_id"] == s.hadm_id) & (lab["charttime"] >= s.intime) & (lab["charttime"] < s.outtime)]
            for e in (e1, e2):
                if len(e) == 0:
                    continue
                h = ((e["charttime"] - s.intime).dt.total_seconds() // 3600).astype(int)
                ok = (h >= 0) & (h < T)
                g = pd.DataFrame({"h": h[ok], "var": e["var"][ok], "v": e["valuenum"][ok]})
                for (hh, vv), m in g.groupby(["h", "var"])["v"]:
                    lo, hi = RANGES[vv]
                    m = m[(m >= lo) & (m <= hi)]
                    if len(m):
                        x[hh, VARS.index(vv)] = m.median()
            vals.append(x)
            meta.append(dict(source=f"mimic-{version}", subject_id=int(s.subject_id), stay_id=int(s.stay_id),
                             hours=T, ap_dx=int(s.hadm_id in ap_hadm), hosp_death=int(died.get(s.hadm_id, 0))))
    Tm = max(v.shape[0] for v in vals)
    X = np.full((len(vals), Tm, len(VARS)), np.nan)
    for i, v in enumerate(vals):
        X[i, : v.shape[0]] = v
    return X, pd.DataFrame(meta)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mimic4", required=True); ap.add_argument("--mimic3", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    X, meta = build([(a.mimic4, "iv"), (a.mimic3, "iii")])
    np.save(a.out + "_X.npy", X); meta.to_csv(a.out + "_meta.csv", index=False)
    obs = np.isfinite(X)
    print("stays", len(meta), "subjects", meta.subject_id.nunique(), "AP stays", meta.ap_dx.sum(), "deaths", meta.hosp_death.sum())
    print("hours total", int(meta.hours.sum()))
    for j, v in enumerate(VARS):
        print(f"{v:11s} observed-hour fraction {obs[..., j].sum() / meta.hours.sum():.3f}")
