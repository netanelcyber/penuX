import numpy as np, pandas as pd
from penux_ode.ap_cohort import ALL_VARS, organ_failure, labels


def _grid(T=100):
    X = np.full((1, T, len(ALL_VARS)), np.nan); X[:, :, ALL_VARS.index("Vaso")] = 0
    return X


def _adm():
    t = pd.Timestamp("2150-01-01")
    return pd.DataFrame([dict(hadm_id=1, subject_id=1, anchor_age=60, gender="F", ckd_dx=0, admittime=t,
                              dischtime=t + pd.Timedelta(hours=100), deathtime=pd.NaT, hospital_expire_flag=0)])


def test_persistent_renal_failure_is_sap():
    X = _grid(); c = ALL_VARS.index("Creatinine")
    for t in (0, 20, 40, 60): X[0, t, c] = 2.5      # daily-ish, carried forward <= 24 h
    lab = labels(_adm(), organ_failure(X), 100).iloc[0]
    assert lab.persistent_of == 1 and lab.longest_of_h == 85  # hours 0..84: last value at 60 carried 24 h and lab.of_onset_h == 0


def test_short_hypotension_is_transient_and_single_low_reading_is_not_failure():
    X = _grid(); s = ALL_VARS.index("SBP")
    X[0, :, s] = 110; X[0, 10, s] = 80                # single low reading: no failure
    X[0, 50:53, s] = 85                               # two+ consecutive low hours: failure, short
    of = organ_failure(X)
    assert of["cardio"][0, 10] == 0 and of["cardio"][0, 51] == 1
    lab = labels(_adm(), of, 100).iloc[0]
    assert lab.transient_of == 1 and lab.persistent_of == 0
