# penux_ode — differential-equation models for PenuX

> RESEARCH USE ONLY. Not a medical device. Not validated for patient care.

New module for the PenuX platform (github.com/netanelcyber/penux). It adds ordinary-differential-equation
(ODE) models for short-horizon forecasting of ICU physiology and early warning of hypotension, plus a
simulation study of persistent organ dysfunction (the Revised Atlanta definition of severe acute pancreatitis).

## Models (`penux_ode/models.py`, JAX)
| key | model |
|---|---|
| `ou` | linear mean-reversion ODE, dx/dt = -k (x - mu), one decay rate per variable (closed form) |
| `gru` | discrete-time GRU baseline |
| `node` | latent neural ODE, dz/dt = MLP(z), RK4 |
| `mech` | mechanistic latent ODE: insult P, inflammation N, damage D, anti-inflammation C (after Reynolds et al. 2006), patient-specific rate constants inferred from the last 24 h |
| `hybrid` | `mech` + small neural correction + 2 free states (universal differential equation) |
| `pde` | latent advection-diffusion-reaction PDE over a "time since stimulus" coordinate (McKendrick-von Foerster transport with dispersion), method of lines + RK4 |

Why a PDE over time-since-stimulus and not over space: bedside vital signs have no spatial dimension, so a
reaction-diffusion model in space cannot be fitted to them. The second dimension here is the age of each
stimulus, which gives a distributed, dispersing delay between what happened and how physiology responds.

All neural models share one GRU history encoder, so differences come from the dynamics.

## Data
Only the open MIMIC-IV Clinical Database Demo 2.2 and MIMIC-III Clinical Database Demo 1.4 (ODbL), already
in the PenuX repository. 268 ICU stays, 195 patients. Processed arrays are not committed.
The PhysioNet/CinC 2019 sepsis set could not be downloaded from the environment used for this work.

## Reproduce
```bash
pip install -r requirements.txt
./run_all.sh <mimic-iv-demo-2.2 dir> <mimic-iii-demo-1.4 dir> /tmp/penux_ode_work
python -m pytest tests
```
Results land in `results/` (metrics.json, synthetic_results.json, tables, figures). One full run takes about
35 minutes on 4 CPU cores.

## Acute pancreatitis cohort from full MIMIC-IV (`penux_ode/ap_cohort.py`)
Ready for when credentialed MIMIC-IV access is available. Selects adult admissions coded for acute pancreatitis
(ICD-9 577.0, ICD-10 K85.*), builds a 7-day hourly grid from admission (vitals, labs, PaO2/FiO2, vasopressors) and
labels organ failure by the modified Marshall score: persistent (> 48 h, severe AP) vs transient. Reads the large
tables in chunks. Tested on the MIMIC-IV demo (8 AP admissions: 2 persistent, 1 transient organ failure).
```bash
python -m penux_ode.ap_cohort --mimic4 /path/to/mimiciv/3.1 --out /data/ap_cohort
```
Outputs `_X.npy` (admissions x hours x variables), `_of.npy` (hourly organ-failure state per system), `_meta.csv`
(labels, CKD flag) and `_schema.json`. Known approximations are listed in the module docstring.

## Hourly hypotension early warning (`penux_ode/alert.py`)
Scores each hour with the linear mean-reversion ODE plus a logistic layer and alerts when the 6-hour risk of
MAP < 65 mmHg passes a threshold, staying silent for 2 h after an alert. No alert is issued while MAP is already
below 65. Every alert carries a readable reason (risk and forecast minimum MAP).
```bash
python -m penux_ode.alert evaluate --cohort <work>/cohort --res <work>/results_real --out results
python -m penux_ode.alert fit --cohort <work>/cohort --out results/alert_engine_demo.json --sensitivity 0.7
python -m penux_ode.alert score --model results/alert_engine_demo.json --csv examples/synthetic_patient.csv
```
Cross-validated alert burden on the demo cohort (thresholds chosen on the other folds only), threshold set for
70% sensitivity, sustained episodes (2+ observed hours below 65):

| Model | Alerts per patient-day | Alert PPV | Episodes warned in the prior 6 h | Same number of random alerts | Median lead |
|---|---|---|---|---|---|
| Linear mean-reversion ODE | 2.85 | 0.48 | 70.9% | 51.2% | 4 h |
| Mechanistic latent ODE | 2.79 | 0.47 | 67.3% | 51.1% | 4 h |
| Latent advection-diffusion PDE | 2.79 | 0.47 | 68.7% | 52.0% | 4 h |
| Logistic regression | 2.92 | 0.45 | 66.9% | 51.6% | 4 h |

Hypotension is frequent in this cohort (17.5% of observed hours), so random alerts at the same rate already catch
about half of all episodes; the model adds about 20 percentage points. The mean-reversion forecast pulls MAP back
toward its 24-hour mean, so the engine does not extrapolate a falling trend: its alerts are driven mainly by a low
current MAP relative to recent values. `results/alert_engine_demo.json` is fitted on the demo cohort and is for
demonstration only. `examples/synthetic_patient.csv` is invented data.
