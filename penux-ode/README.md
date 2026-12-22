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
25 minutes on 4 CPU cores.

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
