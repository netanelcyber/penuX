#!/usr/bin/env bash
# Reproduce every number in the manuscript. Pass the two open MIMIC demo folders.
# Usage: ./run_all.sh <mimic-iv-demo-2.2 dir> <mimic-iii-demo-1.4 dir> <work dir>
set -euo pipefail
M4="$1"; M3="$2"; W="$3"; mkdir -p "$W" results
python3 -m penux_ode.data --mimic4 "$M4" --mimic3 "$M3" --out "$W/cohort"
python3 -m penux_ode.train_eval --cohort "$W/cohort" --out "$W/results_real" --epochs 40 --seeds 3 --models gru,node,mech,hybrid,pde,fde,fnode,fmech,fpde
python3 -m penux_ode.metrics --cohort "$W/cohort" --res "$W/results_real"
python3 -m penux_ode.synthetic --out "$W/results_syn" --sizes 50,200,800 --seeds 3 --kinds gru,mech,node,pde
cp "$W/results_real/metrics.json" "$W/results_real/train_log.json" "$W/results_syn/synthetic_results.json" results/
python3 -m penux_ode.report "$W/results_real" "$W/cohort" results
python3 -m penux_ode.alert evaluate --cohort "$W/cohort" --res "$W/results_real" --out results
python3 -m penux_ode.alert fit --cohort "$W/cohort" --out results/alert_engine_demo.json --sensitivity 0.7
python3 -m penux_ode.risk_horizon --cohort "$W/cohort" --res "$W/results_real" --out results --horizon 3
python3 -m penux_ode.fde_sensitivity "$W/cohort" results/fde_alpha_sensitivity.json
for H in 1 2 6; do python3 -m penux_ode.risk_horizon --cohort "$W/cohort" --res "$W/results_real" --out results --horizon $H; done
python3 -m penux_ode.risk_subhour --cohort "$W/cohort" --res "$W/results_real" --out results --mimic4 "$M4" --mimic3 "$M3"
python3 -m penux_ode.horizon_figure results
