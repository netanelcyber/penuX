# PenuX deterioration ODE/PDE research model

**Investigational; real-data-only training planned. No clinical performance or fitted parameters yet.**
This branch extends the clinical-benchmark research branch without changing production. No patient data, simulated cases or trained artifact is included.

## Clinical estimands

Use the Revised Atlanta endpoint (persistent organ failure >48 h; DOI https://doi.org/10.1136/gutjnl-2012-302779). A clinical review must determine Modified Marshall organ failure, onset and resolution, persistence, discharge, competing death and follow-up. This first-episode model estimates first organ failure and first episode reaching the persistent-failure boundary. It does not yet cover recurrent episodes or every clinical presentation of SAP; initial model eligibility and sensitivity analyses must address that limitation. Death before 48 h is explicitly a competing event in this mathematical endpoint; clinically review how early deaths should be classified.

## Equations

For a person still in hospital without first organ failure, p0' = -(lambda_OF+lambda_death+lambda_discharge)p0.
For active first failure, q(t,a) is probability density by duration a in hours: partial_t q + partial_a q = -(mu_recovery+mu_death+mu_discharge) q. Boundary q(t,0)=lambda_OF(t)p0(t). Persistent failure cumulative incidence derivative is q(t,48); in a continuous model 48-hour boundary crossing represents persistence beyond 48 hours (exact-boundary recovery and censoring need adjudication). The model treats first SAP, prior recovery, discharge and death as absorbing outcomes for this first-episode estimand, not as a full disease course.

Each cause-specific log rate is linear in available laboratory values, causal memories and slopes, log(1+admission hour), and for the active failure state log(1+failure age). Feature scaling and ridge regularization are fitted on training exposure only. Eight eligible labs: WBC, creatinine, calcium, glucose, LDH, albumin, CRP and hematocrit. Memory equation dm/dt=k(x-m); memoryUpdate solves the constant-input step exactly. Upstream feature engineering must use previous and current available observations only; hold latest available values between observed result times, with explicit missingness/staleness policies; no future measurements, backfill or synthetic imputation. k selection is not implemented here; pre-specify or tune inside training folds.

Fit each cause with a piecewise-exponential exposure likelihood, sum_i [exposure_i exp(eta_i) - event_i eta_i] + lambda/2 ||beta||^2 (intercept unpenalized). This conditions on observed exposure and available covariates. The script fits a supplied training partition only; it is not itself a nested validation driver. At least 20 distinct event patients per state/cause are a software guard, NOT sufficient sample size for a 24-feature model. Use clinical/statistical sample-size planning, shrinkage, and independent evaluation before drawing conclusions.

## Numerical solver and forecast assumptions

Piecewise-constant competing hazard solution for p0, with characteristic transport of failure-age probability mass and exact survival over each step at the evaluated hazard. New failure entrants are placed at the step midpoint; age-dependent/time-dependent rates are evaluated at midpoints. Default internal step 0.125 h, reporting every 0.5 h. Check convergence under grid refinement. For an already active failure, supply adjudicated onset age below 48 h. The supplied fittedRates callback holds observed lab features fixed over the prediction horizon; this is a conditional fixed-covariate scenario, not prediction of future laboratory values. Do not feed observed future data into forecasts. No automatic treatment recommendations.

## Approved local data contract and commands

JSON input (do not upload patient data to GitHub): attest_real_data_and_temporal_outcome_audit=true, features (explicit subset of the allowed feature list), intervals (audited real exposure records). Each interval: patient_id (pseudonymous string; one independent admission), start_hour, exposure_hours, age_hours (0 if no failure), state (no_failure or active_failure), event (none, censored, state-specific transition, or sap_boundary at 48 h), features (numeric pre-interval available values). Rows must be contiguous within a patient; terminal events end the trajectory; onset changes state. Verify measurement availability, complete outcome ascertainment, competing events and interval construction upstream; the attestation is not proof. Do not silently interpret missing predictors as normal.

Run from project root:
```bash
node scripts/deterioration_ode_pde.mjs --self-test
node scripts/deterioration_ode_pde.mjs /approved/local/training.json /approved/local/model.json
```

## Validation plan (not yet performed)

Patient-grouped outer folds; tune feature list, memory rates and ridge penalty exclusively in inner folds. At 0.5-hour landmarks, compare cumulative incidence of first failure at 0.5, 1, 2, 4, 6, 12 and 24 h and persistent failure over sufficient follow-up (e.g. 72/96 h); account for censoring and competing events. Distinguish risk sets with and without established failure. Report competing-risk time-dependent AUC, Brier score (IPCW when appropriate), calibration and uncertainty, missed events and false alarms using prespecified thresholds, paired comparisons to static and simpler survival baselines. First-failure incidence cannot be relabeled as SAP incidence. Freeze model and protocol before independent multicenter external validation.

LNN and MultiML are static, with no verified measurement availability/onset times. The repository MIMIC demo diagnosis audit found 3 AP admissions in 3 MIMIC-III demo subjects and 8 admissions in 4 MIMIC-IV demo subjects; datasets may overlap and discharge diagnosis does not prove admission-time eligibility. These are not an adequate clinical training cohort. Full MIMIC access and clinical outcome adjudication, or an approved hospital cohort, are needed. No clinical AUC, sensitivity, optimal alpha, or optimal k is inferred.

## Software checks

Analytical rate fixtures verify the memory equation, zero rates, competing-risk incidence, conservation, 48-hour boundary survival, PDE flux and grid refinement. These are numerical tests, not simulated patient cohorts and not clinical evidence. Training routine has not been exercised on an eligible clinical dataset.
