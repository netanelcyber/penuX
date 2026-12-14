# PenuX Hybrid clinical benchmark protocol (research only)

Status: implementation for internal, retrospective landmark comparisons; no clinical fit, external validation, or production deployment.

## Model and endpoint
The endpoint is independently adjudicated SAP (persistent organ failure >48 h under revised Atlanta). This implementation targets progression in the narrower risk set with no documented organ failure at or before the landmark; it is not a severity classifier for all admissions. Adjudicate all outcomes, competing events, and follow-up before analysis; the script assumes complete ascertainment and one independent admission per patient. The data must not be LNN's static 24-hour table. Use an institution-approved de-identified longitudinal cohort.

The experimental model jointly estimates logistic coefficients on the eight current lab values, their Caputo memory states, and ASAP, mPASS-1, BISAP, NEWS, SOFA and NEWS-Calcium. This is joint feature fusion, not a separately fitted stacking model. The original PenuX, static nonlinear model, ODE, FDE and hybrid are compared on identical patients. The memory equation is D^alpha m = k(x-m), m(0)=x(0). The implicit Caputo L1 discretization has backward Euler at alpha=1 (not the earlier RK4 simulation). Alpha .75–1.00 in steps of .01 and k in {.1,.35,1} are chosen by inner CV log loss. k has units hours^(-alpha). C=1 and the exploratory inner sensitivity target .95 are fixed.

## Data contract
One row per pseudonymous patient per half hour, minute=availability relative to admission (0,30,...), with patient_id, minute, severe (0 or 1), onset_minute (first adjudicated onset of ANY organ failure, blank if none), wbc, creatinine, calcium, glucose, ldh, albumin, crp, hematocrit. Harmonize units, audit clinical ranges and missing values before use. A lab history may contain only results available by each timestamp; no retrospective interpolation, future-derived features, or invented normal values. No raw records should be uploaded to GitHub.

Required risk-oriented scores (higher=worse): asap, mpass1, bisap, news, sofa, news_calcium, sirs, apache2, haps_risk (0=harmless,1=non-harmless), pass. Use the original scoring specification with all required components, provenance, and availability times independently verified. No score formulas are inferred or imputed by this script. Never substitute zero for an unobserved component. NEWS and NEWS2 are distinct. mPASS-1 excludes morphine-equivalent dose. PASS/mPASS depend on activity and organ failure, not merely a lab panel. For the progression risk set, adjudicate organ failure onset consistently.

Optional benchmarks: ranson, glasgow, apas, panc3, qsofa, jss, pop, mpass2, mpass3, mpass4, news2, mews, ctsi, mctsi, balthazar, epic, epim. Each must be genuinely available by the landmark; omit scores inappropriate for the window. BISAP/APACHE II before 24 h, PASS/mPASS before their original measurement window, and Ranson/Glasgow before full assessment are explicitly abbreviated research versions, not validated original versions. Do not use a later complete score at an earlier landmark. Imaging benchmarks are optional and must not trigger new imaging. Compare full original scores only when the proper time window is observed; compare each optional score on a separately declared common risk set, not different denominators. Missing values cause complete-case exclusion for ALL models at that landmark; report exclusions and investigate selection bias. This complete-case design is a first benchmark, not the final missing-data protocol.

## Execution
```bash
python scripts/validate_hybrid_benchmarks.py --data /approved/local/longitudinal.csv --output /approved/local/hybrid_report.json --landmarks 360 720 --attest-availability-and-adjudication
```
For example, add --benchmarks news2 mews when available. Each landmark uses the same stratified patient-level 5 outer / 3 inner folds for all included models; model scaling, alpha/k selection, monotonic score calibration and threshold choice use training only. At each landmark report the number included, events, excluded by reason, AUROC, AUPRC, Brier, log loss, sensitivity, specificity, confusion counts, PPV/NPV, LR+/LR-, F1/F2/F4. Raw score discrimination is separate from out-of-fold isotonic probability estimates; thresholds are exploratory, calibrated inner-CV thresholds. Paired 95% percentile intervals compare hybrid probabilities to raw score rankings (and other PenuX OOF predictions) on fixed OOF predictions; these intervals omit model-refitting uncertainty and do not establish superiority. No independent external validation; freeze model and threshold before separate evaluation. Same-site repeated admissions, center effects, informative measurement times, missingness, and competing events need an explicit approved statistical plan. No automatic clinical recommendation or API change.

## Primary methodological references
- Banks et al., Revised Atlanta Classification (2012 consensus): https://doi.org/10.1136/gutjnl-2012-302779
- ASAP development/validation: https://pubmed.ncbi.nlm.nih.gov/35404887/
- PASS/mPASS international study (mPASS-1): https://pubmed.ncbi.nlm.nih.gov/34543736/
- Dynamic PASS trajectories: https://pmc.ncbi.nlm.nih.gov/articles/PMC9058811/
- NEWS/NEWS-Calcium: https://doi.org/10.1186/s12876-025-04288-x
- BISAP: https://doi.org/10.1136/gut.2008.152702
- APACHE II: https://pubmed.ncbi.nlm.nih.gov/3928249/
