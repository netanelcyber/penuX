# PenuX-SAP Stage I Observational Cohort Study Protocol

**Version 1.3 — Proposed research protocol, 6 December 2026 (objectives clarification)**
**Project lead:** Netanel Stern, independent researcher and developer, PenuX
**Contact:** nsh531@gmail.com
**Status:** AI-assisted draft for clinical, statistical and institutional review. No confirmed clinical PI, ethics approval, registered study, participating sites or clinical validation. Not for clinical use.

This consolidated proposal incorporates the 5 December 2026 baseline-risk amendment and the version 1.2 scientific correction. Version 1.3 narrows the primary research question, defines a proposed primary prediction landmark and clarifies the estimands in response to clinical feedback requesting clearer justification, hypothesis and aims. Earlier versions are preserved in Git history. This is a proposed refinement, not an approved amendment or external adviser endorsement.

## 1. Background and scientific rationale

Acute pancreatitis (AP) is a common cause of emergency hospital admission. Iannuzzi et al. (2022) reported a pooled annual increase in incidence of 3.07% (95% CI 2.30–3.84%) over 1961–2016; this historical trend is not a current local incidence or admission-risk estimate. Severe AP (SAP), defined by the Revised Atlanta Classification as persistent organ failure lasting more than 48 hours, is associated with substantial morbidity, mortality and critical-care burden. Its frequency varies with eligibility, case mix, referral patterns and outcome ascertainment.

Existing prognostic scores (BISAP, APACHE II, Ranson and Glasgow-Imrie) provide useful information at different times. A 2026 systematic review of 92 cohorts (65,942 participants) found no evidence that one of these four scores was superior overall. Performance varied with assessment timing and studies had risk-of-bias concerns. This motivates time-matched comparisons, not a claim of PenuX superiority.

PenuX investigates whether routine early physiological and laboratory data provide reproducible prognostic information. The original exploratory public-data analysis of 722 records has a positive-class mapping issue requiring correction and verification. Overlapping public cohorts are not independent validation. Previous class-dependent metrics are not evidence of SAP-specific performance. No independent external or prospective validation or clinical benefit has been established. The clinical problem is uncertainty during early assessment, when clinicians must identify patients who may need closer observation, escalation or transfer before the eventual duration of organ failure is known. The specific research gap is not a lack of machine-learning architectures: it is whether an independently evaluated, time-locked model can yield interpretable changes in risk at a prespecified operating point while making the missed-case burden and uncertainty explicit. The proposed contribution is the combination of a representative historical prior, external likelihood-ratio estimation and matched-time comparisons with existing scores; its added value is a question to be tested, not an assertion of novelty or superiority. The study will not test whether acting on a prediction improves outcomes.

## 2. Research question, hypothesis and objectives

**Research question (PICO-style):** Among consecutive eligible adults admitted with AP, alive and under observation at six hours after index admission and without already established SAP, does a frozen model using routine physiological and laboratory information available by that landmark provide informative likelihood ratios for persistent organ failure lasting >48 hours during the index episode, when tested in a genuinely independent cohort? The six-hour landmark is a proposed design choice, subject to feasibility and clinical review, not an adviser-specified requirement. The comparator for the primary hypothesis is an uninformative classification; existing clinical scores are secondary head-to-head comparators.

**Primary hypothesis (proposed):** At one prespecified threshold, the model will yield LR+ > 1 and LR− < 1 in the independent six-hour landmark cohort. The corresponding null of no jointly informative result is LR+ ≤ 1 or LR− ≥ 1. Report both estimates with 95% uncertainty intervals; concordant intervals excluding 1 in the expected directions support the narrow information hypothesis, not clinical usefulness. Clinically meaningful LR margins, acceptable residual risk, maximum missed-case burden and the threshold-selection/testing rules must be agreed and locked in the development phase before independent evaluation.

**Primary objective:** Estimate the paired positive and negative likelihood ratios (LR+, LR−) at one frozen operating threshold in the independent retrospective six-hour landmark cohort, using adjudicated SAP as the reference outcome. Report the corresponding 2×2 counts, sensitivity/specificity, absolute and proportional missed SAP cases, and post-test risks for positive and negative classifications under representative historical local and pooled baseline risks, with 95% uncertainty intervals. Explicitly quantify residual SAP risk after a negative classification; if the local/pooled prior or LR is not defensible, mark the derived risk unavailable. Report the eligible cohort, model coverage and unclassifiable patients separately. This is an estimation-focused external validation, not a clinical rule-out or triage trial.

**Secondary objectives:**
1. Estimate historical baseline SAP risk for the same eligible population, landmark and outcome horizon at each centre and across centres, and quantify how local versus pooled priors change derived post-test risks under explicit LR transportability assumptions.
2. Evaluate calibration (intercept, slope, calibration curves and Brier score), discrimination (AUROC, AUPRC), PPV/NPV and decision-curve net benefit over clinically reviewed risk thresholds; decision curves are model-based estimates, not proof of improved care.
3. Compare the frozen PenuX model with BISAP, APACHE II, Ranson and Glasgow-Imrie when data allow, using the same patients and information available at matched assessment times. Scores requiring later information are assessed only at their valid later landmarks; report paired differences and uncertainty without a cross-study superiority claim.
4. Assess heterogeneity by centre, relevant aetiology/comorbidity and other prespecified subgroups, missingness, coverage, and explanation stability; report limitations where event counts are sparse.
5. Evaluate separate admission-only (if operationally feasible) and 24-hour landmark analyses as secondary analyses, each with its own at-risk population, historical prior and model specification. Do not select the primary landmark or threshold based on independent outcomes.

**Outside the primary scope:** predicting infected pancreatic necrosis or sepsis, and deciding when to start antibiotics, drain or debride as part of the step-up approach, require separately defined longitudinal endpoints, treatment timing, predictors (including procalcitonin if available), clinical governance and protocols. These are future research questions, not outcomes or clinical claims of this SAP validation.

## 3. Study design and sequence

Stage 0A: verify positive class (SAP=1), outcome definition, public data provenance, units, timing, duplication and missingness; correct and rerun exploratory analyses.
Stage 0B: develop and optimise on sufficiently large suitable data; freeze model, code, preprocessing, candidate predictor list, threshold and analysis plan.
Stage I-A: independent retrospective external validation with separate historical baseline cohorts.
Stage I-B: consider prospective observational silent-mode validation only after feasibility, clinical/statistical review and site approvals. No treating clinician receives model outputs; usual care remains unchanged. No clinical intervention or deployment is authorised.

## 4. Population and endpoint

Consecutive eligible adult (≥18 years) AP admissions meeting at least two Revised Atlanta diagnostic criteria: characteristic pain, pancreatic enzymes ≥3 times upper normal limit, or characteristic imaging. Prespecify eligibility/exclusions, transfer, readmission and symptom-onset rules, and report cohort flow and case mix. Do not exclude missing predictor records silently; report coverage.

SAP is persistent organ failure >48 hours, modified Marshall score ≥2 in respiratory, renal or cardiovascular systems. Assess onset and duration longitudinally, including transfer follow-up when available. Distinguish established SAP, new-onset and persisting dysfunction. Early deaths and unascertainable outcomes are not automatically non-SAP; prespecify competing-event and missing-outcome analyses.

Time zero is index admission. The proposed primary landmark is T0+6 hours: use only measurements and results actually available by that time (not retrospectively backdated results); the target is persistent organ failure >48 hours adjudicated during the index episode, including dysfunction already present but not yet known to be persistent at the landmark. Patients already known to meet SAP criteria at the landmark are outside that prediction risk set and reported separately. Report deaths, discharges, transfers or unavailable observation before the landmark as separate cohort-flow categories, not as non-SAP by default. Secondary admission-only and 24-hour analyses use their own eligible risk sets, predictors, frozen model specifications and matched historical priors. If the primary landmark is infeasible, any change requires a documented amendment before examining independent evaluation outcomes.

## 5. Historical baseline risk

For site h and landmark-specific eligible population, p_h = k_h/n_h, where k_h is confirmed SAP and n_h consecutive eligible historical admissions with ascertainable outcomes. Historical calendar windows precede and are disjoint in time and patients from independent evaluation. No class balancing, enrichment or subjective individual estimate is allowed for prevalence estimation.

Report events, denominators, screened/excluded/missing cases, dates, eligibility, case mix, outcome ascertainment and 95% Wilson intervals. Report local and pooled historical estimates (total events / total ascertainable eligible admissions), site heterogeneity and sensitivity to missing outcomes. Prefer a representative local estimate when adequately precise; proposed Wilson width ≤6 percentage points, subject to review. If inadequate, consider a relevant pooled historical estimate if defensible; otherwise mark unavailable. Hierarchical shrinkage, if used, is prespecified separately as exploratory.

Illustrative historical sample sizes for ±3 percentage points: n≈1.96²p(1−p)/0.03², about 385, 545, 683, 801 for assumed risks 10%, 15%, 20%, 25%. Verify Wilson width, missingness and clustering. These are not independent-validation sample sizes or measured site risks.

## 6. Data sources and variables

Public data are exploratory development sources only after label/provenance audit. Potential sources: institution-approved aggregate historical counts, independent retrospective EHR data and subsequently prospective observational records. Document site, period, population, predictor availability, units, timestamps and outcome ascertainment.

Candidate routine clinical and lab predictors include demographics, vital signs, inflammation, renal/metabolic/hepatic and haematological measurements. Appendix A retains candidate mappings, not a frozen model specification. Document measurement timing relative to treatment. Fit preprocessing and imputation on development data only; prespecify missingness handling and report model coverage. Collect modified Marshall components longitudinally, death/discharge/transfer and clinical complications separately. Collect comparator scores at actual assessment times, and relevant aetiology/comorbidity. No extra tests or changes to care are proposed.

## 7. Model freeze and silent-mode operation

Record model/version hash, source data, positive class, features and units, fixed preprocessing, primary six-hour landmark (or a documented pre-evaluation amendment), one primary operating threshold and analysis plan before independent evaluation. Select the threshold using development data only under agreed miss-rate/residual-risk constraints, and document the criterion and uncertainty; no numeric threshold is asserted in this draft. Research output withheld from treating staff; outcome adjudication blinded to predictions where feasible. Use approved research environments and pseudonymisation, not public patient-facing tools. No real patient data may be entered into public demos.

## 8. Analysis and reporting

For the primary six-hour landmark and single frozen threshold, report 2×2 counts TP/FP/TN/FN, the primary paired estimands LR+ = sensitivity/(1−specificity), LR− = (1−sensitivity)/specificity, and absolute FN and FN/(TP+FN). Report unclassifiable patients and all eligible SAP cases separately; no model classification is not a negative result. Post-test risk = p×LR/(1−p+p×LR), using representative historical priors and applicable LRs. Report 95% uncertainty intervals propagating prior and LR uncertainty; prespecify zero-cell treatment and non-estimable ratios. Report site-specific LRs, transportability assumptions, absolute missed SAP cases and residual negative-result risk. Do not multiply an already calibrated probability by an LR derived from the same evidence.

Secondary measures are specified in Section 2. Compare scores at matched time points on the same patients where feasible; no cross-study superiority claim. Account for clustering/repeat admissions and missing predictors/outcomes; use suitable interval estimation or patient/site-aware bootstrap. No threshold tuning, recalibration or selection using primary independent test outcomes. Any adaptation requires a separate evaluation. Explanations do not establish causal effects.

## 9. Independent validation sample size and progression

Determine sample size separately from the historical-prior calculation, using expected event frequency, desired precision of both LRs, calibration, discrimination and net benefit, clustering, coverage and missingness. The largest justified requirement governs. At assumed 25% risk, 180 admissions imply about 45 SAP cases, not 80. The old 180/220 target and AUC-only progression gate are withdrawn as sufficient criteria. Numeric margins, acceptable miss rate and formal analysis plan require clinical/biostatistical agreement before validation. No clinical deployment is implied by positive retrospective results.

## 10. Governance and collaboration

Request institution-approved aggregate feasibility counts first; no patient-level data are requested by this public protocol. Any hospital data processing requires site clinical PI, ethics/IRB, privacy and data-use approvals, agreed access/retention controls and appropriate consent or waiver. No public data release, compliance certification or regulatory exemption is asserted. Welcome clinicians, fellows and statistical collaborators; agree roles and authorship based on actual contributions, not automatic co-authorship or commercial commitment.

Milestones are conditional: protocol review, audit and freeze, site approvals and sample-size agreement, independent retrospective evaluation, dissemination of results including negative findings, and decision whether to pursue prospective silent-mode study. Record deviations and report per applicable TRIPOD guidance.

## 11. References and version history

- Revised Atlanta classification: https://doi.org/10.1136/gutjnl-2012-302779
- Iannuzzi et al., global incidence trends, 2022: https://pubmed.ncbi.nlm.nih.gov/34571026/
- Prognostic-score systematic review and meta-analysis, 2026: https://pubmed.ncbi.nlm.nih.gov/42815294/
- External-validation methodology and sample-size planning: https://doi.org/10.1136/bmj-2023-074820 and https://doi.org/10.1136/bmj-2023-074821
- TRIPOD reporting: https://www.tripod-statement.org/
- Original exploratory preprint, 23 June 2026, not peer-reviewed and requiring label-direction correction: https://doi.org/10.64898/2026.06.20.26356146

- 1.0 — June 2026 original proposal (historical).
- 1.1 — 5 December 2026 proposed baseline-risk and LR amendment.
- 1.2 — 6 December 2026 consolidated draft, expanded rationale and explicit hypothesis/aims, reconciled methodology.
- 1.3 — 6 December 2026 proposed clarification: focused primary question, proposed six-hour landmark, paired LR estimands at one frozen threshold, secondary objectives and explicit separation of future step-up research.

Public summary: https://penux.uk/protocol-baseline-risk.html

## Appendix A — PenuX Input Feature Mapping

| PenuX Feature Name | Common EHR Label | Units | LOINC Code |
|-------------------|-----------------|-------|-----------|
| CRP | C-reactive protein | mg/L | 1988-5 |
| WBC | White blood cell count | ×10⁹/L | 6690-2 |
| Neutrophil % | Neutrophils/100 leukocytes | % | 770-8 |
| AMY | Amylase | U/L | 1798-8 |
| ALT | Alanine aminotransferase | U/L | 1742-6 |
| Cr | Creatinine | μmol/L | 2160-0 |
| Ca | Calcium, total | mmol/L | 17861-6 |
| ALB | Albumin | g/L | 1751-7 |
| GLU | Glucose | mmol/L | 2345-7 |
| LDH | Lactate dehydrogenase | U/L | 2532-0 |
| PLT | Platelet count | ×10⁹/L | 777-3 |
| INR | International normalised ratio | ratio | 6301-6 |
| TG | Triglycerides | mmol/L | 2571-8 |
| Na⁺ | Sodium | mmol/L | 2951-2 |
| K⁺ | Potassium | mmol/L | 2823-3 |

*Historical candidate feature mappings; verify units and applicability before model freeze.*

---

## Appendix B — RAC 2012 Severity Classification

| Category | Criteria |
|----------|---------|
| **Mild AP** | No organ failure, no local or systemic complications |
| **Moderately Severe AP** | Transient organ failure (<48 h) and/or local or systemic complications without persistent organ failure |
| **Severe AP (SAP)** | Persistent organ failure (>48 h) — single or multi-organ |

*Organ failure assessed by Modified Marshall Scoring System (respiratory, renal, cardiovascular).*

---

*This document is a research protocol and does not constitute clinical guidance. PenuX is an investigational system not approved for clinical use.*

