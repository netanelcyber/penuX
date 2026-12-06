# PenuX-SAP Stage I Observational Cohort Study Protocol

**Version 1.2 — Proposed research protocol, 6 December 2026**
**Project lead:** Netanel Stern, independent researcher and developer, PenuX
**Contact:** nsh531@gmail.com
**Status:** AI-assisted draft for clinical, statistical and institutional review. No confirmed clinical PI, ethics approval, registered study, participating sites or clinical validation. Not for clinical use.

This consolidated proposal incorporates the 5 December 2026 baseline-risk amendment and expands the scientific rationale, hypothesis and objectives. Versions 1.0 and 1.1 are preserved in Git history; this proposal replaces conflicting earlier draft wording, not any approved protocol. No external adviser endorsement is implied.

## 1. Background and scientific rationale

Acute pancreatitis (AP) is a common cause of emergency hospital admission. Iannuzzi et al. (2022) reported a pooled annual increase in incidence of 3.07% (95% CI 2.30–3.84%) over 1961–2016; this historical trend is not a current local incidence or admission-risk estimate. Severe AP (SAP), defined by the Revised Atlanta Classification as persistent organ failure lasting more than 48 hours, is associated with substantial morbidity, mortality and critical-care burden. Its frequency varies with eligibility, case mix, referral patterns and outcome ascertainment.

Existing prognostic scores (BISAP, APACHE II, Ranson and Glasgow-Imrie) provide useful information at different times. A 2026 systematic review of 92 cohorts (65,942 participants) found no evidence that one of these four scores was superior overall. Performance varied with assessment timing and studies had risk-of-bias concerns. This motivates time-matched comparisons, not a claim of PenuX superiority.

PenuX investigates whether routine early physiological and laboratory data provide reproducible prognostic information. The original exploratory public-data analysis of 722 records has a positive-class mapping issue requiring correction and verification. Overlapping public cohorts are not independent validation. Previous class-dependent metrics are not evidence of SAP-specific performance. No independent external or prospective validation or clinical benefit has been established. The key research gap is the need for representative baseline risks, likelihood ratios, calibration and uncertainty to quantify the implications of false negatives and false positives.

## 2. Research hypothesis and aims

**Primary hypothesis (proposed):** In an independent representative cohort of eligible adult AP admissions, a frozen model using only information available at a prespecified early prediction landmark provides prognostic information about persistent organ failure lasting more than 48 hours, compared with an uninformative classification (LR+ = LR− = 1). The directional expectation is LR+ > 1 and LR− < 1. Clinical usefulness is not established by this hypothesis; clinically acceptable miss rates, residual risk, operating thresholds, margins and formal testing rules require agreement and prespecification before independent evaluation.

**Primary aim:** estimate LR+, LR−, post-test probabilities using representative historical local and pooled baseline risks, and absolute missed SAP cases, with 95% uncertainty intervals and 2×2 counts at frozen operating points in an independent cohort. Admission and 24-hour landmark analyses must use their respective at-risk populations; select the primary landmark before evaluation.

**Secondary aims:** assess calibration (intercept, slope, curves, Brier score), AUROC/AUPRC, sensitivity, specificity, PPV/NPV, coverage and decision-curve net benefit; compare conventional scores at matched information times on the same cohort; examine site/subgroup heterogeneity, data completeness and explanation stability. Sepsis prediction and interventional decisions are separate research questions.

## 3. Study design and sequence

Stage 0A: verify positive class (SAP=1), outcome definition, public data provenance, units, timing, duplication and missingness; correct and rerun exploratory analyses.
Stage 0B: develop and optimise on sufficiently large suitable data; freeze model, code, preprocessing, candidate predictor list, threshold and analysis plan.
Stage I-A: independent retrospective external validation with separate historical baseline cohorts.
Stage I-B: consider prospective observational silent-mode validation only after feasibility, clinical/statistical review and site approvals. No treating clinician receives model outputs; usual care remains unchanged. No clinical intervention or deployment is authorised.

## 4. Population and endpoint

Consecutive eligible adult (≥18 years) AP admissions meeting at least two Revised Atlanta diagnostic criteria: characteristic pain, pancreatic enzymes ≥3 times upper normal limit, or characteristic imaging. Prespecify eligibility/exclusions, transfer, readmission and symptom-onset rules, and report cohort flow and case mix. Do not exclude missing predictor records silently; report coverage.

SAP is persistent organ failure >48 hours, modified Marshall score ≥2 in respiratory, renal or cardiovascular systems. Assess onset and duration longitudinally, including transfer follow-up when available. Distinguish established SAP, new-onset and persisting dysfunction. Early deaths and unascertainable outcomes are not automatically non-SAP; prespecify competing-event and missing-outcome analyses.

Time zero is index admission; define the early prediction landmark and operational measurement window before analysis (candidate: first six hours, pending review). Separately assess a 24-hour landmark with its own at-risk population. Exclude already established SAP from the relevant prediction risk set and report its frequency. Only data available at the landmark may be used.

## 5. Historical baseline risk

For site h and landmark-specific eligible population, p_h = k_h/n_h, where k_h is confirmed SAP and n_h consecutive eligible historical admissions with ascertainable outcomes. Historical calendar windows precede and are disjoint in time and patients from independent evaluation. No class balancing, enrichment or subjective individual estimate is allowed for prevalence estimation.

Report events, denominators, screened/excluded/missing cases, dates, eligibility, case mix, outcome ascertainment and 95% Wilson intervals. Report local and pooled historical estimates (total events / total ascertainable eligible admissions), site heterogeneity and sensitivity to missing outcomes. Prefer a representative local estimate when adequately precise; proposed Wilson width ≤6 percentage points, subject to review. If inadequate, consider a relevant pooled historical estimate if defensible; otherwise mark unavailable. Hierarchical shrinkage, if used, is prespecified separately as exploratory.

Illustrative historical sample sizes for ±3 percentage points: n≈1.96²p(1−p)/0.03², about 385, 545, 683, 801 for assumed risks 10%, 15%, 20%, 25%. Verify Wilson width, missingness and clustering. These are not independent-validation sample sizes or measured site risks.

## 6. Data sources and variables

Public data are exploratory development sources only after label/provenance audit. Potential sources: institution-approved aggregate historical counts, independent retrospective EHR data and subsequently prospective observational records. Document site, period, population, predictor availability, units, timestamps and outcome ascertainment.

Candidate routine clinical and lab predictors include demographics, vital signs, inflammation, renal/metabolic/hepatic and haematological measurements. Appendix A retains candidate mappings, not a frozen model specification. Document measurement timing relative to treatment. Fit preprocessing and imputation on development data only; prespecify missingness handling and report model coverage. Collect modified Marshall components longitudinally, death/discharge/transfer and clinical complications separately. Collect comparator scores at actual assessment times, and relevant aetiology/comorbidity. No extra tests or changes to care are proposed.

## 7. Model freeze and silent-mode operation

Record model/version hash, source data, positive class, features and units, fixed preprocessing, landmark, threshold and analysis plan before independent evaluation. Research output withheld from treating staff; outcome adjudication blinded to predictions where feasible. Use approved research environments and pseudonymisation, not public patient-facing tools. No real patient data may be entered into public demos.

## 8. Analysis and reporting

Report 2×2 counts TP/FP/TN/FN and LR+ = sensitivity/(1−specificity), LR− = (1−sensitivity)/specificity. Post-test risk = p×LR/(1−p+p×LR), using representative historical priors and applicable LRs. Report 95% uncertainty intervals propagating prior and LR uncertainty; prespecify zero-cell treatment and non-estimable ratios. Report site-specific LRs, transportability assumptions, absolute missed SAP cases and residual negative-result risk. Do not multiply an already calibrated probability by an LR derived from the same evidence.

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

