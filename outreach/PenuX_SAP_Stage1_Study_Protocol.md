# PenuX-SAP Stage I Observational Cohort Study Protocol

**Version 1.4 — Proposed research protocol, 26 December 2026 (direct-admission and interhospital-transfer amendment; draft for approval)**
**Project lead:** Netanel Stern, independent researcher and developer, PenuX
**Contact:** nsh531@gmail.com
**Status:** AI-assisted draft for clinical, statistical and institutional review. No confirmed clinical PI, ethics approval, registered study, participating sites or clinical validation. Not for clinical use.

This consolidated proposal incorporates the 5 December 2026 baseline-risk amendment and the version 1.2 scientific correction. Version 1.3 narrows the primary research question, defines a proposed primary prediction landmark and clarifies the estimands in response to clinical feedback requesting clearer justification, hypothesis and aims. Earlier versions are preserved in Git history. Version 1.4 incorporates the research-design recommendation received on 24 December 2026 to restrict primary validation to direct admissions, analyse interhospital transfers separately and record symptom onset to first hospital admission in all cases. The project lead accepted these principles on 25 December. The operational definitions and analysis rules below are proposed implementation choices requiring clinical and statistical agreement; this is not an approved amendment or external adviser endorsement. No institution has committed to participation.

## 1. Background and scientific rationale

Acute pancreatitis (AP) is a common cause of emergency hospital admission. Iannuzzi et al. (2022) reported a pooled annual increase in incidence of 3.07% (95% CI 2.30–3.84%) over 1961–2016; this historical trend is not a current local incidence or admission-risk estimate. Severe AP (SAP), defined by the Revised Atlanta Classification as persistent organ failure lasting more than 48 hours, is associated with substantial morbidity, mortality and critical-care burden. Its frequency varies with eligibility, case mix, referral patterns and outcome ascertainment.

Existing prognostic scores (BISAP, APACHE II, Ranson and Glasgow-Imrie) provide useful information at different times. A 2026 systematic review of 92 cohorts (65,942 participants) found no evidence that one of these four scores was superior overall. Performance varied with assessment timing and studies had risk-of-bias concerns. This motivates time-matched comparisons, not a claim of PenuX superiority.

PenuX investigates whether routine early physiological and laboratory data provide reproducible prognostic information. The original exploratory public-data analysis of 722 records has a positive-class mapping issue requiring correction and verification. Overlapping public cohorts are not independent validation. Previous class-dependent metrics are not evidence of SAP-specific performance. No independent external or prospective validation or clinical benefit has been established. The clinical problem is uncertainty during early assessment, when clinicians must identify patients who may need closer observation, escalation or transfer before the eventual duration of organ failure is known. The specific research gap is not a lack of machine-learning architectures: it is whether an independently evaluated, time-locked model can yield interpretable changes in risk at a prespecified operating point while making the missed-case burden and uncertainty explicit. The proposed contribution is the combination of a representative historical prior, external likelihood-ratio estimation and matched-time comparisons with existing scores; its added value is a question to be tested, not an assertion of novelty or superiority. The study will not test whether acting on a prediction improves outcomes. Interhospital transfer can select patients with greater severity or a different disease stage, established organ failure and previous treatment. Restricting the primary population to first hospital presentations reduces these sources of spectrum and timing bias but does not eliminate selection bias or heterogeneity; it limits generalisability to that population. Transfers remain an important separate transportability question.

## 2. Research question, hypothesis and objectives

**Research question (PICO-style):** Among consecutive eligible adults directly admitted with AP to a study hospital as the first hospital presentation for the index episode, alive and under observation there at six hours after first hospital arrival and without already established SAP, does a frozen model using routine physiological and laboratory information available by that landmark provide informative likelihood ratios for persistent organ failure lasting >48 hours during the index episode, when tested in a genuinely independent cohort? The six-hour landmark is a proposed design choice, subject to feasibility and clinical review, not an adviser-specified requirement. The comparator for the primary hypothesis is an uninformative classification; existing clinical scores are secondary head-to-head comparators.

**Primary hypothesis (proposed):** At one prespecified threshold, the model will yield LR+ > 1 and LR− < 1 in the independent direct-admission six-hour landmark cohort. The corresponding null of no jointly informative result is LR+ ≤ 1 or LR− ≥ 1. Report both estimates with 95% uncertainty intervals; concordant intervals excluding 1 in the expected directions support the narrow information hypothesis, not clinical usefulness. Clinically meaningful LR margins, acceptable residual risk, maximum missed-case burden and the threshold-selection/testing rules must be agreed and locked in the development phase before independent evaluation.

**Primary objective:** Estimate the paired positive and negative likelihood ratios (LR+, LR−) at one frozen operating threshold in the independent retrospective direct-admission six-hour landmark cohort, using adjudicated SAP as the reference outcome. Report the corresponding 2×2 counts, sensitivity/specificity, absolute and proportional missed SAP cases, and post-test risks for positive and negative classifications under representative historical local and pooled direct-admission baseline risks, with 95% uncertainty intervals. Explicitly quantify residual SAP risk after a negative classification; if the local/pooled prior or LR is not defensible, mark the derived risk unavailable. Report the eligible cohort, model coverage and unclassifiable patients separately. This is an estimation-focused external validation, not a clinical rule-out or triage trial.

**Secondary objectives:**
1. Estimate historical baseline SAP risk separately for direct admissions and interhospital transfers, for the matching population, landmark and outcome horizon at each centre and across centres. Quantify how local versus pooled priors change post-test risks within each stratum under explicit LR transportability assumptions; never combine the strata for primary estimation.
2. Evaluate calibration (intercept, slope, calibration curves and Brier score), discrimination (AUROC, AUPRC), PPV/NPV and decision-curve net benefit over clinically reviewed risk thresholds; decision curves are model-based estimates, not proof of improved care.
3. Compare the frozen PenuX model with BISAP, APACHE II, Ranson and Glasgow-Imrie when data allow, using the same patients and information available at matched assessment times. Scores requiring later information are assessed only at their valid later landmarks; report paired differences and uncertainty without a cross-study superiority claim.
4. Assess heterogeneity by centre, relevant aetiology/comorbidity and other prespecified subgroups, missingness, coverage, and explanation stability; report limitations where event counts are sparse.
5. Evaluate transportability in a separate secondary transfer cohort at six hours after arrival at the receiving study hospital, with no already established SAP, a frozen model and threshold, separate coverage and matched transfer-specific prior. Report established SAP and unascertainable prior organ-failure duration outside this prediction risk set. Assess time since symptoms/first admission, preceding treatment and organ dysfunction as descriptive or prespecified exploratory subgroups; interpret receiving-hospital performance as a different clinical setting, not as early prediction at initial presentation.
6. Evaluate separate admission-only (if operationally feasible) and 24-hour landmark analyses as secondary analyses, each with its own at-risk population, historical prior and model specification. Do not select the primary landmark or threshold based on independent outcomes.

**Outside the primary scope:** predicting infected pancreatic necrosis or sepsis, and deciding when to start antibiotics, drain or debride as part of the step-up approach, require separately defined longitudinal endpoints, treatment timing, predictors (including procalcitonin if available), clinical governance and protocols. These are future research questions, not outcomes or clinical claims of this SAP validation.

## 3. Study design and sequence

Stage 0A: verify positive class (SAP=1), outcome definition, public data provenance, units, timing, duplication and missingness; correct and rerun exploratory analyses.
Stage 0B: develop and optimise on sufficiently large suitable data; freeze model, code, preprocessing, candidate predictor list, threshold and analysis plan.
Stage I-A: independent retrospective external validation; primary direct-admission cohort, secondary transfer cohort, with separate historical baseline cohorts, matching timing anchors and patient-level deduplication.
Stage I-B: consider prospective observational silent-mode validation only after feasibility, clinical/statistical review and site approvals. No treating clinician receives model outputs; usual care remains unchanged. No clinical intervention or deployment is authorised.

## 4. Population, admission pathway, endpoint and timing

### 4.1 Eligibility and episode classification

Screen consecutive adult (≥18 years) AP presentations at participating hospitals, using at least two Revised Atlanta diagnostic criteria: characteristic pain, pancreatic enzymes ≥3 times upper normal limit, or characteristic imaging. For the six-hour prediction population, require AP eligibility and the information needed to establish risk-set eligibility by the landmark; later-confirmed AP is recorded separately in the screening flow, not retrospectively added to the primary risk set. Include the first eligible episode per patient for the main analysis; record other presentations, readmissions and repeat episodes, and assess them separately with patient-level clustering if prespecified. Exclude in-hospital onset of AP after an unrelated admission from both arrival-anchored prediction cohorts; report separately. Lock site mappings, screening/exclusion rules and episode-linkage methods before accessing independent outcomes.

- **Direct admission (D, primary):** the study hospital is the first hospital at which the patient presents for the current AP episode (ED, or documented direct ward admission without an ED encounter). Community/primary-care assessment, outpatient treatment and ambulance transport from the community do not by themselves make this an interhospital transfer; record them and their treatment separately. Internal ward/ICU moves do not create a new episode or reset the clock.
- **Interhospital transfer (T, secondary):** the patient previously received hospital-level evaluation or treatment for the same AP episode at another hospital, including its ED or inpatient service, before arriving at the receiving study hospital. This includes referral after assessment, even without an overnight stay, or self-presentation following a documented outside-hospital encounter for the same continuing episode. The route or administrative admission label alone is insufficient.
- **Uncertain pathway (U):** evidence insufficient or contradictory to classify D or T. Reconcile ED/transfer records and referral documentation without using outcomes; retain unresolved cases in screening counts and descriptive sensitivity analysis but do not assign them to D by default or include them in either confirmatory pathway-specific estimate.

Link contiguous encounters for the same AP episode across hospitals where approvals and identifiers allow. Attribute a direct episode to its first hospital; subsequent outward transfer is follow-up, not a second direct episode or early outcome failure. For the principal secondary transfer analysis count the first eligible receiving-hospital transfer per patient and exclude any patient already represented in the primary validation cohort. A linked paired first-hospital/receiving-hospital comparison, if feasible, is exploratory and uses patient-aware analysis. Where cross-site linkage is not feasible, document the uncertainty and perform sensitivity analyses; do not claim verified independence.

### 4.2 Timing anchors and symptom onset

| Field | Operational definition |
|---|---|
| T_onset | Earliest abdominal pain attributable to the current AP episode, as reported by the patient/proxy or documented clinically; capture source, date/time or bounded interval, and precision (exact, approximate, date-only, interval, unknown). Atypical or painless onset is separately flagged; record earliest attributable symptom with its type, not as exact pain onset. |
| T_first | Arrival at the first hospital for this AP episode (ED arrival timestamp, or direct ward arrival if no ED). Site-specific timestamp mapping, source, time zone and precision are locked in advance; the later formal inpatient/ICU admission is not a substitute. |
| T_receive | Arrival at the receiving study hospital after interhospital transfer; record referring facility, first hospital arrival, transfer departure and receiving arrival where available. |
| T0 / landmark | D: T0=T_first; T_L=T_first+6 h. T: T0=T_receive; T_L=T_receive+6 h, solely for the secondary receiving-hospital question. The biological illness clock does not restart on transfer. |

For every screened episode collect symptom-to-first-hospital delay (T_first−T_onset); for T also collect first-hospital-to-receiving and symptom-to-receiving delays, including date/time precision. Capture onset from the earliest reliable history, reconcile discordant sources by prespecified rules, retain uncertainty bounds when available and flag impossible time ordering. Do not substitute hospital arrival, midnight or transfer time for unknown onset. Missing onset alone does not exclude an otherwise eligible patient. Derive delay categories before analysis (proposed ≤24 h, >24–48 h, >48 h; unknown separately); uncertain intervals crossing categories remain uncertain in main tabulations, with bounds-based sensitivity analysis. Report missingness and source quality by pathway and site; delay is not a new model predictor unless separately developed and frozen before evaluation.

### 4.3 Landmark risk sets and outcome

The primary prediction landmark is T0+6 hours in D. The secondary T prediction landmark is six hours after receiving-hospital arrival. At each landmark the patient must be alive, under observation at the relevant hospital and not already known to meet SAP criteria. Use only features measured and available within the corresponding local T0–T_L window under the frozen algorithm; record preceding treatment and outside records for pathway classification, context and outcome ascertainment, not as interchangeable local model measurements. Do not backdate later results. Report missing/invalid T0, insufficient eligibility information, deaths, discharges, onward transfers or unavailable observation before the landmark in the screening flow; do not silently label them as non-SAP.

SAP is persistent organ failure >48 hours, modified Marshall score ≥2 in respiratory, renal or cardiovascular systems, adjudicated longitudinally across the index episode. Existing dysfunction not yet established as persistent at T_L remains eligible, with presence and duration recorded as of T_L. Patients with already established SAP by T_L are reported separately in D and T, not scored as incident predictions. For T, review pre-transfer organ-failure history; if available as-of-landmark data cannot reliably establish whether SAP is already present, classify landmark eligibility as indeterminate and report separately. Follow the outcome through discharge, death or linked transfer care; do not reset organ-failure onset at transfer. Record early deaths and incomplete follow-up, with competing-event and missing-outcome sensitivity analyses; neither automatically means non-SAP. The outcome horizon and outcome adjudication apply consistently to matching historical and validation cohorts.

The primary six-hour window is unchanged. Secondary admission-only and 24-hour analyses, if feasible, use their own eligible risk sets, pathway, predictors, frozen specifications and matched historical priors. A separate exploratory first-hospital six-hour reconstruction among transferred patients is possible only with verified first-hospital timestamps, as-of availability and follow-up; results cannot be inserted into the primary direct-admission analysis. Any change to the primary specification requires a documented amendment before independent outcomes are examined.

### 4.4 Patient flow (counts to be filled prospectively)

```mermaid
flowchart TD
  A["Consecutive screened AP presentations"] --> B["Adult AP episode and pathway review"]
  B --> X["Other ineligible / late-confirmed / duplicate / in-hospital onset: report reasons"]
  B --> D["Direct admissions (D): first hospital arrival"]
  B --> T["Interhospital transfers (T): receiving hospital arrival"]
  B --> U["Unresolved pathway (U): report separately"]
  D --> DL["D: assess six-hour landmark"]
  T --> TL["T: assess six-hour landmark; prior history"]
  DL --> DX["D: established SAP / pre-landmark exit / indeterminate eligibility"]
  TL --> TX["T: established SAP / pre-landmark exit / indeterminate eligibility / overlap with D"]
  DL --> DE["D: eligible primary risk set"]
  TL --> TE["T: eligible secondary risk set"]
  DE --> DF["D: model coverage and outcome ascertainment"]
  TE --> TF["T: model coverage and outcome ascertainment"]
  DF --> DA["D: classified + adjudicated outcome: primary metrics"]
  TF --> TA["T: classified + adjudicated outcome: secondary metrics"]
  DF --> DM["D: unclassifiable and/or missing outcome: separate counts"]
  TF --> TM["T: unclassifiable and/or missing outcome: separate counts"]
```

For each pathway report the full eligible denominator, mutually exclusive model/outcome status cross-tabulation (classified or unclassifiable × known SAP, known non-SAP or unknown outcome), and reasons for exclusion or missing information. Historical cohorts follow the same pathway and landmark flow, with outcome and coverage denominators reported separately.

## 5. Historical baseline risk, stratified by pathway

For site h, admission pathway g∈{D,T}, and landmark-specific risk set, p_(h,g) = k_(h,g)/n_(h,g), where k is confirmed SAP and n consecutive eligible historical episodes with ascertainable outcomes. Historical periods precede and are disjoint in time and patients from independent evaluation; apply identical pathway, timing, established-SAP, linkage and outcome definitions. Include eligible historical episodes regardless of model classifiability and report the classifiable subset separately; examine coverage-related case-mix differences before applying a prior to classified patients. No class balancing, enrichment or subjective individual estimate is allowed.

Report D and T separately: events, denominators, screened/excluded/missing cases, dates, case mix, symptom-delay and treatment distributions, outcome ascertainment and 95% Wilson intervals. For each g, pooled p_g = Σ_h k_(h,g)/Σ_h n_(h,g); report site composition, heterogeneity and sensitivity to site weighting and missing outcomes. Prefer a representative local pathway-specific estimate when adequately precise (proposed Wilson width ≤6 percentage points, subject to review). If inadequate, consider a defensible matched-pathway pooled historical estimate; otherwise mark unavailable. Never borrow a D prior for T or vice versa. Any hierarchical shrinkage is separately prespecified and exploratory. Compare ascertainable-case estimates with bounds assigning all unknown outcomes first to non-SAP and then to SAP.

Illustrative historical sample sizes for ±3 percentage points within each stratum: n≈1.96²p(1−p)/0.03², about 385, 545, 683, 801 for assumed risks 10%, 15%, 20%, 25%. Verify Wilson width, missingness and clustering. These are not independent-validation sample sizes or measured site/pathway risks. Transfer numbers may be sparse; report uncertainty and feasibility rather than borrowing cases from D.

## 6. Data sources and variables

Public data are exploratory development sources only after label/provenance audit. Potential sources: institution-approved aggregate historical counts, independent retrospective EHR data and subsequently prospective observational records. Document site, period, population, predictor availability, units, timestamps and outcome ascertainment.

Candidate routine clinical and lab predictors include demographics, vital signs, inflammation, renal/metabolic/hepatic and haematological measurements. Appendix A retains candidate mappings, not a frozen model specification. Document measurement timing relative to treatment. For both D and T, collect pre-arrival and pre-landmark treatments (e.g., IV fluids with timing/volume where recorded, analgesia, antibiotics, oxygen/ventilation, vasopressors, renal support, interventions), source and timing, and organ dysfunction at first hospital, transfer and landmark where available. Distinguish documented absence from unknown; never infer no treatment from missing outside records. Record timing and provenance of measurement, specimen collection and result availability relative to T0, T_L and treatment. Prior therapy is a context/case-mix variable, not a causal adjustment or a new model feature unless development and freeze precede validation. Retain original missing values, specify source/quality flags, and do not substitute post-landmark results or invent an onset/treatment time. Fit preprocessing and imputation on development data only; prespecify missingness handling and report model coverage. Collect the admission-pathway and time fields in Section 4 plus modified Marshall components longitudinally, death/discharge/transfer and clinical complications separately. Collect comparator scores at actual assessment times, and relevant aetiology/comorbidity. No extra tests or changes to care are proposed.

## 7. Model freeze and silent-mode operation

Record model/version hash, source data, positive class, features and units, fixed preprocessing, primary six-hour landmark (or a documented pre-evaluation amendment), one primary operating threshold and analysis plan (including pathway definitions, classification, timestamp mapping, cohort linkage, missingness, and secondary transfer analysis) before independent evaluation. Apply the same frozen model and threshold to T where its required inputs and timing are valid; if not, report coverage/feasibility only. No transfer-specific tuning using validation outcomes. Select the threshold using development data only under agreed miss-rate/residual-risk constraints, and document the criterion and uncertainty; no numeric threshold is asserted in this draft. Research output withheld from treating staff; outcome adjudication blinded to predictions where feasible. Use approved research environments and pseudonymisation, not public patient-facing tools. No real patient data may be entered into public demos.

## 8. Analysis and reporting

### 8.1 Primary estimands — direct admissions only

For D at T_first+6 h and the single frozen threshold, report 2×2 counts TP/FP/TN/FN, paired LR+ = sensitivity/(1−specificity), LR− = (1−sensitivity)/specificity, absolute FN and FN/(TP+FN), sensitivity/specificity and 95% uncertainty intervals. Distinguish classified cases with known outcomes from all eligible cases, including unclassifiable records and unknown outcomes. Quantify model coverage and known SAP cases without a classification; no model classification is not a negative result. Use log-LR intervals when estimable or patient/site-aware bootstrap, prespecifying zero-cell handling, sparse-data limits and non-estimable ratios. If necessary, show continuity-correction sensitivity results rather than a claimed exact zero residual risk.

For a matched historical p_(h,D) or pooled p_D, post-test risk = p×LR/(1−p+p×LR). Propagate independent prior and LR uncertainty (e.g., paired draws/bootstraps of each disjoint cohort with clustering), and report applicability to the classified group, site-specific LRs, residual negative-result risk and transportability assumptions. Mark derived risks unavailable if prior or LR does not represent the target group. Do not multiply a calibrated model probability by an LR derived from the same evidence.

### 8.2 Secondary transfer validation and subgroup reporting

For T at T_receive+6 h, apply the same frozen model/threshold without recalibration or tuning, if measurements are compatible. Report the same counts, LR estimates, sensitivity/specificity, coverage, calibration, discrimination, PPV/NPV, missed cases and 95% intervals as for D when estimable. Use transfer-specific p_(h,T) or p_T for post-test risk; do not combine D and T for primary LR, calibration, discrimination or sample size. T estimates assess receiving-site transportability in a selected and potentially pretreated population, not initial-presentation performance. If T is too sparse or prior information inadequate, provide flow and descriptive results and explicitly report non-estimable quantities. Do not interpret unadjusted D–T differences causally.

Report pathway- and site-specific case-mix summaries (age, aetiology, comorbidity, symptom-to-first-arrival delay including missingness, baseline dysfunction, prior therapy, for T transfer interval and reason for transfer where recorded). Prespecified descriptive subgroup estimates by symptom delay and present/absent/unknown prior therapy and organ dysfunction may be accompanied by exploratory interaction or standardisation analyses only with sufficient data, explicitly labelled with multiplicity and precision limitations. Cross-stratum comparisons and pooled sensitivity analyses are exploratory, clearly separated from the primary estimate. Any model adaptation requires a new model freeze and independent evaluation.

### 8.3 Missing data, comparators and leakage control

Use the frozen development-fitted imputation/preprocessing on eligible records; report missing predictor availability, missing onset, uncertain pathway, indeterminate established-SAP status, and missing outcomes separately by pathway/site. Do not impute an uncertain pathway or time zero into the primary cohort. Compare all eligible and classifiable populations, report complete-case sensitivity analysis where meaningful, and perform prespecified bounds/sensitivity analyses for missing outcomes and uncertain onset/eligibility; report assumptions, not a post-hoc optimal subset. Do not use validation outcomes, post-landmark information or documentation not available by T_L for scoring or eligibility decisions. Independently adjudicate later outcomes (blinded to predictions where feasible).

Secondary measures are as in Section 2: calibration intercept/slope and curves, Brier score, AUROC/AUPRC, PPV/NPV and decision-curve net benefit over clinically reviewed thresholds; no clinical benefit claim. Compare BISAP, APACHE II, Ranson and Glasgow-Imrie at valid matched times on the same patients within pathway where feasible; no cross-study superiority claim. Account for site clustering/repeat patients and assess uncertainty using prespecified patient/site-aware methods with sparse-site alternatives. No threshold tuning, recalibration or selection using primary independent test outcomes. Explanations do not establish causal effects.

## 9. Independent validation sample size and progression

Determine primary D sample size separately from the historical-prior calculation and from T, using expected event frequency, desired precision of both LRs, calibration, discrimination and net benefit, clustering, coverage and missingness. The largest justified requirement governs for D. Set T feasibility and precision requirements separately, using the expected transfer event fraction and established-SAP/coverage exclusions; insufficient T accrual must not be used to relax or fill the primary D sample size. At assumed 25% risk, 180 admissions imply about 45 SAP cases, not 80. The old 180/220 target and AUC-only progression gate are withdrawn as sufficient criteria. Numeric margins, acceptable miss rate and formal analysis plan require clinical/biostatistical agreement before validation. No clinical deployment is implied by positive retrospective results.

## 10. Governance and collaboration

Request institution-approved aggregate feasibility counts stratified by D/T/U, including screened/landmark eligible, established SAP, outcomes, prior treatment/onset documentation and timestamp/coverage feasibility first; no patient-level data are requested by this public protocol. Any hospital data processing requires site clinical PI, ethics/IRB, privacy and data-use approvals, agreed access/retention controls and appropriate consent or waiver. No public data release, compliance certification or regulatory exemption is asserted. Welcome clinicians, fellows and statistical collaborators; agree roles and authorship based on actual contributions, not automatic co-authorship or commercial commitment.

A clinician offered on 24 December 2026 to inquire informally among colleagues about possible participation. This is not a commitment, site confirmation, endorsement, or ethics approval. Milestones are conditional: protocol review, audit and freeze, site approvals and sample-size agreement, independent retrospective evaluation, dissemination of results including negative findings, and decision whether to pursue prospective silent-mode study. Record deviations and report per applicable TRIPOD guidance.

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
- 1.4 — 26 December 2026 proposed amendment for review: direct admissions only for primary validation; separate receiving-hospital transfer cohort, first-presentation/symptom-onset clocks, previous treatment, pathway-specific historical priors, missingness, flow and statistical reporting. No change to the six-hour primary window or SAP endpoint.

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

