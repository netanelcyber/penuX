# Public Sanitized Dataset Sources

All datasets here have been sanitized (identifier columns removed) and are
used under their original open-source licenses.

---

## 1. ap_multiml_sanitized.csv

| Field | Value |
|-------|-------|
| Source repo | https://github.com/longshike/Predicting-acute-pancreatitis-severity-with-multi-machine-learning-models |
| Original file | data_V7.0-non-normalize.xlsx |
| License | MIT |
| Origin | Second Affiliated Hospital of Guilin Medical University, 2016–2024 |
| N patients | 1,289 |
| N SAP (raw value 0) | 204 (15.8%) |
| N non-SAP (raw value 1) | 1,085 |
| Features | 60 (after identifier removal) |
| Target column | `Diagnostic Result` (**raw 0=SAP, raw 1=non-SAP** — reversed vs. the usual 0/1 convention; verified against `value_counts()`) |
| Identifiers removed | `ID No.`, `Name` |
| Sanitized by | penux_ap.datasets.sanitize_identifiers |

> ⚠️ The raw column's `1` value is the *majority* (non-SAP) group, not SAP.
> The general-purpose binarizer does not determine disease semantics. The updated baseline, benchmark and evaluation entry points require an explicit `--positive-value 0` for these registered public files and map the target to canonical SAP=1. Older standalone training/export scripts and artifacts are not validated SAP-positive results; do not use them for clinical decisions or overwrite published results without a separate audit. Joint reversal of labels and scores preserves AUROC for the same predictions, not all other metrics.

### Usage
```bash
python scripts/run_baseline.py \
  --data data/public_sanitized/ap_multiml_sanitized.csv \
  --target-column "Diagnostic Result" \
  --positive-value 0 \
  --outdir outputs/multiml
```

---

## 2. ap_lnn_sanitized.csv

| Field | Value |
|-------|-------|
| Source repo | https://github.com/longshike/LNN-for-SAP-Prediction |
| Original file | zhenglishuju_v1.0.xlsx |
| License | Apache-2.0 |
| Origin | Second Affiliated Hospital of Guilin Medical University, 2020–2024 |
| N patients | 722 |
| N SAP (raw value 0) | 137 (19.0%) |
| N non-SAP (raw value 1) | 585 |
| Features | 107 (after identifier removal) |
| Target column | `严重程度` (severity; **raw 0=SAP, raw 1=non-SAP** — reversed, same caveat as the multiml dataset) |
| Identifiers removed | `序号` (serial number), `姓名` (name) |
| Sanitized by | penux_ap.datasets.sanitize_identifiers |
| Note | Column names are in Chinese. Use with `--target-column 严重程度`. See raw-label-direction warning above. |

### Usage
```bash
python scripts/run_baseline.py \
  --data data/public_sanitized/ap_lnn_sanitized.csv \
  --target-column "严重程度" \
  --positive-value 0 \
  --outdir outputs/lnn
```

---

## Source-label audit — 6 December 2026

- The 2025 source paper explicitly defines raw 0 as severe and raw 1 as mild (https://doi.org/10.1038/s41598-025-01218-5). Its reported class counts are 137 and 585 (sum 722), despite a separate textual total of 732. The repository CSV contains 722 records.
- The 2026 source paper reports 204 SAP and 1,085 MAP in its 1,289-record cohort (https://doi.org/10.3389/fcimb.2026.1760036), consistent with the CSV raw counts and existing provenance mapping.
- The cohorts share a hospital and overlapping periods; they must not be treated as independent external validation. Exact duplicate records were found (2 and 1 respectively). Patient-level identity and predictor measurement times cannot be independently verified from the sanitized CSV files.
- The fixed eight-variable reanalysis is separately recorded in `outputs/reports/sap_v12_exploratory_reanalysis.json` and reproducible using `node scripts/reanalysis_sap_v12.mjs`. No clinical model artifact was deployed.

## Compliance Notes

- Both datasets are published under open-source licenses (MIT / Apache-2.0)
- Both datasets originate from published peer-reviewed research
- Direct patient identifiers (name, serial number) were removed before storage here
- No re-identification is attempted or possible from these files
- These datasets are for research use only and do not represent a clinical tool
