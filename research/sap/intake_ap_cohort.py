#!/usr/bin/env python3
"""Local intake of a headerless 69-column AP TSV; not clinical validation.

Run: python intake_ap_cohort.py input.tsv --report audit.json
Only observed structural fields are interpreted. Other columns require a source
codebook, units, timing and outcome adjudication. No row-level exports, model
training, or network access. Keep source data outside public Git repositories.
"""
import argparse
import csv
import hashlib
import io
import json
import re
from collections import Counter
from datetime import date
from pathlib import Path

WIDTH = 69
LABELS = ('Mild', 'Moderately severe', 'Severe')
PARTITIONS = ('Development', 'Validation')
CENTERS = ('Center A', 'Center B', 'Center C')


def audit(raw):
    rows = list(csv.reader(io.StringIO(raw.decode('utf-8-sig')), delimiter='\t'))
    if not rows or any(len(r) != WIDTH for r in rows):
        raise ValueError('Expected a nonempty headerless TSV with 69 columns per row')
    if any(not re.fullmatch(r'AP[0-9]+', r[0]) for r in rows):
        raise ValueError('Invalid record identifier format')
    if any(r[1] not in CENTERS or r[2] not in PARTITIONS or r[22] not in LABELS for r in rows):
        raise ValueError('Unrecognized center, partition, or recorded severity label')
    for r in rows:
        date.fromisoformat(r[3])
    if len({r[0] for r in rows}) != len(rows):
        raise ValueError('Duplicate record identifiers')
    groups = {p: [r for r in rows if r[2] == p] for p in PARTITIONS}
    overlap = set(r[1] for r in groups['Development']) & set(r[1] for r in groups['Validation'])
    blanks = sum(not v.strip() for r in rows for v in r)
    return {
        'source_status': 'UNVERIFIED_PROVENANCE',
        'permitted_use': 'structural_audit_only',
        'training_allowed': False,
        'clinical_validation': False,
        'external_validation_established': False,
        'sha256': hashlib.sha256(raw).hexdigest(),
        'rows': len(rows), 'columns': WIDTH, 'header_present': False,
        'blank_cells': blanks,
        'unique_record_ids': len({r[0] for r in rows}),
        'exact_duplicates_excluding_id': len(rows) - len({tuple(r[1:]) for r in rows}),
        'recorded_severity_counts': dict(Counter(r[22] for r in rows)),
        'recorded_severe_fraction': sum(r[22] == 'Severe' for r in rows) / len(rows),
        'partitions': {p: {'rows': len(g), 'severity': dict(Counter(r[22] for r in g)),
                           'centers': dict(Counter(r[1] for r in g))} for p, g in groups.items()},
        'centers_in_both_partitions': sorted(overlap),
        'observed_fields_one_based': {'record_id': 1, 'center_label': 2,
            'partition_label': 3, 'date_unverified_meaning': 4, 'recorded_severity': 23},
        'required_before_training': ['source and permitted use; synthetic versus clinical',
            'complete variable dictionary and measurement units', 'index admission time and result availability by 6 hours',
            'adjudicated persistent organ failure >48 hours and missing outcomes',
            'patient-level independence, duplicates across datasets, and leakage audit'],
        'note': 'Recorded Severe is not an adjudicated SAP endpoint. Partition labels and unique record IDs do not establish independent patients or external validation. Do not interpret other columns by position or use outcome-derived scores as predictors.'
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path)
    p.add_argument('--report', type=Path, required=True)
    a = p.parse_args()
    if a.input.resolve() == a.report.resolve():
        p.error('Report cannot overwrite source')
    try:
        result = audit(a.input.read_bytes())
        with a.report.open('x', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
            f.write('\n')
    except (OSError, ValueError, UnicodeError) as e:
        p.exit(2, f'Intake failed: {e}\n')
    print(f"Audited {result['rows']} rows; training remains disabled. Report: {a.report}")


if __name__ == '__main__':
    main()
