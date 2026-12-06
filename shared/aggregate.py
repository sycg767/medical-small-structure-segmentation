"""Aggregate in-memory per-sample records (not raw CSV strings)."""
from collections import Counter, defaultdict
from math import isfinite
from statistics import mean
from .metrics import METRICS

CASES = ('both_empty', 'gt_only', 'pred_only', 'both_nonempty')

def _group_summary(rows: list[dict]) -> dict:
    patients = {r['patient_id'] for r in rows}
    counts = Counter(r['empty_case'] for r in rows)
    result = {'n_images':len(rows), 'n_patients':len(patients),
              'n_gt_positive_images':sum(r['gt_positive'] for r in rows),
              'n_complete_misses':counts['gt_only'], 'n_negative_false_positives':counts['pred_only'],
              'empty_cases':{k:counts[k] for k in CASES}, 'metrics':{}}
    for key in METRICS:
        groups = defaultdict(list)
        values = []
        for r in rows:
            v = r[key]
            if v is not None:
                if isinstance(v,bool) or not isfinite(v) or v < 0 or (key != 'hd95' and v > 1):
                    raise ValueError(f'invalid metric: {key}')
                groups[r['patient_id']].append(float(v)); values.append(float(v))
        result['metrics'][key] = {'patient_macro':mean([mean(v) for v in groups.values()]) if groups else None,
                                 'image_macro':mean(values) if values else None,
                                 'n_valid_images':len(values), 'n_valid_patients':len(groups),
                                 'valid_image_fraction':len(values)/len(rows) if rows else None}
    return result

def summarize(rows: list[dict], *, expected_sample_ids: set[str] | None = None) -> dict:
    """Pass records from one task/model/prompt mode. Use expected IDs for formal tests."""
    if not rows:
        raise ValueError('no evaluated samples')
    ids = set()
    for r in rows:
        if r['status'] != 'ok':
            raise ValueError('failed sample: cannot publish complete results')
        sid, pid = r['sample_id'], r['patient_id']
        if not isinstance(sid,str) or not sid or sid in ids or not isinstance(pid,str) or not pid:
            raise ValueError('duplicate/invalid sample ID or invalid patient ID')
        ids.add(sid)
        if r['hd95_unit'] != 'px' or r['empty_case'] not in CASES or type(r['gt_positive']) is not bool or type(r['pred_positive']) is not bool:
            raise ValueError('invalid metadata; pass typed records, not raw CSV strings')
        expected_case = {(False,False):'both_empty',(True,False):'gt_only',(False,True):'pred_only',(True,True):'both_nonempty'}[(r['gt_positive'],r['pred_positive'])]
        if r['empty_case'] != expected_case or (r['hd95'] is None) != (expected_case != 'both_nonempty'):
            raise ValueError('inconsistent empty-case metadata')
    if expected_sample_ids is not None and ids != set(expected_sample_ids):
        raise ValueError('test sample set does not match frozen manifest')
    return {'hd95_unit':'px','all':_group_summary(rows), 'gt_positive':_group_summary([r for r in rows if r['gt_positive']])}
