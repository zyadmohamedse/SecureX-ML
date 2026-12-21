"""Bounded validation-only score fusion; no model fitting or reserved row access."""
import argparse
from datetime import datetime, timezone
import gzip
import json
from pathlib import Path
import time

import numpy as np
import psutil

from url_detection.collect_phishing_v2 import PROJECT_ROOT, describe_file
from url_detection.e1_data import release_inputs, same_identity, write_json
from url_detection.e1_metrics import ranking_metrics, select_threshold, source_slices, threshold_metrics
from url_detection.release_dataset_v2 import check


def blend(e2, e3, weight):
    e2 = np.asarray(e2, dtype=np.float64)
    e3 = np.asarray(e3, dtype=np.float64)
    if e2.ndim != 1 or e2.shape != e3.shape or not len(e2):
        raise ValueError('nonempty aligned score vectors required')
    if not np.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError('weight must be finite in [0,1]')
    for scores in [e2, e3]:
        if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
            raise ValueError('finite probability-range scores required')
    return weight * e2 + (1 - weight) * e3


def aligned_predictions(left, right):
    required = {'labels', 'scores', 'physical_csv_row_number'}
    if not required <= set(left) or not required <= set(right):
        raise ValueError('prediction schema mismatch')
    for key in required:
        if np.asarray(left[key]).ndim != 1 or len(left[key]) != len(left['labels']):
            raise ValueError('prediction shape mismatch')
        if np.asarray(right[key]).ndim != 1 or len(right[key]) != len(right['labels']):
            raise ValueError('prediction shape mismatch')
    for key in ['labels', 'physical_csv_row_number']:
        if not np.array_equal(left[key], right[key]):
            raise ValueError('prediction row alignment mismatch: ' + key)
    rows = left['physical_csv_row_number']
    if len(rows) != len(np.unique(rows)) or np.any(np.diff(rows) <= 0):
        raise ValueError('physical CSV row references must be unique and ordered')
    if set(np.unique(left['labels'])) != {0, 1}:
        raise ValueError('both binary classes required')
    blend(left['scores'], right['scores'], 0.5)


def sweep(labels, e2, e3, weights, max_fpr):
    if len(weights) != 9 or list(weights) != [i / 8 for i in range(9)]:
        raise ValueError('only the predeclared nine-point grid is permitted')
    results = []
    for weight in weights:
        scores = blend(e2, e3, weight)
        results.append({'e2_weight': weight, 'e3_weight': 1 - weight,
            'operating_point': select_threshold(labels, scores, max_fpr),
            'ranking': ranking_metrics(labels, scores)})
    best = min(results, key=lambda r: (-r['operating_point']['phishing_recall'],
        r['operating_point']['false_positive_rate'], r['e2_weight']))
    return results, best


def verified_run(root, validation):
    manifest = json.loads((root / 'manifest.json').read_text())
    for item in manifest['inputs'] + manifest['outputs'] + manifest.get('code', []):
        check(item)
    if not same_identity(manifest['inputs'][4], validation):
        raise ValueError('models must use the exact approved validation partition')
    prediction = next(item for item in manifest['outputs']
        if Path(item['path']).name == 'validation_predictions.npz')
    with np.load(check(prediction), allow_pickle=False) as saved:
        arrays = {key: saved[key].copy() for key in saved.files}
    return manifest, arrays


def run(config_path):
    started = time.perf_counter()
    config = json.loads(config_path.read_text())
    pointer, frozen, _ = release_inputs(PROJECT_ROOT / config['release_pointer'])
    output = PROJECT_ROOT / config['output']
    if output.exists():
        raise ValueError('preserve completed or partial E4 output; use a new reviewed run')
    e2_root, e3_root = [PROJECT_ROOT / config[key] for key in ['e2_run', 'e3_run']]
    m2, p2 = verified_run(e2_root, pointer['validation'])
    m3, p3 = verified_run(e3_root, pointer['validation'])
    aligned_predictions(p2, p3)
    y = p3['labels']
    if len(y) != pointer['validation']['rows']:
        raise ValueError('validation count mismatch')
    cache = json.loads(check(m2['inputs'][-1]).read_text())
    for item in cache['outputs']:
        check(item)
    metadata_item = next(i for i in cache['outputs'] if Path(i['path']).name == 'metadata.json.gz')
    with gzip.open(check(metadata_item), 'rt', encoding='utf-8') as stream:
        metadata = json.load(stream)
    if [row['physical_csv_row_number'] for row in metadata] != p3['physical_csv_row_number'].tolist():
        raise ValueError('source metadata alignment mismatch')
    results, best = sweep(y, p2['scores'], p3['scores'], config['e2_weights'],
        config['maximum_validation_fpr'])
    gain = best['operating_point']['phishing_recall'] - results[0]['operating_point']['phishing_recall']
    passes = 0 < best['e2_weight'] < 1 and gain >= config['minimum_recall_gain_over_e3']
    selected = best if passes else results[0]
    scores = blend(p2['scores'], p3['scores'], selected['e2_weight'])
    threshold = selected['operating_point']['threshold']
    baseline_prediction = p3['scores'] >= results[0]['operating_point']['threshold']
    selected_prediction = scores >= threshold
    changes = {}
    for name, label in [('benign', 0), ('phishing', 1)]:
        mask = y == label
        old_correct = baseline_prediction == y
        new_correct = selected_prediction == y
        changes[name] = {'rows': int(mask.sum()),
            'newly_correct': int((mask & ~old_correct & new_correct).sum()),
            'newly_wrong': int((mask & old_correct & ~new_correct).sum())}
    slices = {'e3_baseline': source_slices(y, p3['scores'], metadata,
                  results[0]['operating_point']['threshold']),
              'selected_candidate': source_slices(y, scores, metadata, threshold)}
    report = {'status': 'COMPLETED_E4_BOUNDED_VALIDATION_FEASIBILITY',
        'scope': config['scope'], 'grid': results, 'best_observed': best,
        'minimum_recall_gain_required': config['minimum_recall_gain_over_e3'],
        'observed_recall_gain_over_e3': gain, 'hybrid_feasibility_gate_passed': passes,
        'selected_candidate': selected, 'paired_changes_vs_e3': changes,
        'decision': 'CARRY_HYBRID_CANDIDATE_TO_RESERVED_EVALUATION' if passes else 'RETAIN_E3_NO_HYBRID',
        'limitations': ['Repeated validation use for checkpoint, threshold and blend selection creates optimism.',
            'No statistical significance or future-generalization claim; score scales are uncalibrated.',
            'Global FPR constraint does not bound each source or domain population.',
            'Hybrid requires both inference pipelines; Android benefit and compatibility remain unmeasured.'],
        'reserved_tests_scored': False, 'models_retrained': False, 'dataset_changed': False}
    policy = {'status': 'LOCKED_RESEARCH_CANDIDATE_PENDING_RESERVED_EVALUATION',
        'formula': config['formula'], 'e2_weight': selected['e2_weight'],
        'e3_weight': selected['e3_weight'], 'threshold': threshold, 'comparison': 'score >= threshold',
        'model_manifests': [describe_file(root / 'manifest.json') for root in [e2_root, e3_root]],
        'validation_selection_only': True, 'production_approved': False}
    output.mkdir(parents=True)
    write_json(output / 'results.json', report)
    write_json(output / 'source_slices.json', slices)
    write_json(output / 'candidate_policy.json', policy)
    np.savez_compressed(output / 'validation_predictions.npz', labels=y, scores=scores,
        physical_csv_row_number=p3['physical_csv_row_number'])
    for item in frozen['artifacts']:
        check(item)
    process = psutil.Process()
    write_json(output / 'resources.json', {'runner_seconds': time.perf_counter() - started,
        'peak_process_working_set_bytes': process.memory_info().peak_wset,
        'note': 'Includes imports and input integrity checks; no combined model inference benchmark.',
        'new_packages_installed': False, 'new_model_weights_created': False})
    names = ['results.json', 'source_slices.json', 'candidate_policy.json',
        'validation_predictions.npz', 'resources.json']
    write_json(output / 'manifest.json', {'status': report['status'],
        'created_at': datetime.now(timezone.utc).isoformat(),
        'inputs': [describe_file(config_path), describe_file(PROJECT_ROOT / config['release_pointer']),
            describe_file(check(pointer['frozen_manifest']))] +
            [describe_file(root / 'manifest.json') for root in [e2_root, e3_root]],
        'outputs': [describe_file(output / name) for name in names],
        'code': [describe_file(Path(__file__)), describe_file(Path(__file__).with_name('e1_metrics.py'))]})
    print(json.dumps({'decision': report['decision'], 'gain': gain, 'selected': selected}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=PROJECT_ROOT / 'configs/e4_hybrid_feasibility.json')
    run(parser.parse_args().config.resolve())
