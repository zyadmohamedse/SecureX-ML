"""Pinned original observations, E5 model-view caches and component-level development boundary."""
import hashlib
import json
from pathlib import Path

import numpy as np

from url_detection.collect_phishing_v2 import PROJECT_ROOT, describe_file
from url_detection.e1_data import release_inputs, write_json
from url_detection.e5_data import model_view
from url_detection.evaluate_reserved import verify_identities
from url_detection.ingest_dataset_v2 import read_rows
from url_detection.release_dataset_v2 import check


def tune_group(component, seed, fraction):
    value = int(hashlib.sha256((seed + ':' + component).encode()).hexdigest(), 16) / 2**256
    return value < fraction


def load_data(config):
    pointer, _, _ = release_inputs(PROJECT_ROOT / config['release_pointer'])
    receipt = json.loads((PROJECT_ROOT / config['e5_receipt']).read_text()); verify_identities(receipt)
    e5 = json.loads(check(receipt['manifest']).read_text()); verify_identities(e5)
    arrays = []; urls = []; metadata = []
    for offset, split in enumerate(['train', 'validation']):
        cache = json.loads(check(e5['inputs'][8 + offset]).read_text()); verify_identities(cache)
        tokens = np.load(check(next(item for item in cache['outputs'] if Path(item['path']).name == 'tokens.npy')), mmap_mode='r', allow_pickle=False)
        labels = np.load(check(next(item for item in cache['outputs'] if Path(item['path']).name == 'labels.npy')), mmap_mode='r', allow_pickle=False)
        views = []; meta = []
        for index, (number, row) in enumerate(read_rows(check(pointer[split]), {'format': 'csv', 'url_column': 'url', 'label_column': 'label'})):
            assert labels[index] == (row['label'] == 'PHISHING')
            views.append(model_view(row['url']))
            if split == 'validation':
                meta.append({'physical_csv_row_number': number, 'component_id': row['component_id'],
                    'registered_domain': row['registered_domain'], 'source': row['source'],
                    'provenance_sources': json.loads(row['provenance_sources_json']),
                    'url_sha256': hashlib.sha256(row['url'].encode()).hexdigest()})
        assert len(views) == len(tokens) == len(labels)
        arrays.append((tokens, labels)); urls.append(views); metadata.append(meta)
    mask = np.array([tune_group(row['component_id'], config['validation_group_seed'], config['validation_tune_fraction']) for row in metadata[1]])
    assert set(np.unique(arrays[1][1][mask])) == set(np.unique(arrays[1][1][~mask])) == {0, 1}
    return pointer, receipt, e5, arrays, urls, metadata[1], mask


def ensure_plan(config_path, config, pointer, receipt, metadata, mask):
    root = PROJECT_ROOT / config['root']; root.mkdir(parents=True, exist_ok=True)
    path = root / 'program_plan.json'
    if path.exists():
        plan = json.loads(path.read_text()); verify_identities(plan)
        return root
    tune_components = {row['component_id'] for row, selected in zip(metadata, mask) if selected}
    check_components = {row['component_id'] for row, selected in zip(metadata, mask) if not selected}
    assert not tune_components & check_components
    np.save(root / 'validation_tune_mask.npy', mask, allow_pickle=False)
    write_json(path, {'status': 'LOCKED_BEFORE_NEW_EXPERIMENTS', 'policy': config['policy'],
        'inputs': [describe_file(config_path), pointer['frozen_manifest'], pointer['train'], pointer['validation'],
            receipt['manifest'], receipt['candidate_policy']], 'tune_rows': int(mask.sum()), 'check_rows': int((~mask).sum()),
        'overlapping_components': 0, 'group_mask': describe_file(root / 'validation_tune_mask.npy'),
        'code': describe_file(Path(__file__)), 'production_approved': False})
    return root
