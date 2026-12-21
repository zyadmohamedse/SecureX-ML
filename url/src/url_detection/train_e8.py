"""Three bounded lexical follow-ups, preserving E7 and its consumed development check."""
from collections import Counter
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import joblib
import numpy as np
from sklearn.linear_model import SGDClassifier
from threadpoolctl import threadpool_limits

from url_detection.collect_phishing_v2 import PROJECT_ROOT, describe_file
from url_detection.e1_data import write_json
from url_detection.e1_metrics import ranking_metrics, select_threshold
from url_detection.e7_data import load_data
from url_detection.e7_linear import fit_idf, predict, transform, vectorizer
from url_detection.evaluate_reserved import verify_identities
from url_detection.ingest_dataset_v2 import read_rows
from url_detection.release_dataset_v2 import check
from url_detection.train_e1 import Resources


def run():
    config_path = PROJECT_ROOT / 'configs/e8_lexical_followup.json'; config = json.loads(config_path.read_text())
    root = PROJECT_ROOT / config['root']
    if root.exists(): raise ValueError('preserve existing E8 program')
    previous = json.loads((PROJECT_ROOT / config['e7_receipt']).read_text()); verify_identities(previous)
    pointer, _, _, arrays, urls, metadata, tune = load_data(config)
    previous_mask = np.load(PROJECT_ROOT / 'reports/e7_quality_program_20261022/validation_tune_mask.npy', allow_pickle=False)
    np.testing.assert_array_equal(tune, previous_mask)
    root.mkdir(); write_json(root / 'program_plan.json', {'created_at': datetime.now(timezone.utc).isoformat(),
        'policy': config['policy'], 'inputs': [describe_file(config_path), describe_file(PROJECT_ROOT / config['e7_receipt']),
            pointer['train'], pointer['validation']], 'code': describe_file(Path(__file__))})
    train_y = arrays[0][1]; tune_y = arrays[1][1][tune]; tune_urls = [url for url, keep in zip(urls[1], tune) if keep]
    sources = [row['source'] for _, row in read_rows(check(pointer['train']), {'format': 'csv', 'url_column': 'url', 'label_column': 'label'})]
    assert len(sources) == len(train_y)
    hasher = vectorizer(config)
    with threadpool_limits(limits=2):
        idf = fit_idf(urls[0], hasher, config['hashing_batch_size']); np.save(root / 'train_idf.npy', idf, allow_pickle=False)
        for trial in config['trials']:
            destination = root / trial['name']; destination.mkdir(); resources = Resources(); started = time.perf_counter()
            factors = np.array([trial['phishing_source_factors'].get(source, 1.0) if label == 1 else 1.0
                for source, label in zip(sources, train_y)], dtype=np.float64)
            for label in [0, 1]: factors[train_y == label] *= len(train_y) / (2 * factors[train_y == label].sum())
            assert np.isclose(factors[train_y == 0].sum(), factors[train_y == 1].sum())
            classifier = SGDClassifier(loss='log_loss', alpha=trial['alpha'], average=True, shuffle=False, random_state=config['seed'])
            history = []; best = -1; best_epoch = 0
            for epoch in range(1, trial['epochs'] + 1):
                if time.perf_counter() - started > config['maximum_trial_seconds']: break
                order = np.random.default_rng(config['seed'] + epoch).permutation(len(train_y))
                for start in range(0, len(order), config['hashing_batch_size']):
                    indices = order[start:start + config['hashing_batch_size']]
                    x = transform([urls[0][int(i)] for i in indices], hasher, idf)
                    classifier.partial_fit(x, train_y[indices], classes=np.array([0, 1]), sample_weight=factors[indices].astype(np.float32))
                payload = {'hasher': hasher, 'idf': idf, 'classifier': classifier, 'model_view': 'e5_data.model_view'}
                scores = predict(payload, tune_urls); point = select_threshold(tune_y, scores, config['primary_fpr_budget'])
                history.append({'epoch': epoch, 'point': point, 'ranking': ranking_metrics(tune_y, scores)})
                if point['phishing_recall'] > best + 1e-12:
                    best = point['phishing_recall']; best_epoch = epoch
                    joblib.dump({**payload, 'classifier': copy.deepcopy(classifier)}, destination / 'model.joblib', compress=3)
                print(json.dumps({'trial': trial['name'], 'epoch': epoch, 'recall': point['phishing_recall']}), flush=True)
                if epoch - best_epoch >= config['early_stopping_patience']: break
            payload = joblib.load(destination / 'model.joblib'); scores = predict(payload, tune_urls)
            np.savez_compressed(destination / 'tune_predictions.npz', labels=tune_y, scores=scores)
            write_json(destination / 'results.json', {'history': history, 'best_epoch': best_epoch,
                'point': select_threshold(tune_y, scores, config['primary_fpr_budget']), 'ranking': ranking_metrics(tune_y, scores),
                'source_weight_factors': trial['phishing_source_factors'],
                'weighted_class_mass': {str(label): float(factors[train_y == label].sum()) for label in [0, 1]}})
            write_json(destination / 'resources.json', resources.finish())
            write_json(destination / 'manifest.json', {'status': 'COMPLETED_E8_TUNE_ONLY_TRIAL',
                'outputs': [describe_file(destination / file) for file in ['model.joblib', 'tune_predictions.npz', 'results.json', 'resources.json']],
                'code': describe_file(Path(__file__))})
        write_json(root / 'trials_complete.json', {'status': 'COMPLETED_THREE_TARGETED_LEXICAL_TRIALS',
            'inputs': [describe_file(root / 'program_plan.json'), describe_file(root / 'train_idf.npy')],
            'trials': [describe_file(root / trial['name'] / 'manifest.json') for trial in config['trials']],
            'check_outcomes_used_for_selection': False})


if __name__ == '__main__': run()
