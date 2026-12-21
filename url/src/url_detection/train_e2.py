"""One E2 boosted-tree experiment on pinned E1 feature caches; no test scoring."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import shutil
import time

import lightgbm as lgb
import numpy as np
import psutil
from threadpoolctl import threadpool_limits

from url_detection.collect_phishing_v2 import describe_file, iso_utc, utc_now
from url_detection.e1_data import FEATURES, feature_cache, release_inputs, write_json, same_identity
from url_detection.e1_metrics import ranking_metrics, select_threshold, source_slices, threshold_metrics
from url_detection.e2_training import fit_tree, paired_error_comparison
from url_detection.release_dataset_v2 import check
from url_detection.train_e1 import Resources, error_examples


def verified_e1(root,pointer):
    path=root/'manifest.json';manifest=json.loads(path.read_text())
    verified=json.loads((root/'verification.json').read_text())
    if manifest['status']!='COMPLETED_E1_LOGISTIC_REGRESSION_VALIDATION_ONLY':
        raise ValueError('completed E1 required for comparison')
    if verified['status']!='VERIFIED_E1_SAVED_MODEL_VALIDATION_AND_TRAIN_ONLY_SCALING':
        raise ValueError('verified E1 required for comparison')
    for identity in manifest['inputs']+manifest['outputs']+manifest['code']+verified['inputs']:
        check(identity)
    if not same_identity(pointer['validation'],manifest['inputs'][4]) or manifest['feature_order']!=list(FEATURES):
        raise ValueError('E1 and E2 validation/features differ')
    saved=np.load(root/'validation_predictions.npz',allow_pickle=False)
    metrics=json.loads((root/'metrics.json').read_text())
    return manifest,saved,metrics


def run(config_path,destination,cache_root):
    if destination.exists():raise ValueError('preserve experiment history')
    if shutil.disk_usage(destination.parent).free<1_000_000_000 or psutil.virtual_memory().available<1_500_000_000:
        raise ValueError('insufficient RAM/disk headroom')
    config=json.loads(config_path.read_text())
    if config['reserved_tests_scored'] or config['hyperparameter_search'] or lgb.__version__!=config['library_version']:
        raise ValueError('single fixed compatible validation-only E2 experiment required')
    destination.mkdir();resources=Resources();completed=False
    try:
        pointer_path=Path(config['release_pointer']).resolve()
        pointer,frozen,extractor=release_inputs(pointer_path)
        e1_root=Path(config['e1_run']).resolve()
        e1_manifest,e1_predictions,e1_metrics=verified_e1(e1_root,pointer)
        x_train,y_train,_,train_cache=feature_cache(pointer['train'],'TRAIN',cache_root)
        x_val,y_val,metadata,val_cache=feature_cache(pointer['validation'],'VALIDATION',cache_root)
        if not np.array_equal(e1_predictions['labels'],y_val) or not np.array_equal(
                e1_predictions['physical_csv_row_number'],[r['physical_csv_row_number'] for r in metadata]):
            raise ValueError('paired E1/E2 observation alignment failed')
        if not all(same_identity(current,old) for current,old in zip([train_cache,val_cache],e1_manifest['inputs'][-2:])):
            raise ValueError('E2 must reuse the exact verified E1 feature caches')
        print(json.dumps({'stage':'inputs_verified','train_rows':len(y_train),'validation_rows':len(y_val),
            'features':len(FEATURES),'library':lgb.__version__}),flush=True)
        with threadpool_limits(limits=2):
            started=time.perf_counter();model,history=fit_tree(x_train,y_train,x_val,y_val,config)
            fit_seconds=time.perf_counter()-started
            scores=model.predict(x_val,num_iteration=model.best_iteration,num_threads=2)
            selected=select_threshold(y_val,scores,config['validation_fpr_target'])
            ranking=ranking_metrics(y_val,scores);threshold=selected['threshold']
            model_path=destination/'model.txt';model.save_model(str(model_path),num_iteration=model.best_iteration)
            reloaded=lgb.Booster(model_file=str(model_path))
            np.testing.assert_allclose(scores,reloaded.predict(x_val,num_threads=2),rtol=1e-12,atol=1e-12)
            batch=x_val[:1024];model.predict(batch,num_threads=2);timings=[]
            for _ in range(20):
                start=time.perf_counter();model.predict(batch,num_threads=2);timings.append(time.perf_counter()-start)
        metrics={'scope':'VALIDATION development only; used for early stopping and threshold selection, not unbiased final evaluation',
            'ranking':ranking,'threshold_0_5_diagnostic':threshold_metrics(y_val,scores,.5),
            'selected_validation_operating_point':selected,'target_fpr':config['validation_fpr_target'],
            'source_slices_at_selected_threshold':source_slices(y_val,scores,metadata,threshold),
            'production_threshold_approved':False,'reserved_tests_scored':False,
            'score_interpretation':'Class-balanced training scores are not calibrated production probabilities.'}
        write_json(destination/'metrics.json',metrics)
        write_json(destination/'threshold.json',{'threshold':threshold,'operator':'>=','positive_label':'PHISHING',
            'selection_split':'VALIDATION','selection':config['threshold_selection'],
            'ordered_features':FEATURES,'production_approved':False})
        write_json(destination/'learning_curve.json',{'best_iteration':model.best_iteration,
            'executed_iterations':len(history['validation']['recall_at_fpr_1pct']),
            'early_stopping_metric':config['early_stopping_metric'],'history':history})
        importance=[{'feature':name,'gain':float(gain),'split_count':int(count)} for name,gain,count in zip(
            FEATURES,model.feature_importance('gain'),model.feature_importance('split'))]
        importance.sort(key=lambda row:row['gain'],reverse=True)
        write_json(destination/'feature_importance.json',{'features':importance,
            'note':'Training split gain is not causal importance and can be shared between correlated features.'})
        write_json(destination/'error_review.json',{'validation_release_file':pointer['validation'],
            'threshold':threshold,'examples':error_examples(y_val,scores,metadata,threshold)})
        np.savez_compressed(destination/'validation_predictions.npz',labels=y_val,scores=scores,
            physical_csv_row_number=np.array([r['physical_csv_row_number'] for r in metadata],dtype=np.int64))
        comparison={'e1_run_manifest':describe_file(e1_root/'manifest.json'),
            'same_validation_and_feature_caches':True,
            'e1_ranking':e1_metrics['ranking'],'e2_ranking':ranking,
            'e1_operating_point':e1_metrics['selected_validation_operating_point'],'e2_operating_point':selected,
            'paired_errors':paired_error_comparison(y_val,e1_predictions['scores'],scores,
                e1_metrics['selected_validation_operating_point']['threshold'],threshold),
            'note':'Validation comparison, not production winner selection. E2 additionally adapts tree count to validation; final evaluation remains reserved.'}
        write_json(destination/'comparison_e1.json',comparison)
        for identity in [pointer['frozen_manifest'],pointer['train'],pointer['validation'],extractor,train_cache,val_cache]:check(identity)
        for identity in frozen['artifacts']:check(identity)
        resource_data=resources.finish()
        resource_data.update({'fit_seconds':fit_seconds,'model_bytes':model_path.stat().st_size,
            'best_iteration':model.best_iteration,'saved_trees':reloaded.num_trees(),
            'numerical_threads':2,'batch_predict_1024_median_ms':float(np.median(timings)*1000),
            'amortized_prediction_us_per_row':float(np.median(timings)*1e6/len(batch)),
            'latency_scope':'Desktop warm batch numerical prediction; no feature extraction or Android runtime.',
            'android_compatibility':'Native model saved, but Android loading, feature parity and device performance untested.'})
        write_json(destination/'resources.json',resource_data)
        names=['model.txt','metrics.json','threshold.json','learning_curve.json','feature_importance.json',
            'error_review.json','validation_predictions.npz','comparison_e1.json','resources.json']
        manifest={'status':'COMPLETED_E2_LIGHTGBM_VALIDATION_ONLY','created_at':iso_utc(utc_now()),
            'inputs':[describe_file(config_path),describe_file(pointer_path),pointer['frozen_manifest'],
                pointer['train'],pointer['validation'],describe_file(e1_root/'manifest.json'),train_cache,val_cache],
            'outputs':[describe_file(destination/name) for name in names],
            'code':[describe_file(Path(__file__).with_name(name)) for name in
                ['train_e2.py','e2_training.py','e1_data.py','e1_metrics.py','features.py','train_e1.py']],
            'parameters':config['parameters'],'feature_order':FEATURES,'best_iteration':model.best_iteration,
            'versions':{name:importlib.metadata.version(name) for name in ['lightgbm','numpy','scipy','scikit-learn','psutil','threadpoolctl']},
            'class_weight_policy':'N/(2*class_count) computed on TRAIN only; unweighted validation',
            'training_rows':len(y_train),'validation_rows':len(y_val),'reserved_tests_scored':False,
            'hyperparameter_search':False,'dataset_changed':False,'xgboost_trained':False,
            'limitations':frozen['limitations']+['Validation selects both tree count and threshold; all reported development performance is optimistic.',
                'Only one fixed boosted-tree configuration; no production or Android approval.']}
        write_json(destination/'manifest.json',manifest);completed=True
        print(json.dumps({'status':manifest['status'],'best_iteration':model.best_iteration,
            'validation_ranking':ranking,'selected_operating_point':selected,'resources':resource_data}),flush=True)
    finally:
        if not completed:write_json(destination/'failed_run_resources.json',resources.finish())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path('configs/e2_lightgbm.json'))
    parser.add_argument('--destination',type=Path,required=True)
    parser.add_argument('--cache-root',type=Path,default=Path('data/interim/e1_feature_cache'))
    args=parser.parse_args();run(args.config.resolve(),args.destination.resolve(),args.cache_root.resolve())
