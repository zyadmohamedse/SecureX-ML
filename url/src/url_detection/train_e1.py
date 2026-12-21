"""Train one interpretable E1 baseline; tune on validation, reserve all tests."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import shutil
import threading
import time
import warnings

import joblib
import numpy as np
import psutil
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from url_detection.collect_phishing_v2 import describe_file, iso_utc, utc_now
from url_detection.e1_data import FEATURES, feature_cache, release_inputs, write_json
from url_detection.e1_metrics import ranking_metrics, select_threshold, source_slices, threshold_metrics
from url_detection.release_dataset_v2 import check


class Resources:
    def __init__(self):
        self.process=psutil.Process(); self.stop=threading.Event();self.peak=0
        self.started=time.perf_counter();self.cpu_started=self.process.cpu_times()
        self.before=self.snapshot()
        self.thread=threading.Thread(target=self.poll,daemon=True);self.thread.start()

    def snapshot(self):
        return {'available_ram_bytes':psutil.virtual_memory().available,
            'free_disk_bytes':{p:shutil.disk_usage(p).free for p in ['C:/','E:/']}}

    def poll(self):
        while not self.stop.is_set():
            info=self.process.memory_info()
            self.peak=max(self.peak,info.rss,getattr(info,'peak_wset',0))
            self.stop.wait(.1)

    def finish(self):
        self.stop.set();self.thread.join();cpu=self.process.cpu_times()
        return {'elapsed_seconds':time.perf_counter()-self.started,'peak_process_working_set_bytes':self.peak,
            'process_cpu_seconds':cpu.user+cpu.system-self.cpu_started.user-self.cpu_started.system,
            'before':self.before,'after':self.snapshot(),
            'note':'Process working set includes libraries, caches, feature extraction and training; not whole-system peak RAM.'}


def fit_model(x,y,parameters):
    pipeline=make_pipeline(StandardScaler(),LogisticRegression(**parameters))
    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter('always')
        pipeline.fit(x,y)
    if any(issubclass(w.category,ConvergenceWarning) for w in recorded):
        raise RuntimeError('Logistic Regression did not converge; preserve failed run for review')
    return pipeline,[str(w.message) for w in recorded]


def error_examples(y,scores,metadata,threshold):
    result={}
    for name,mask,order in [('false_positives',(y==0)&(scores>=threshold),-scores),
                           ('false_negatives',(y==1)&(scores<threshold),scores)]:
        indices=np.flatnonzero(mask)
        indices=indices[np.argsort(order[indices],kind='stable')[:30]]
        result[name]=[{**metadata[int(i)],'phishing_score':float(scores[i]),
            'true_label':'PHISHING' if y[i] else 'BENIGN'} for i in indices]
    return result


def run(config_path,destination,cache_root):
    if destination.exists():raise ValueError('preserve experiment history; choose a new destination')
    if shutil.disk_usage(destination.parent).free<1_000_000_000 or psutil.virtual_memory().available<1_500_000_000:
        raise ValueError('insufficient available RAM or output disk headroom')
    if shutil.disk_usage('C:/').free<500_000_000:raise ValueError('insufficient Windows disk headroom')
    config=json.loads(config_path.read_text())
    if config['reserved_tests_scored'] or config['hyperparameter_search']:
        raise ValueError('E1 runner supports a single fixed configuration and validation only')
    destination.mkdir();cache_root.mkdir(parents=True,exist_ok=True)
    resources=Resources();completed=False
    try:
        pointer_path=Path(config['release_pointer']).resolve()
        pointer,frozen,extractor_identity=release_inputs(pointer_path)
        print(json.dumps({'stage':'identities_verified','release':frozen['release_version'],
            'train_rows':pointer['train']['rows'],'validation_rows':pointer['validation']['rows']}),flush=True)
        feature_started=time.perf_counter()
        x_train,y_train,_,train_cache=feature_cache(pointer['train'],'TRAIN',cache_root)
        x_val,y_val,metadata,val_cache=feature_cache(pointer['validation'],'VALIDATION',cache_root)
        feature_seconds=time.perf_counter()-feature_started
        with threadpool_limits(limits=config['cpu_threads']):
            start=time.perf_counter()
            model,fit_warnings=fit_model(x_train,y_train,config['model'])
            fit_seconds=time.perf_counter()-start
            positive_column=list(model[-1].classes_).index(1)
            scores=model.predict_proba(x_val)[:,positive_column]
            if not np.isfinite(scores).all():raise ValueError('invalid model predictions')
            selected=select_threshold(y_val,scores,config['validation_fpr_target'])
            threshold=selected['threshold']
            print(json.dumps({'stage':'validation_complete','fit_seconds':fit_seconds,
                'selected_operating_point':selected}),flush=True)
            batch=x_val[:min(1024,len(x_val))]
            model.predict_proba(batch)
            elapsed=[]
            for _ in range(20):
                start=time.perf_counter();model.predict_proba(batch);elapsed.append(time.perf_counter()-start)
            model_path=destination/'model.joblib'
            joblib.dump(model,model_path,compress=3)
            reloaded=joblib.load(model_path)
            if not np.allclose(reloaded.predict_proba(batch),model.predict_proba(batch),rtol=1e-12,atol=1e-12):
                raise ValueError('saved-model prediction round trip failed')
        ranking=ranking_metrics(y_val,scores)
        metrics={'scope':'VALIDATION only; same set selects threshold, so selected metrics are optimistic development estimates',
            'ranking':ranking,'threshold_0_5_diagnostic':threshold_metrics(y_val,scores,.5),
            'selected_validation_operating_point':selected,
            'target_fpr':config['validation_fpr_target'],
            'production_threshold_approved':False,'reserved_tests_scored':False,
            'source_slices_at_selected_threshold':source_slices(y_val,scores,metadata,threshold),
            'score_interpretation':'Balanced class weighting and source prevalence mean these scores are not calibrated production probabilities.'}
        write_json(destination/'metrics.json',metrics)
        coefficients=[{'feature':name,'standardized_coefficient':float(value)}
            for name,value in zip(FEATURES,model[-1].coef_[0])]
        coefficients.sort(key=lambda row:abs(row['standardized_coefficient']),reverse=True)
        write_json(destination/'coefficients.json',{'features':coefficients,'intercept':float(model[-1].intercept_[0]),
            'note':'Conditional associations per training standard deviation; correlated features and source artifacts prevent causal interpretation.'})
        write_json(destination/'error_review.json',{'validation_release_file':pointer['validation'],
            'threshold':threshold,'examples':error_examples(y_val,scores,metadata,threshold),
            'note':'Hashed URLs and physical row pointers recover originals; labels are not automatically changed.'})
        np.savez_compressed(destination/'validation_predictions.npz',labels=y_val,scores=scores,
            physical_csv_row_number=np.array([r['physical_csv_row_number'] for r in metadata],dtype=np.int64))
        threshold_data={'threshold':threshold,'positive_label':'PHISHING','operator':'>=',
            'selection':config['threshold_selection'],'selection_split':'VALIDATION','fpr_target':config['validation_fpr_target'],
            'production_approved':False,'ordered_features':FEATURES}
        write_json(destination/'threshold.json',threshold_data)
        for identity in [pointer['frozen_manifest'],pointer['train'],pointer['validation'],extractor_identity,train_cache,val_cache]:check(identity)
        for identity in frozen['artifacts']:check(identity)
        resources_data=resources.finish()
        resources_data.update({'feature_preparation_seconds':feature_seconds,'fit_seconds':fit_seconds,
            'model_bytes':model_path.stat().st_size,'blas_openmp_thread_limit':config['cpu_threads'],
            'batch_predict_1024_or_less_median_ms':float(np.median(elapsed)*1000),
            'amortized_predict_microseconds_per_row':float(np.median(elapsed)/len(batch)*1e6),
            'latency_note':'Desktop batch numerical prediction only; excludes URL feature extraction, cold load and Android runtime.',
            'android_compatibility':'not tested or exported; joblib is a Python research artifact, not an Android model'})
        write_json(destination/'resources.json',resources_data)
        inputs=[describe_file(config_path),describe_file(pointer_path),pointer['frozen_manifest'],
            pointer['train'],pointer['validation'],train_cache,val_cache]
        code=[describe_file(Path(__file__).with_name(name)) for name in
            ['train_e1.py','e1_data.py','e1_metrics.py','features.py']]
        output_names=['model.joblib','metrics.json','coefficients.json','error_review.json',
            'validation_predictions.npz','threshold.json','resources.json']
        manifest={'status':'COMPLETED_E1_LOGISTIC_REGRESSION_VALIDATION_ONLY','created_at':iso_utc(utc_now()),
            'inputs':inputs,'outputs':[describe_file(destination/name) for name in output_names],
            'code':code,'feature_order':FEATURES,'model_parameters':model[-1].get_params(),
            'solver_iterations':list(map(int,model[-1].n_iter_)),'converged':True,'fit_warnings':fit_warnings,
            'versions':{name:importlib.metadata.version(name) for name in ['numpy','scipy','scikit-learn','joblib','tldextract','threadpoolctl','psutil']},
            'train_class_counts':{name:int(np.sum(y_train==value)) for name,value in [('BENIGN',0),('PHISHING',1)]},
            'validation_class_counts':{name:int(np.sum(y_val==value)) for name,value in [('BENIGN',0),('PHISHING',1)]},
            'reserved_test_policy':'Reserved files checked by checksum only; no test rows parsed, features extracted or predictions made.',
            'reserved_tests_scored':False,'dataset_changed':False,'hyperparameter_search':False,
            'limitations':frozen['limitations']+['Threshold selected and described on the same validation data, not an unbiased final evaluation.',
                'Fixed engineered features and a linear decision boundary are an interpretable baseline, not a selected production winner.']}
        write_json(destination/'manifest.json',manifest);completed=True
        print(json.dumps({'status':manifest['status'],'validation_ranking':ranking,
            'selected_operating_point':selected,'resources':resources_data}),flush=True)
    finally:
        if not completed:
            write_json(destination/'failed_run_resources.json',resources.finish())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path('configs/e1_logistic_regression.json'))
    parser.add_argument('--destination',type=Path,required=True)
    parser.add_argument('--cache-root',type=Path,default=Path('data/interim/e1_feature_cache'))
    args=parser.parse_args();run(args.config.resolve(),args.destination.resolve(),args.cache_root.resolve())
