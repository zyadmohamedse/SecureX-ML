"""One compact raw-character CNN experiment; no reserved-test scoring."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import shutil
import time

import numpy as np
import psutil
import torch
from threadpoolctl import threadpool_limits

from url_detection.collect_phishing_v2 import describe_file, iso_utc, utc_now
from url_detection.e1_data import release_inputs, same_identity, write_json
from url_detection.e1_metrics import ranking_metrics, select_threshold, source_slices, threshold_metrics
from url_detection.e2_training import paired_error_comparison
from url_detection.e3_data import tokenizer_from_training, sequence_cache
from url_detection.e3_model import CharacterCNN, load_checkpoint, predict_scores
from url_detection.e3_training import class_weights, feasibility, seed_everything, train_epoch
from url_detection.release_dataset_v2 import check
from url_detection.train_e1 import Resources, error_examples


def verified_e2(root,pointer):
    manifest=json.loads((root/'manifest.json').read_text())
    verified=json.loads((root/'verification.json').read_text())
    if manifest['status']!='COMPLETED_E2_LIGHTGBM_VALIDATION_ONLY' or verified['status']!='VERIFIED_E2_NATIVE_MODEL_PREDICTIONS_ITERATION_AND_THRESHOLD':
        raise ValueError('completed verified E2 required for comparison')
    for identity in manifest['inputs']+manifest['outputs']+manifest['code']+verified['inputs']:check(identity)
    check(verified['code'])
    if not same_identity(pointer['validation'],manifest['inputs'][4]):
        raise ValueError('E2/E3 validation observations differ')
    return manifest,np.load(root/'validation_predictions.npz',allow_pickle=False),json.loads((root/'metrics.json').read_text())


def run(config_path,destination,cache_root):
    if destination.exists():raise ValueError('preserve E3 experiment history')
    if shutil.disk_usage(destination.parent).free<1_500_000_000 or psutil.virtual_memory().available<1_500_000_000:
        raise ValueError('insufficient CPU-training RAM or disk reserve')
    config=json.loads(config_path.read_text())
    if torch.__version__!=config['library_version'] or config['reserved_tests_scored'] or config['hyperparameter_search']:
        raise ValueError('fixed CPU validation-only configuration required')
    torch.set_num_threads(config['cpu_threads']);torch.set_num_interop_threads(1)
    destination.mkdir();cache_root.mkdir(parents=True,exist_ok=True)
    resources=Resources();completed=False
    try:
        pointer_path=Path(config['release_pointer']).resolve()
        pointer,frozen,_=release_inputs(pointer_path)
        e2_root=Path(config['e2_run']).resolve()
        _,e2_predictions,e2_metrics=verified_e2(e2_root,pointer)
        tokenizer=tokenizer_from_training(pointer['train'],**config['encoding'])
        write_json(destination/'tokenizer.json',tokenizer)
        x_train,y_train,_,train_cache,train_counts=sequence_cache(pointer['train'],'TRAIN',tokenizer,cache_root)
        x_val,y_val,metadata,val_cache,val_counts=sequence_cache(pointer['validation'],'VALIDATION',tokenizer,cache_root)
        if not np.array_equal(e2_predictions['labels'],y_val) or not np.array_equal(
                e2_predictions['physical_csv_row_number'],[m['physical_csv_row_number'] for m in metadata]):
            raise ValueError('sequence/feature model validation alignment failed')
        architecture={'vocabulary_size':len(tokenizer['characters'])+3,**config['architecture']}
        print(json.dumps({'stage':'encoding_ready','training_profile':tokenizer['training_profile'],
            'train_encoding_counts':train_counts,'validation_encoding_counts':val_counts}),flush=True)
        with threadpool_limits(limits=config['cpu_threads']):
            pilot=feasibility(x_train,y_train,architecture,config)
            write_json(destination/'feasibility.json',pilot)
            print(json.dumps({'stage':'feasibility_complete',**pilot}),flush=True)
            if pilot['estimated_maximum_training_seconds_without_validation']>config['maximum_training_seconds']*.85:
                raise ValueError('pilot exceeds bounded CPU budget; preserve results and review before full training')
            seed_everything(config['seed']);model=CharacterCNN(**architecture)
            optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
            weights=class_weights(y_train);history=[];best=-1.0;best_epoch=0;stop_reason='maximum_epochs'
            training_started=time.perf_counter()
            for epoch in range(1,config['maximum_epochs']+1):
                if time.perf_counter()-training_started>config['maximum_training_seconds']:
                    stop_reason='training_time_budget';break
                fitted=train_epoch(model,optimizer,x_train,y_train,config,weights,epoch)
                start=time.perf_counter();scores=predict_scores(model,x_val,config['batch_size'])
                if not np.isfinite(scores).all():raise ValueError('nonfinite CNN validation scores')
                selected=select_threshold(y_val,scores,config['validation_fpr_target'])
                ranking=ranking_metrics(y_val,scores)
                clipped=np.clip(scores,1e-7,1-1e-7)
                truth=np.asarray(y_val,dtype=np.float64)
                validation_bce=float(np.mean(-truth*np.log(clipped)-(1-truth)*np.log1p(-clipped)))
                record={'epoch':epoch,'training':fitted,'validation_seconds':time.perf_counter()-start,
                    'unweighted_validation_bce':validation_bce,'validation_ranking':ranking,
                    'validation_operating_point':selected}
                history.append(record)
                if selected['phishing_recall']>best+1e-12:
                    best=selected['phishing_recall'];best_epoch=epoch
                    torch.save({'architecture':architecture,'state_dict':model.state_dict(),'epoch':epoch,
                        'seed':config['seed'],'training_config':config},destination/'best_model.pt')
                write_json(destination/'training_history.json',{'epochs':history,'best_epoch':best_epoch,'status':'RUNNING'})
                print(json.dumps({'stage':'epoch_complete',**record,'best_epoch':best_epoch}),flush=True)
                if epoch-best_epoch>=config['patience_epochs']:
                    stop_reason='validation_recall_patience';break
            if not best_epoch:raise ValueError('no complete CNN checkpoint')
            selected_model,checkpoint=load_checkpoint(destination/'best_model.pt')
            scores=predict_scores(selected_model,x_val,config['batch_size'])
            selected=select_threshold(y_val,scores,config['validation_fpr_target']);ranking=ranking_metrics(y_val,scores)
            expected=history[best_epoch-1]['validation_operating_point']['phishing_recall']
            if abs(selected['phishing_recall']-expected)>1e-12:raise ValueError('best CNN checkpoint prediction differs')
        write_json(destination/'training_history.json',{'status':'COMPLETED','best_epoch':best_epoch,
            'stop_reason':stop_reason,'epochs':history})
        metrics={'scope':'VALIDATION development only; same set selects epoch and threshold',
            'ranking':ranking,'selected_validation_operating_point':selected,
            'threshold_0_5_diagnostic':threshold_metrics(y_val,scores,.5),'target_fpr':config['validation_fpr_target'],
            'source_slices_at_selected_threshold':source_slices(y_val,scores,metadata,selected['threshold']),
            'reserved_tests_scored':False,'production_threshold_approved':False,
            'score_interpretation':'Class-balanced loss and source distribution do not yield calibrated deployment probabilities.'}
        write_json(destination/'metrics.json',metrics)
        write_json(destination/'threshold.json',{'threshold':selected['threshold'],'operator':'>=',
            'positive_label':'PHISHING','selection_split':'VALIDATION','production_approved':False,
            'tokenizer':describe_file(destination/'tokenizer.json')})
        write_json(destination/'encoding_report.json',{'train':train_counts,'validation':val_counts,
            'maximum_length':tokenizer['maximum_length'],'head_length':tokenizer['head_length'],
            'tail_length':tokenizer['tail_length'],'vocabulary_size':architecture['vocabulary_size']})
        write_json(destination/'error_review.json',{'validation_release_file':pointer['validation'],
            'threshold':selected['threshold'],'examples':error_examples(y_val,scores,metadata,selected['threshold'])})
        np.savez_compressed(destination/'validation_predictions.npz',labels=y_val,scores=scores,
            physical_csv_row_number=np.array([r['physical_csv_row_number'] for r in metadata],dtype=np.int64))
        comparison={'e2_run_manifest':describe_file(e2_root/'manifest.json'),'same_validation_observations':True,
            'e2_operating_point':e2_metrics['selected_validation_operating_point'],'e3_operating_point':selected,
            'e2_ranking':e2_metrics['ranking'],'e3_ranking':ranking,
            'paired_errors':paired_error_comparison(y_val,e2_predictions['scores'],scores,
                e2_metrics['selected_validation_operating_point']['threshold'],selected['threshold']),
            'note':'Development error complementarity alone is insufficient to approve a hybrid; no combination trained.'}
        write_json(destination/'comparison_e2.json',comparison)
        for identity in [pointer['frozen_manifest'],pointer['train'],pointer['validation'],train_cache,val_cache]:check(identity)
        for identity in frozen['artifacts']:check(identity)
        resource_data=resources.finish()
        resource_data.update({'training_and_epoch_validation_seconds':time.perf_counter()-training_started,
            'parameter_count':sum(p.numel() for p in selected_model.parameters()),
            'checkpoint_bytes':(destination/'best_model.pt').stat().st_size,'device':'cpu',
            'cuda_build':torch.version.cuda,'numerical_threads':config['cpu_threads'],
            'epochs_completed':len(history),'best_epoch':best_epoch,
            'android_compatibility':'Small FP32 state dictionary only; no Android export, quantization or device evaluation.'})
        write_json(destination/'resources.json',resource_data)
        names=['best_model.pt','tokenizer.json','feasibility.json','training_history.json','metrics.json',
            'threshold.json','encoding_report.json','error_review.json','validation_predictions.npz',
            'comparison_e2.json','resources.json']
        manifest={'status':'COMPLETED_E3_CHARACTER_CNN_VALIDATION_ONLY','created_at':iso_utc(utc_now()),
            'inputs':[describe_file(config_path),describe_file(pointer_path),pointer['frozen_manifest'],
                pointer['train'],pointer['validation'],describe_file(e2_root/'manifest.json'),train_cache,val_cache],
            'outputs':[describe_file(destination/name) for name in names],
            'code':[describe_file(Path(__file__).with_name(name)) for name in
                ['train_e3.py','e3_data.py','e3_model.py','e3_training.py','e1_data.py','e1_metrics.py','e2_training.py','train_e1.py']],
            'architecture':architecture,'parameter_count':resource_data['parameter_count'],
            'best_epoch':best_epoch,'epochs_completed':len(history),'stop_reason':stop_reason,
            'training_rows':len(y_train),'validation_rows':len(y_val),'vocabulary_fit_split':'TRAIN',
            'input':'raw case-preserved Unicode character sequences, not engineered features',
            'versions':{name:importlib.metadata.version(name) for name in ['torch','numpy','scipy','scikit-learn','lightgbm','psutil']},
            'reserved_tests_scored':False,'dataset_changed':False,'hybrid_trained':False,'hyperparameter_search':False,
            'limitations':frozen['limitations']+['Finite context truncates overlong inputs with an explicit head/tail marker; unknown validation symbols map to neutral UNK.',
                'Epoch and threshold use the same validation observations; performance is optimistic development evidence.',
                'Single compact architecture and seed; no Android runtime or production approval.']}
        write_json(destination/'manifest.json',manifest);completed=True
        print(json.dumps({'status':manifest['status'],'best_epoch':best_epoch,'epochs_completed':len(history),
            'validation_ranking':ranking,'selected_operating_point':selected,'resources':resource_data}),flush=True)
    finally:
        if not completed:write_json(destination/'failed_run_resources.json',resources.finish())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=Path('configs/e3_character_cnn.json'))
    parser.add_argument('--destination',type=Path,required=True)
    parser.add_argument('--cache-root',type=Path,default=Path('data/interim/e3_sequence_cache'))
    args=parser.parse_args();run(args.config.resolve(),args.destination.resolve(),args.cache_root.resolve())
