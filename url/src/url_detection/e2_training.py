"""Native CPU LightGBM fit and business-aligned validation early stopping."""
import lightgbm as lgb
import numpy as np
from sklearn.metrics import average_precision_score

from url_detection.e1_data import FEATURES
from url_detection.e1_metrics import select_threshold


def balanced_weights(labels):
    labels=np.asarray(labels)
    if not len(labels) or set(np.unique(labels))!={0,1}:
        raise ValueError('both admitted binary training classes required')
    counts=np.bincount(labels.astype(np.int64),minlength=2)
    return len(labels)/(2.0*counts[labels.astype(np.int64)])


def validation_metric(scores,dataset):
    labels=dataset.get_label()
    selected=select_threshold(labels,scores,.01)
    return [('recall_at_fpr_1pct',selected['phishing_recall'],True),
        ('average_precision',float(average_precision_score(labels,scores)),True)]


def fit_tree(x_train,y_train,x_val,y_val,config):
    if config['validation_fpr_target']!=.01 or config['early_stopping_metric']!='recall_at_fpr_1pct':
        raise ValueError('this E2 callback requires the recorded 1% FPR selection policy')
    if x_train.shape[1]!=len(FEATURES) or x_val.shape[1]!=len(FEATURES):
        raise ValueError('fixed feature schema required')
    train=lgb.Dataset(x_train,label=y_train,weight=balanced_weights(y_train),feature_name=list(FEATURES))
    validation=lgb.Dataset(x_val,label=y_val,reference=train,feature_name=list(FEATURES))
    history={}
    model=lgb.train(config['parameters'],train,num_boost_round=config['maximum_rounds'],
        valid_sets=[validation],valid_names=['validation'],feval=validation_metric,
        callbacks=[lgb.early_stopping(config['early_stopping_rounds'],first_metric_only=True,verbose=False),
            lgb.record_evaluation(history),lgb.log_evaluation(50)])
    if not 0<model.best_iteration<=config['maximum_rounds']:
        raise ValueError('missing bounded best iteration')
    return model,history


def paired_error_comparison(labels,e1_scores,e2_scores,e1_threshold,e2_threshold):
    labels=np.asarray(labels)
    if len(labels)!=len(e1_scores) or len(labels)!=len(e2_scores):
        raise ValueError('aligned identical validation observations required')
    a=np.asarray(e1_scores)>=e1_threshold;b=np.asarray(e2_scores)>=e2_threshold
    result={}
    for name,mask in [('phishing',labels==1),('benign',labels==0)]:
        correct_a=a==labels;correct_b=b==labels
        result[name]={'rows':int(np.sum(mask)),
            'both_correct':int(np.sum(mask&correct_a&correct_b)),
            'only_e1_correct':int(np.sum(mask&correct_a&~correct_b)),
            'only_e2_correct':int(np.sum(mask&~correct_a&correct_b)),
            'both_wrong':int(np.sum(mask&~correct_a&~correct_b))}
    result['note']='Paired development errors at separately selected thresholds. No hybrid or independent significance claim.'
    return result
