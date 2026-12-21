"""Validation-only metrics and deterministic low-FPR threshold selection."""
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score, roc_curve


def threshold_metrics(y, scores, threshold):
    y=np.asarray(y);scores=np.asarray(scores)
    if len(y)!=len(scores) or not len(y) or not np.isfinite(scores).all():
        raise ValueError('nonempty finite aligned labels and scores required')
    if not set(np.unique(y)) <= {0,1} or not np.isfinite(threshold):
        raise ValueError('binary labels and finite threshold required')
    tn,fp,fn,tp=map(int,confusion_matrix(y,scores>=threshold,labels=[0,1]).ravel())
    return {'rows':len(y),'threshold':float(threshold),'true_negatives':tn,'false_positives':fp,
        'false_negatives':fn,'true_positives':tp,'phishing_recall':tp/(tp+fn) if tp+fn else None,
        'phishing_precision':tp/(tp+fp) if tp+fp else None,
        'false_positive_rate':fp/(fp+tn) if fp+tn else None,
        'phishing_f1':2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.0}


def select_threshold(y,scores,max_fpr=.01):
    y=np.asarray(y);scores=np.asarray(scores)
    if set(np.unique(y))!={0,1} or not np.isfinite(scores).all() or len(y)!=len(scores):
        raise ValueError('both binary classes and finite aligned scores required')
    if not 0<=max_fpr<1:raise ValueError('invalid FPR target')
    fp,tp,thresholds=roc_curve(y,scores,drop_intermediate=False)
    thresholds[~np.isfinite(thresholds)]=np.nextafter(scores.max(),np.inf)
    eligible=np.flatnonzero(fp<=max_fpr)
    # Max recall, then lower FPR, then higher threshold. Ties stay indivisible.
    order=np.lexsort((-thresholds[eligible],fp[eligible],-tp[eligible]))
    threshold=float(thresholds[eligible[order[0]]])
    result=threshold_metrics(y,scores,threshold)
    if result['false_positive_rate']>max_fpr:raise AssertionError('threshold target violated')
    return result


def ranking_metrics(y,scores):
    return {'average_precision_pr_auc':float(average_precision_score(y,scores)),
        'pr_auc_definition':'non-interpolated average precision, not trapezoidal PR integration',
        'roc_auc':float(roc_auc_score(y,scores)), 'phishing_prevalence':float(np.mean(y))}


def source_slices(y,scores,metadata,threshold):
    primary,contributions={},{}
    for index,row in enumerate(metadata):
        primary.setdefault(row['source'],[]).append(index)
        for source in set(row['provenance_sources']):
            contributions.setdefault(source,[]).append(index)
    def calculate(groups):
        return {source:threshold_metrics(y[indices],scores[indices],threshold)
            for source,indices in sorted(groups.items())}
    return {'representative_source':calculate(primary),'contributing_sources':calculate(contributions),
        'note':'Source groups can contain one label; unavailable precision/recall/FPR is null. Contributing-source groups overlap.'}
