"""Bounded deterministic CPU optimization and a discarded TRAIN-only pilot."""
import time
import numpy as np
import torch
from torch import nn

from url_detection.e3_model import CharacterCNN


def seed_everything(seed):
    np.random.seed(seed);torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def class_weights(labels):
    counts=np.bincount(np.asarray(labels,dtype=np.int64),minlength=2)
    if len(counts)!=2 or np.any(counts==0):raise ValueError('both admitted training classes required')
    return torch.tensor(len(labels)/(2.0*counts),dtype=torch.float32)


def train_epoch(model,optimizer,tokens,labels,config,weights,epoch,max_batches=None,log=True):
    model.train();loss_function=nn.BCEWithLogitsLoss(reduction='none')
    indices=np.random.default_rng(config['seed']+epoch).permutation(len(labels))
    total_loss=0.0;seen=0;started=time.perf_counter()
    for step,start in enumerate(range(0,len(indices),config['batch_size'])):
        if max_batches is not None and step>=max_batches:break
        chosen=indices[start:start+config['batch_size']]
        batch=torch.from_numpy(np.array(tokens[chosen],dtype=np.int64))
        y=torch.from_numpy(np.array(labels[chosen],dtype=np.int64))
        optimizer.zero_grad(set_to_none=True)
        losses=loss_function(model(batch),y.float())
        loss=(losses*weights[y]).mean()
        if not torch.isfinite(loss):raise ValueError('nonfinite CNN training loss')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip_norm'],error_if_nonfinite=True)
        optimizer.step();seen+=len(chosen);total_loss+=float(loss.detach())*len(chosen)
        if log and (step+1)%500==0:
            print({'stage':'cnn_train','epoch':epoch,'rows':seen,'seconds':round(time.perf_counter()-started,2)},flush=True)
    return {'weighted_bce':total_loss/seen,'rows':seen,'seconds':time.perf_counter()-started}


def feasibility(tokens,labels,architecture,config):
    seed_everything(config['seed']);model=CharacterCNN(**architecture)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    weights=class_weights(labels)
    # Warm up kernels on TRAIN only, discard this model after the timing pilot.
    train_epoch(model,optimizer,tokens,labels,config,weights,0,max_batches=4,log=False)
    measured=train_epoch(model,optimizer,tokens,labels,config,weights,0,max_batches=32,log=False)
    estimate=measured['seconds']/measured['rows']*len(labels)
    result={'pilot_rows':measured['rows'],'pilot_train_seconds':measured['seconds'],
        'estimated_full_train_epoch_seconds':estimate,
        'estimated_maximum_training_seconds_without_validation':estimate*config['maximum_epochs'],
        'parameter_count':sum(p.numel() for p in model.parameters()),'device':'cpu',
        'pilot_weights_retained':False,
        'note':'TRAIN-only timing pilot with warm kernels; no validation performance measured. Full training restarts at the recorded seed.'}
    del model,optimizer
    return result
