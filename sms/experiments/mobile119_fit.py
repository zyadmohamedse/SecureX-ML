"""Three class local reviewer. No training rows or nearest-neighbour index in exported weights."""
from trust118_train import *
from scipy.sparse import csr_matrix
from scipy.special import softmax

def weights(t,y):
    # Binary occurrence, with smoothing and no singletons or doubletons.
    a=t.copy()
    a.data[:]=1
    counts=np.vstack([np.asarray(a[y==i].sum(axis=0)).ravel() for i in range(3)])
    rates=(counts+1)/(np.bincount(y)[:,None]+2)
    coefs=np.log(rates/rates.mean(axis=0))
    coefs[:,counts.sum(axis=0)<3]=0
    return np.c_[np.clip(coefs,-2,2),np.zeros(3)].astype('f')
def quantize(w):
    code,scale,b=quant(w)
    return code,scale,b
def project(t,model):
    code,scale,b=model
    return (t@code.T)*scale+b
def classifier(t,y,aux,c):
    a=learn(t,y)
    b=learn(vstack([t,aux],format='csr'),np.r_[y,c],np.r_[np.ones(len(y)),np.full(len(c),.60)])
    return quantize(np.vstack([a,b,weights(t,y)]))
def run(l):
    bank={k:data(l,k) for k in ('main','ots')}
    use=join(bank,'use')
    group=join(bank,'group')
    t=vstack([text(l,k) for k in bank],format='csr')
    y=join(bank,'y')
    keep=np.load(D/f'{l}_118keep.npy')
    aux,c=training(l)
    if l=='en':
        with np.load(D/'en_source116.npz') as f:
            j=f['n']=='weak'
            aux=vstack([aux,load_npz(D/'en_expansion116.npz')[j]],format='csr')
            c=np.r_[c,f['y'][j]]
    # Keep supplemental labels identical across all source refits.
    refs=vstack([t]+[text(l,k) for k in keys(l)[2:]]+[text(l,'audit118')],format='csr')
    j=filter_bank(aux,refs);aux=aux[j];c=c[j]
    print(l,'auxiliary',np.bincount(c),flush=True)
    model=classifier(t[keep],y[keep],aux,c)
    np.savez_compressed(D/f'{l}_119weights.npz',code=model[0],scale=model[1],b=model[2])
    for k in keys(l)+['audit118']:
        np.save(D/f'{l}_119out_{k}.npy',project(text(l,k),model))
    scores=np.full((len(y),9),np.nan)
    for tag in sorted(set(group)):
        train=keep&(group!=tag)
        hold=(group==tag)&use
        train[train]=filter_bank(t[train],t[group==tag])
        assert not np.any(train&use) and not np.any(group[train]==tag)
        if len(set(y[train]))!=3:
            print('unavailable',l,tag,flush=True)
            continue
        print(l,tag,np.bincount(y[train]),flush=True)
        scores[hold]=project(t[hold],classifier(t[train],y[train],aux,c))
    n=len(bank['main']['y'])
    for k,s in [('main',scores[:n]),('ots',scores[n:])]:
        np.save(D/f'{l}_119source_{k}.npy',s)
if __name__=='__main__':
    for l in ('msa','en'):run(l)
