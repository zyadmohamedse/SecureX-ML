"""Auxiliary transfer in a raw-text portable model. Exclude all known evaluation neighbours."""
from committee121 import *
from scipy.sparse import save_npz
from sklearn.svm import LinearSVC
def auxbank(l):
    X,y=training(l)
    pools=[(X,y,'previous')]
    if l=='en':
        with np.load(D/'en_source116.npz') as a:
            for source in ['teacher_written','teacher_real','weak']:
                j=a['n']==source
                pools.append((load_npz(D/'en_expansion116.npz')[j],a['y'][j],source))
    refs=vstack([text(l,k) for k in keys(l)+['audit118','blind119']],format='csr')
    accepted=[];labels=[];source=[]
    for t,c,s in pools:
        ok=filter_bank(t,refs)
        accepted.append(t[ok]);labels.append(c[ok]);source.extend([s]*sum(ok))
        print(l,s,np.bincount(c[ok]),flush=True)
    return vstack(accepted,format='csr'),np.concatenate(labels),np.array(source)
def fit(t,y,aux,c,g):
    blocks=[learn(t,y)]
    for use,weight in [(g!='teacher_written',.5),(np.ones(len(c),bool),1)]:
        blocks.append(learn(vstack([t,aux[use]],format='csr'),np.r_[y,c[use]],np.r_[np.ones(len(y)),np.full(sum(use),weight)]))
    blocks.append(learn(aux,c))
    return quantize(np.vstack(blocks))
def trial(m):
    local,real,allmix,external=m.transpose(1,0,2)
    for name,p in [('local',local),('real',real),('mix',allmix),('external',external)]:
        yield name,p[:,1]>0,p[:,2]>0
    for name,p in [('avg',(local+allmix+real)/3),('low',np.minimum(real,allmix)),('cross',np.minimum(external,allmix))]:
        for minimum in [0,.25,.5,.75,1]:
            yield name+str(minimum),p[:,1]>minimum,p[:,2]>minimum
def run(l):
    bank={k:data(l,k) for k in ('main','ots')}
    T=vstack([text(l,k) for k in bank],format='csr')
    keep=np.load(D/f'{l}_118keep.npy')
    g=join(bank,'group');y=join(bank,'y');use=join(bank,'use')
    assert not (keep&use).any()
    aux,c,src=auxbank(l)
    model=fit(T[keep],y[keep],aux,c,src)
    np.savez(D/f'{l}_bridge121.npz',code=model[0],scale=model[1],bias=model[2])
    held=np.full((len(y),4,3),np.nan)
    for source in sorted(set(g[use])):
        j=keep&(g!=source)
        j[j]=filter_bank(T[j],T[g==source])
        test=use&(g==source)
        # Suppress same named auxiliary group. No unseen-source claim for earlier mixed pools.
        ok=src!=source
        if len(set(y[j]))<3:
            merged=learn(vstack([T[j],aux[ok]],format='csr'),np.r_[y[j],c[ok]])
            p=predict(T[test],quantize(np.vstack([merged,learn(aux[ok],c[ok])])))
            held[test,1:]=p[:,[0,0,1]]
            continue
        held[test]=predict(T[test],fit(T[j],y[j],aux[ok],c[ok],src[ok]))
    rows=[]
    for k in keys(l)+['audit118','blind119']:
        v=data(l,k);j=v['j']
        if not j.any():continue
        n=len(bank['main']['y'])
        for o in (['out','source'] if k in bank else ['out']):
            p=predict(text(l,k),model) if o=='out' else (held[:n] if k=='main' else held[n:])
            np.save(D/f'{l}_bridge121_{o}_{k}.npy',p)
            for name,a,t in trial(p):
                if not np.isfinite(p[j]).all() and (name.startswith('avg') or name in ('local','real')):continue
                rows.append(dict(lang=l,panel=k,origin=o,method=name,**measure(v['y'][j],v['ref'][j],(a&v['m'])[j],(t&v['m'])[j])))
    return rows
if __name__=='__main__':write('bridge121.csv',run('en')+run('msa'))
