"""Independent portable heads, each trained with one source absent. Local use only."""
from mobile119_followup import *
from mobile119_fit import quantize,learn,project as score
from mobile119_vectors import emit,vectors,sparse
from pathlib import Path
import struct
def build(t,y,g):
    models=[learn(t,y)]
    for s in sorted(set(g)):
        j=g!=s
        if len(set(y[j]))==3:models.append(learn(t[j],y[j]))
    return quantize(np.vstack(models))
def predict(t,model):
    out=score(t,model).reshape(t.shape[0],-1,3)
    return np.stack([out[:,:,i]-np.max(np.delete(out,i,axis=2),axis=2) for i in range(3)],axis=2)
def decisions(m):
    low=m.min(axis=1)
    full=m[:,0]
    return {
        'compact':(full[:,1]>0,full[:,2]>0),
        'agree':(low[:,1]>0,low[:,2]>0),
        'middle':(low[:,1]>.25,low[:,2]>.4),
        'strong':(low[:,1]>.6,low[:,2]>.6),
        'strict':(low[:,1]>1,low[:,2]>1)}
def export(l,model):
    code,scale,b=model
    dest=D/'probe121'
    dest.mkdir(exist_ok=True)
    (dest/f'{l}.bin').write_bytes(struct.pack('>iii',121,int(l=='msa'),len(scale))+scale.astype('>f8').tobytes()+b.astype('>f8').tobytes()+code.T.tobytes())
    lines=list(vectors(l))
    t=sparse(lines)
    with (dest/f'{l}.fixture').open('wb') as out:dump(out,t,predict(t,model),lines)
def dump(out,t,m,lines=None):
    a,tag=decisions(m)['strong']
    pred=np.where(t.getnnz(axis=1)==0,3,np.where(a,1,np.where(tag,2,np.where(m[:,0,1]>0,3,0))))
    emit(out,t,np.zeros((len(pred),11),bool),pred,lines)
def compare(m,base,tag,f):
    yield '119',base,tag
    low=m.min(axis=1)
    for name,(push,promo) in decisions(m).items():
        yield name,push,promo
        if name=='compact':continue
        safe=f[:,1]&~f[:,3]&~f[:,6]
        extra=promo&safe&~base
        yield name+'_tag',base,tag|extra
        yield name+'_tier',base&push,tag|extra
        yield name+'_rescue',base|(push&f[:,5]&f[:,4]&~f[:,2]&~tag),tag|extra
        yield name+'_defer',base&~((promo|(low[:,0]>.6))&safe),tag|extra
def run(l):
    bank={k:data(l,k) for k in ('main','ots')}
    T=vstack([text(l,k) for k in bank],format='csr')
    keep=np.load(D/f'{l}_118keep.npy')
    g=join(bank,'group');y=join(bank,'y');use=join(bank,'use')
    assert not (keep&use).any()
    model=build(T[keep],y[keep],g[keep])
    export(l,model)
    held=np.full((len(y),2,3),np.nan)
    for source in sorted(set(g[use])):
        j=keep&(g!=source)
        j[j]=filter_bank(T[j],T[g==source])
        if len(set(y[j]))<3:continue
        test=use&(g==source)
        assert not (j&test).any()
        m=predict(T[test],build(T[j],y[j],g[j]))
        held[test]=np.stack([m[:,0],m.min(axis=1)],axis=1)
    rows=[]
    with (D/'probe121'/f'{l}.desktop').open('wb') as out:
        for k in keys(l)+['audit118','blind119']:
            v=data(l,k)
            j=v['j']
            if not j.any():continue
            f=flags(v)
            t=text(l,k)
            for origin in (['out','source'] if k in bank and (l,k)!=('msa','ots') else ['out']):
                x=np.load(D/f'{l}_119{origin}_{k}.npy')
                w=np.load(D/f'{l}_119evidence_{origin}_{k}.npy')
                a,r,tag=(routed if origin=='out' else route)(l,f,x,w)
                n=len(bank['main']['y'])
                if origin=='out':
                    m=predict(t,model)
                    dump(out,t[j],m[j])
                else:m=held[:n] if k=='main' else held[n:]
                assert np.isfinite(m[j]).all()
                for name,pred,info in compare(m,a,tag,f):
                    if name in ('compact','agree','middle','strong','strict'):
                        pred=pred&v['m'];info=info&v['m']
                    rows.append(dict(lang=l,panel=k,origin=origin,method=name,**measure(v['y'][j],a[j],pred[j],info[j])))
    return rows
if __name__=='__main__':write('committee121.csv',run('en')+run('msa'))
