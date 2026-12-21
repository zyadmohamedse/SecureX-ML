"""Fixed operating points. Source exclusion applies to reviewer training, never asserted for inherited flags."""
from mobile119_followup import *
from sklearn.linear_model import LogisticRegression
from mobile119_fit import learn,quantize,project as score
from scipy.sparse import hstack
import sys

def view(l,k):
    return np.load(D/f'{l}_context120_{k}.npy')
def classifier(X,y):
    return LogisticRegression(C=8,class_weight='balanced',max_iter=500,tol=.0001).fit(X,y)

def compare(l,f,x,w,base,tag,z):
    m=f[:,1]
    yield '119',base,tag
    a,b=contrast(x[:,:3],1),contrast(x[:,3:6],1)
    u,v=contrast(x[:,:3],2),contrast(x[:,3:6],2)
    sale,protect,live,notice=f[:,2],f[:,3],f[:,5],f[:,6]
    safe=m&~protect&~notice
    for name,p in z.items():
        ph=contrast(p,1)
        ad=contrast(p,2)
        yield name,m&(ph>0),m&(ad>0)
        if name=='compact':continue
        # Independent spam expert. Never hide or downgrade an explicit sensitive request.
        promo=safe&(ad>1)&(u>0)&(v>0)
        quiet=base&promo&(ad>2)&(sale|(contrast(w,2)>1))
        extra=~base&m&live&(ph>2)&(a>0)&(b>0)&f[:,4]&~sale
        yield name+'_tags',base,(promo|tag)&~base
        alert=(base&~quiet)|extra
        yield name+'_joint',alert,(promo|tag)&~alert
        # Secondary conservative warning tier. Everything else stays in review.
        selected=base&m&((ph>0)|((a>.4)&(b>.4)&protect))
        yield name+'_select',selected,(promo|tag)&~base

def run(l,sem):
    bank={k:data(l,k) for k in ('main','ots')}
    g=join(bank,'group')
    y=join(bank,'y')
    use=join(bank,'use')
    T=vstack([text(l,k) for k in bank],format='csr')
    keep=np.load(D/f'{l}_118keep.npy')
    assert not (keep&use).any()
    E=np.vstack([view(l,k) for k in bank]) if sem else None
    def fit(j):
        from mobile119_fit import quantize
        m=quantize(learn(T[j],y[j]))
        result={'compact':lambda t,e:score(t,m)}
        if sem:
            assert (np.linalg.norm(E[j],axis=1)>.99).all()
            clf=classifier(E[j],y[j])
            result['meaning']=lambda t,e:clf.decision_function(e)
            fused=classifier(hstack([T[j],E[j]],format='csr'),y[j])
            result['fusion']=lambda t,e:fused.decision_function(hstack([t,e],format='csr'))
        return result
    regular=fit(keep)
    held={k:np.full((len(y),3),np.nan) for k in regular}
    for source in sorted(set(g[use])):
        test=g==source
        j=keep&~test
        j[j]=filter_bank(T[j],T[test])
        assert not (j&(use|test)).any()
        if len(set(y[j]))!=3:continue
        for name,fun in fit(j).items():
            held[name][test]=fun(T[test],E[test] if sem else None)
    rows=[]
    for k in (['main','ots','pairs111','pairs114','repair116','reserve116','extra','smishx_screened','blind119'] if sem else keys(l)+['audit118','blind119']):
        if l=='msa' and k in ('reserve116','smishx_screened'):continue
        v=data(l,k)
        f=flags(v)
        if not v['j'].any():continue
        for origin in (['out','source'] if k in bank and (l,k)!=('msa','ots') else ['out']):
            x=np.load(D/f'{l}_119{origin}_{k}.npy')
            w=np.load(D/f'{l}_119evidence_{origin}_{k}.npy')
            if origin=='out':
                a,r,t=routed(l,f,x,w)
                z={name:fun(text(l,k),view(l,k) if sem else None) for name,fun in regular.items()}
            else:
                a,r,t=route(l,f,x,w)
                n=len(bank['main']['y'])
                z={name:(p[:n] if k=='main' else p[n:]) for name,p in held.items()}
            j=v['j']
            for p in z.values():assert np.isfinite(p[j]).all()
            for name,pred,tag in compare(l,f,x,w,a,t,z):
                for panel,sel in [(k,j),(k+'_linkless',j&~v['link'])]+([(k+'_'+s,j&(v['group']==s)) for s in set(v['group'][j])] if k=='main' else []):
                    if sel.any():
                        rows.append(dict(lang=l,panel=panel,origin=origin,method=name,**measure(v['y'][sel],a[sel],pred[sel],tag[sel])))
    return rows
if __name__=='__main__':
    mode='semantic' if '--semantic' in sys.argv else 'portable'
    write('context120-'+mode+'.csv',sum([run(l,mode=='semantic') for l in PICK],[]))
