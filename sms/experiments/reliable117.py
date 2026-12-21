"""Grouped internal evaluation, then replay on archived transfer panels. No sender trust assumptions."""
from reliable117_fit import load,predict,np,D,joblib,write,folds
from coverage116 import score,replay_mask,forecast
from itertools import product

def route(p,z,m,params):
    # Margins are not calibrated probabilities. Keep existing alert for unrecoverable text.
    a,b,c,d=p
    w,tc,ts,add=params
    genuine=w*a+(1-w)*b/3
    nonspam=w*c+(1-w)*d/3
    alert=np.where(m,((genuine>=tc)&(nonspam>=ts)&z)|((genuine>=add)&(nonspam>=add)),z)
    # Only classify likely promotions on previously quiet messages. Never hide an alert.
    tag=m&~z&~alert&(c<-.4)&(d<-1.5)&(a>-.2)
    return alert,tag
def expected(tp,fp,sp,pos,neg,spam):
    # No assumed Arabic spam rate in tuning. Arabic three-way estimates are reported separately.
    result=0
    for rate in (.01,.05,.10):
        share=.1 if spam else 0.
        hit=rate*tp/pos
        wrong=(1-rate-share)*fp/neg+(share*sp/spam if spam else 0.)
        result+=2*hit/(rate+hit+wrong)
    return result/3
def choose(p,y,z,m,mode,l):
    n,r,s=(y==0),(y==1),(y==2)
    base=int(sum(z&r))
    target=base if mode=='retain' else 0
    candidates=[(0.,-100.,-100.,100.)]
    candidates.extend(product([0.,.4,.75,1.],[-100.,-.7,-.35,0,.25,.5,.8],[-100.,-.6,-.25,0,.2,.5] if l=='en' else [-100.],[.3,.6,1.,100.]))
    best=None
    for par in candidates:
        if par[3]<max(par[1],par[2]):continue
        a,_=route(p,z,m,par)
        tp,fp,sp=map(int,(np.count_nonzero(a&r),np.count_nonzero(a&n),np.count_nonzero(a&s)))
        if tp<target:continue
        rank=expected(tp,fp,sp,int(r.sum()),int(n.sum()),int(s.sum()))
        key=(rank,-fp,-sp,tp)
        if best is None or key>best[0]:best=(key,par)
    return best[1]
def internal(l):
    ids=np.load(D/f'{l}_117split.npy')
    X,t,y,z,m,sets=load(l,'main')
    result={name:(z.copy(),np.zeros_like(z)) for name in ['base','retain','inbox','routine','spam']}
    params=[]
    for i in range(5):
        with np.load(D/f'{l}_117fold{i}.npz') as f:idx,p=f['idx'],f['pred']
        valid=ids[idx]==(i+1)%5
        check=ids[idx]==i
        assert np.array_equal(valid,~check)
        j=idx[valid];k=idx[check]
        for mode in ('retain','inbox'):
            par=choose(p[:,valid],y[j],z[j],m[j],mode,l)
            params.append(dict(lang=l,fold=i,mode=mode,weight=par[0],routine=par[1],spam=par[2],add=par[3]))
            a,t=route(p[:,check],z[k],m[k],par)
            result[mode][0][k]=a;result[mode][1][k]=t
            if mode=='retain':
                w,tc,ts,add=par
                result['routine'][0][k]=route(p[:,check],z[k],m[k],(w,tc,-100,100))[0]
                result['spam'][0][k]=route(p[:,check],z[k],m[k],(w,-100,ts,100))[0]
    return params,y,z,result
def external(l,k,params):
    X,t,y,z,m,sets=load(l,k)
    model=joblib.load(D/f'{l}_117heads.joblib')
    p=predict(model,X,t)
    result={'base':(z,np.zeros_like(z))}
    for a in params:
        if a['fold']==0:result[a['mode']]=route(p,z,m,[a[key] for key in ('weight','routine','spam','add')])
    mask=~sets.get('excluded',np.zeros(len(y),bool)) if k in ('reserve116','repair116','rebuild117') else replay_mask(k,sets)
    return y,z,result,mask
def run():
    rows=[];cuts=[]
    for l in ('en','msa'):
        params,y,z,result=internal(l);cuts+=params
        family=folds(l)['groups']
        def record(panel,j,y,z,v):
            for name,(a,t) in v.items():
                rows.append(dict(lang=l,method=name,panel=panel,**score(y[j],z[j],a[j],t[j])))
        record('grouped',y>=0,y,z,result)
        for g in sorted(set(family)):record('group_'+g,family==g,y,z,result)
        for k in ['ots','extra','repair116','pairs114','pairs111']+(['reserve116','smishx_screened'] if l=='en' else []):
            y,z,v,j=external(l,k,params)
            record(k,j,y,z,v)
    write('reliable117-review.csv',rows)
    write('reliable117-calibration.csv',cuts)
if __name__=='__main__':run()
