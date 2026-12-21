"""Two-source ablation plus a third comparison with weak archival labels."""
from linkless110_train import groups,filter_bank,external,unseen,vstack,np,D,cached,LinearSVC,load_npz
from sklearn.linear_model import LogisticRegression
def training(l):
    refs=[external(l)[0],unseen(l)[0]];bank=[]
    for t,y,a,d,i,r,sets in groups(l):
        k=next(iter(sets))
        if k in ('core','prior'):
            h,body=cached(l,k,y)
            bank.append((t,y,h['known'],body))
        else:refs.append(t[next(iter(sets.values()))])
    t,y,known,x=zip(*bank)
    keep=filter_bank(vstack(t,format='csr'),vstack(refs,format='csr'))
    y=np.concatenate(y)
    with np.load(D/f'{l}_context109_train.npz') as z:assert np.array_equal(y[keep],z['y'])
    select=keep&np.concatenate(known)
    return vstack(x,format='csr')[select],y[select]
def train():
    x,y=training('en')
    with np.load(D/'en_source116.npz') as f:
        ey=f['y'];n=f['n']
    ex=load_npz(D/'en_expansion116.npz')
    out={}
    for name,sources in [('original',[]),('written',['teacher_written']),('archive',['weak']),('mixed',['teacher_written','weak'])]:
        j=np.isin(n,sources)
        assert not np.isin(n[j],['teacher_real','india']).any()
        X=vstack([x,ex[j]],format='csr')
        Y=np.r_[y,ey[j]]
        print(name,np.bincount(Y),flush=True)
        for tag,clf in [('margin',LinearSVC(C=.7,dual=True,max_iter=6000,random_state=116,class_weight='balanced')),('prob',LogisticRegression(solver='liblinear',C=2,class_weight='balanced',max_iter=500))]:
            W=[]
            for c in (0,1,2):
                clf.fit(X,Y==c)
                assert np.max(clf.n_iter_)<clf.max_iter
                w=np.r_[clf.coef_[0],clf.intercept_[0]].astype('float32')
                np.testing.assert_allclose(X@w[:-1]+w[-1],clf.decision_function(X),atol=1e-5)
                W.append(w)
            out[name+'_'+tag]=W
    np.savez_compressed(D/'en_heads116.npz',**out)
if __name__=='__main__':train()
