"""Train separate three-class text and action reviewers with optional source exclusion."""
from trust118_cache import D,np,write,keys,PICK,joblib,folds
from integration_replay import filter_bank
from coverage116_train import training
from scipy.sparse import load_npz,vstack
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.svm import LinearSVC
from sklearn.preprocessing import normalize

def data(l,k):
    with np.load(D/f'{l}_118_{k}.npz') as f:return dict(f)
def text(l,k):
    return load_npz(D/f'{l}_s110_{k}_x.npz')
def join(bank,field):
    return np.concatenate([v[field] for v in bank.values()])
def learn(t,y,weights=None):
    clf=LinearSVC(C=1.1,dual=True,max_iter=4000,class_weight='balanced',random_state=118)
    clf.fit(t,y,sample_weight=weights)
    assert clf.n_iter_<4000
    W=np.column_stack([clf.coef_,clf.intercept_]).astype('f')
    assert len(W)==3
    np.testing.assert_allclose(t@W[:,:-1].T+W[:,-1],clf.decision_function(t),atol=1e-5)
    return W
def forest(X,y):
    return ExtraTreesClassifier(n_estimators=96,min_samples_leaf=3,max_depth=14,class_weight='balanced',random_state=118,n_jobs=1).fit(X,y)
def quant(w):
    scale=np.max(np.abs(w[:,:-1]),axis=1)/127
    return np.rint(w[:,:-1]/scale[:,None]).astype('int8'),scale,w[:,-1]
def margins(t,w):
    code,scale,b=quant(w)
    return np.asarray(t@code.T)*scale+b
def main(l):
    bank={k:data(l,k) for k in keys(l)}
    hold=vstack([text(l,k)[v['use']] for k,v in bank.items()],format='csr')
    train={k:bank[k] for k in ('main','ots')}
    T=vstack([text(l,k) for k in train],format='csr')
    y=join(train,'y')
    X=join(train,'X');F=join(train,'flags')
    with np.load(D/f'{l}_117train.npz') as old:
        np.testing.assert_array_equal(old['y'],y)
        keep=old['keep'].copy()
    keep[keep]=filter_bank(T[keep],hold)
    assert not np.any(keep&join(train,'use'))
    t,c=training(l)
    if l=='en':
        with np.load(D/'en_source116.npz') as f:
            j=np.isin(f['n'],['weak','teacher_written'])
            t=vstack([t,load_npz(D/'en_expansion116.npz')[j]],format='csr')
            c=np.r_[c,f['y'][j]]
    ext=filter_bank(t,hold)
    t=t[ext];c=c[ext]
    print(l,'kept',np.bincount(y[keep]),'external',np.bincount(c),flush=True)
    w=learn(T[keep],y[keep])
    mixed=learn(vstack([T[keep],t],format='csr'),np.r_[y[keep],c],np.r_[np.ones(sum(keep)),np.full(len(c),.6)])
    rank=forest(X[keep],y[keep]);act=forest(F[keep],y[keep])
    joblib.dump((rank,act),D/f'{l}_118trees.joblib',compress=3)
    for name,weights in [('local',w),('mix',mixed)]:
        code,scale,b=quant(weights)
        np.savez_compressed(D/f'{l}_118{name}.npz',code=code,scale=scale,b=b)
    np.save(D/f'{l}_118keep.npy',keep)
    for k,v in bank.items():
        A=text(l,k)
        np.savez_compressed(D/f'{l}_118out_{k}.npz',local=margins(A,w),mix=margins(A,mixed),
            rank=rank.predict_proba(v['X']),act=act.predict_proba(v['flags']))
if __name__=='__main__':
    for l in PICK:main(l)
