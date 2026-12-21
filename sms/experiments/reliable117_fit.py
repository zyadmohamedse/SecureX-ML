"""Offline risk second opinions. Train on explicitly retired portions of the historical panel."""
from coverage116_crossfit import matrix,folds,np,D,cached,StratifiedGroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from scipy.sparse import hstack,csr_matrix,vstack,load_npz
from sklearn.preprocessing import normalize
from precision114 import write
import joblib

def load(l,k):
    X,y,z,m,sets=matrix(l,k)
    t=cached(l,k,y)[1]
    extra=np.load(D/f'{l}_commerce116_{k}.npy').T
    X=np.c_[X,extra]
    assert np.isfinite(X).all() and X.shape[0]==len(y)
    return X,t,y,z,m,sets

def split(l,y):
    f=folds(l)
    assert np.array_equal(y,f['y'])
    # Keep related families intact. Do not expose grouping variables to any predictor.
    labels=np.array([str(g)+'/'+str(c) for g,c in zip(f['groups'],y)])
    ids=np.full(len(y),-1)
    for i,(_,j) in enumerate(StratifiedGroupKFold(5,shuffle=True,random_state=117).split(y,labels,f['family'])):ids[j]=i
    assert min(ids)==0 and len(set(zip(f['family'],ids)))==len(set(f['family']))
    return ids
def fit(X,t,y,z,m,fit_mask):
    models={}
    for label in (0,2):
        j=fit_mask&m&((y==label)|(y==1))
        if sum(y[j]==label)<10:continue
        assert sum(y[j]==1)>10
        # Learn routine versus phishing and spam versus phishing independently.
        truth=y[j]==1
        weights=np.where(z[j]!=truth,1.6,1.)
        sparse=LinearSVC(C=1.,class_weight='balanced',random_state=117,dual=True,max_iter=5000)
        sparse.fit(t[j],truth,sample_weight=weights)
        assert sparse.n_iter_<5000
        w=np.r_[sparse.coef_[0],sparse.intercept_[0]].astype('float32')
        np.testing.assert_allclose(t[j]@w[:-1]+w[-1],sparse.decision_function(t[j]),atol=1e-5)
        tree=HistGradientBoostingClassifier(max_iter=85,max_leaf_nodes=6,min_samples_leaf=15,l2_regularization=5,early_stopping=False,random_state=117)
        tree.fit(X[j],truth,sample_weight=weights)
        models[label]=(w,tree)
    return models

def predict(models,X,t):
    vals=[]
    for label in (0,2):
        if label not in models:
            vals.extend([np.full(len(X),10.)]*2)
            continue
        w,tree=models[label]
        vals.extend([t@w[:-1]+w[-1],tree.decision_function(X)])
    return np.array(vals)
def run(l):
    X,t,y,z,m,_=load(l,'main')
    ids=split(l,y)
    np.save(D/f'{l}_117split.npy',ids)
    model=fit(X,t,y,z,m,ids>=2)
    joblib.dump(model,D/f'{l}_117heads.joblib',compress=3)
    log=[]
    for name,j in [('fit',ids>=2),('tune',ids==1),('test',ids==0)]:
        print(l,name,np.bincount(y[j]),np.bincount(y[j&m]),flush=True)
        log.append(dict(lang=l,split=name,rows=sum(j),known=sum(j&m),routine=sum(j&(y==0)),phish=sum(j&(y==1)),spam=sum(j&(y==2))))
    # All historical rows also get outer-fold scores. No example chooses its own cutoff.
    for i in range(5):
        cal=(i+1)%5
        train=(ids!=i)&(ids!=cal)
        model_i=model if i==0 else fit(X,t,y,z,m,train)
        te=(ids==i)|(ids==cal)
        np.savez_compressed(D/f'{l}_117fold{i}.npz',pred=predict(model_i,X[te],t[te]),idx=np.flatnonzero(te))
    return log
if __name__=='__main__':write('reliable117-split.csv',run('en')+run('msa'))
