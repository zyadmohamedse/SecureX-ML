"""Independent phishing and marketing classifiers. No joint softmax or commercial veto."""
from safety122 import (D, cases, data, text, baseline, metrics, score, write, np, join, filtered,
                       training_bank, sample_weights, quant, vstack, emit, inbox)
from sklearn.svm import LinearSVC
import struct
DEST=D/'dual123'

def fit(x,y,g,groups):
    coefs=[]
    for label in (1,2):
        target=y==label
        assert target.any() and not target.all()
        for mode in ('plain','curated'):
            w=sample_weights(target,g,groups,mode)
            if label==2:
                # Penalize confusing phishing with promotions, independent of phishing fit.
                w[y==1]*=2
            model=LinearSVC(C=.7,dual=True,max_iter=6000,tol=.0002,random_state=123)
            model.fit(x,target,sample_weight=w)
            assert model.n_iter_<6000
            coefs.append(np.r_[model.coef_[0],model.intercept_])
    return quant(np.array(coefs,dtype='f'))

def train(l):
    DEST.mkdir(exist_ok=True)
    x,y,g,fam=training_bank(l)
    model=fit(x,y,g,fam)
    code,sc,bias=model
    assert code.shape==(4,65536) and code.dtype==np.int8
    with (DEST/f'{l}.bin').open('wb') as out:
        out.write(struct.pack('>iii',123,int(l=='msa'),4))
        for w in (sc,bias):out.write(w.astype('>f8').tobytes())
        out.write(code.T.tobytes())
    pools={k:data(l,k) for k in ('main','ots')}
    ref=vstack([text(l,k) for k in pools],format='csr')
    group=join(pools,'group')
    held=np.full((len(group),4),np.nan)
    for name in sorted(set(group[join(pools,'use')])):
        sel=group==name
        keep=g!=name
        keep[keep]=filtered(x[keep],ref[sel])
        held[sel]=score(ref[sel],fit(x[keep],y[keep],g[keep],fam[keep]))
    np.save(DEST/f'{l}.npy',held)

def load(l):
    with (DEST/f'{l}.bin').open('rb') as f:
        assert struct.unpack('>iii',f.read(12))==(123,int(l=='msa'),4)
        sc,b=[np.frombuffer(f.read(32),dtype='>f8') for _ in range(2)]
        code=np.frombuffer(f.read(),dtype='i1').reshape(65536,4).T
    return code,sc,b
def panels(l):
    yield from cases(l)
    if l=='en':yield 'held122','out'
    yield 'public122','out'

def split(l,k,o):
    v,f,a,t,p,b=baseline(l,k,o)
    j=v['j'] if k!='public122' else np.ones(len(a),bool)
    x=text(l,k)[j]
    if o=='source':
        n=len(data(l,'main')['y'])
        held=np.load(DEST/f'{l}.npy')
        z=(held[:n] if k=='main' else held[n:])[j]
    else:z=score(x,load(l))
    assert np.isfinite(z).all()
    return v['y'][j],f[j],a[j],t[j],p[j],x,z

if __name__=='__main__':
    for l in ('msa','en'):train(l)
