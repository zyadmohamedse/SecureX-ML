"""Offline follow-up. Fit only on the original development split."""
from local19 import *
from urllib.parse import unquote
T=Q/"local20"
T.mkdir(exist_ok=True)
def text(r):
    u=urlsplit(r["url"])
    h=u.hostname or ""
    p=unquote(u.path).lower()
    p=re.sub("[a-f0-9]{10,}|[0-9]+","#",p)
    shape=re.sub("[a-z]","a",p)
    return "^"+h+"$ "+p+" "+shape+" "+" ".join("p_"+t for t in re.findall("[a-z]+",p))
def prior(x,r):
    t,s=vectors(r)
    ex=joblib.load(R/"expert.joblib").decision_function(HashingVectorizer(analyzer="char",ngram_range=(3,5),n_features=262144,alternate_sign=False,dtype=np.float32,binary=True).transform(t))
    cuts=read_json(R/"selection.json")["chosen"]
    def margin(file,c):
        return logit(np.clip(predict(joblib.load(file),x),1e-8,1-1e-8))-logit(c)
    a=margin(Q/"http.joblib",read_json(Q/"selection.json")["threshold"])+.4*ex-cuts["http"][1]
    b=.5*(margin(D/"tree19.joblib",read_json(P/"lock.json")["cut"]["current"])+joblib.load(R/"tree61.joblib").decision_function(np.column_stack([x,s,ex])))-cuts["https"][1]
    return np.where(x[:,19]==0,a,b)
def features(rows,name):
    return HashingVectorizer(analyzer=name,ngram_range=(2,4) if name=="char" else (1,2),n_features=262144,alternate_sign=True,dtype=np.float32,binary=False).transform(map(text,rows))
def train():
    cr=cases("calibration")
    ar=read_json(P/"locked.json")
    mr=read_json(Q/"cases.json")
    cx,cy,_,cg=load("calibration")
    seen=set()
    for k in CORE:
        if k!="calibration":seen.update(load(k)[3])
    cf=np.array([-1 if g in seen else int(g[:8],16)%10 for g in cg])
    rows=cr+ar+mr
    y=np.r_[cy,[r["phish"] for r in ar],[r["label"]=="phishing" for r in mr]].astype(bool)
    f=np.array(["fit" if 0<=v<5 else "tune" if 5<=v<8 else "review" if v>=8 else "ignore" for v in cf]+[r["fold"] for r in ar+mr])
    x=extend(np.vstack([cx,cache("locked",ar),cache("mobile28",mr)]),rows)
    idx=np.where(np.isin(f,["tune","review"]))[0]
    dev=[rows[i] for i in idx]
    raw=prior(x[idx],dev)
    scores={"prior":raw}
    for name in ["char","word"]:
        print(name,flush=True)
        m=SGDClassifier(loss="log_loss",max_iter=50,alpha=.000006,random_state=24)
        m.fit(features([rows[i] for i in np.where(f=="fit")[0]],name),y[f=="fit"])
        joblib.dump(m,T/(name+".joblib"))
        v=m.decision_function(features(dev,name))
        for weight in [.1,.25,.5,1.]:
            scores[name+str(weight)]=raw+weight*v
    chosen={}
    y=y[idx]; f=f[idx]
    for scheme in [0,1]:
        mask=x[idx,19]==scheme
        review=mask&(f=="review")
        best=None
        for name,s in scores.items():
            cut=0
            if name!="prior":
                limits=[]
                for src in [idx<len(cr),idx>=len(cr)]:
                    neg=mask&src&(f=="tune")&~y
                    allowed=int((raw[neg]>=0).sum())
                    limits.append(float(np.nextafter(np.sort(s[neg])[::-1][allowed],np.inf)))
                cut=max(limits)
            z=point(y[review],s[review]>=cut)
            rank=(z["fp"]<=int((review&~y&(raw>=0)).sum()),z["tp"],-z["fp"])
            print(scheme,name,rank)
            if best is None or rank>best[0]:best=rank,name,cut
        chosen[str(scheme)]=best[1:]
    (T/"choice.json").write_text(json.dumps(chosen))
    print(chosen)
if __name__=="__main__":
    with threadpool_limits(limits=1):train()
