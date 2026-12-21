"""Offline lexical residual experiment. Selection uses development data only."""
from mobile_replay import *
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import GroupKFold
from prepare_url_challenger import registration
from scipy.special import logit
from scipy.stats import binomtest
import math
R=Q/"local19"
R.mkdir(exist_ok=True)

def vectors(rows):
    texts=[]
    stats=[]
    for r in rows:
        u=urlsplit(r["url"])
        host=u.hostname or ""
        path=u.path.lower()
        tokens=re.findall("[a-z0-9]+",path)
        parts=host.split(".")
        texts.append("^"+host+"$ /"+path+"$ "+" ".join("p:"+t for t in tokens))
        z=[]
        for s in (host,path):
            z.extend([len(set(s)),sum(c in "aeiou" for c in s),max(map(len,re.findall("[a-z]+",s)),default=0),
                      -sum(i/len(s)*math.log2(i/len(s)) for i in Counter(s).values())])
        z.extend([len(tokens),len(set(tokens)),len(parts[-2]) if len(parts)>1 else 0,len(parts),
                  len(path)/max(1,len(host)),len(u.query),path.count("="),path.count("+")])
        stats.append(z)
    return texts,np.array(stats)
def judge(x,rows,chosen,hasher,model,thresholds):
    texts,stats=vectors(rows)
    ex=model.decision_function(hasher.transform(texts))
    xx=np.column_stack([x,stats,ex])
    h=decisions(x)
    for label,(name,cut) in chosen.items():
        if name=="baseline":continue
        mask=(x[:,19]==0) if label=="http" else (x[:,19]!=0)
        file=Q/"http.joblib" if label=="http" else D/"tree19.joblib"
        t=read_json(Q/"selection.json")["threshold"] if label=="http" else thresholds["current"]
        prior=logit(np.clip(predict(joblib.load(file),x),1e-8,1-1e-8))-logit(t)
        if name=="lexical":s=prior+.4*ex
        else:
            n=int(name[-2:])
            s=joblib.load(R/f"tree{n}.joblib").decision_function(xx[:,:n])
            if name.startswith("blend"):s=.5*s+.5*prior
        h[mask]=s[mask]>=cut
    return h

def run():
    cr=cases("calibration")
    ar=read_json(P/"locked.json")
    mr=read_json(Q/"cases.json")
    cx,cy,_,cg=load("calibration")
    seen=set()
    for k in CORE:
        if k!="calibration":seen.update(load(k)[3])
    cf=np.array([-1 if g in seen else int(g[:8],16)%10 for g in cg])
    rows=cr+ar+mr
    y=np.r_[cy,[r["phish"] for r in ar],[r["label"]=="phishing" for r in mr]]
    f=np.array(["fit" if 0<=v<5 else "tune" if 5<=v<8 else "review" if v>=8 else "ignore" for v in cf]+[r["fold"] for r in ar+mr])
    x=extend(np.vstack([cx,cache("locked",ar),cache("mobile28",mr)]),rows)
    train=f=="fit"
    old=decisions(x)
    primary=np.arange(len(rows))<len(cr)
    texts,stats=vectors(rows)
    hasher=HashingVectorizer(analyzer="char",ngram_range=(3,5),n_features=262144,alternate_sign=False,dtype=np.float32,binary=True)
    print("Fitting grouped lexical expert",train.sum(),flush=True)
    mat=hasher.transform(texts)
    expert=np.empty(len(y))
    def fit(idx):
        return SGDClassifier(loss="log_loss",alpha=.000015,max_iter=35,tol=.0001,random_state=42).fit(mat[idx],y[idx])
    idx=np.where(train)[0]
    groups=np.array([registration(rows[i]["url"]) or rows[i]["url"] for i in idx])
    for a,b in GroupKFold(4).split(idx,groups=groups):
        expert[idx[b]]=fit(idx[a]).decision_function(mat[idx[b]])
    model=fit(idx)
    expert[~train]=model.decision_function(mat[~train])
    joblib.dump(model,R/"expert.joblib")
    del mat
    xx=np.column_stack([x,stats,expert])
    thresholds=read_json(P/"lock.json")["cut"]
    http=x[:,19]==0
    raw=np.where(http,logit(np.clip(predict(joblib.load(Q/"http.joblib"),x),1e-8,1-1e-8))-logit(read_json(Q/"selection.json")["threshold"]),
        logit(np.clip(predict(joblib.load(D/"tree19.joblib"),x),1e-8,1-1e-8))-logit(thresholds["current"]))
    options={"baseline":raw}
    for cols in [60,61]:
        m=HistGradientBoostingClassifier(max_iter=135,max_leaf_nodes=17,learning_rate=.075,l2_regularization=1.,early_stopping=False,random_state=42)
        m.fit(xx[train,:cols],y[train])
        joblib.dump(m,R/f"tree{cols}.joblib")
        score=m.decision_function(xx[:,:cols])
        options[str(cols)]=score
        options["blend"+str(cols)]=score*.5+raw*.5
    options["lexical"]=raw+expert*.4
    cuts={}
    chosen={}
    for label,scheme in [("http",http),("https",~http)]:
        best=None
        for name,s in options.items():
            cut=0.
            if name!="baseline":
                limits=[]
                for src in [primary,~primary]:
                    neg=(f=="tune")&src&scheme&~y
                    allowed=min(int((old&neg).sum()),int(.012*neg.sum()))
                    limits.append(float(np.nextafter(np.sort(s[neg])[::-1][allowed],np.inf)))
                cut=max(limits)
            mask=scheme&(f=="review")
            z=point(y[mask],s[mask]>=cut)
            cuts[label+name]=dict(cut=cut,review=z)
            rank=(z["fp"]<=int((old&~y&mask).sum()),z["tp"],-z["fp"])
            if best is None or rank>best[0]:best=(rank,name,cut)
        chosen[label]=best[1:]
    print(chosen,flush=True)
    (R/"selection.json").write_text(json.dumps(dict(chosen=chosen,cuts=cuts),indent=2))
    def decide(x,rows):return judge(x,rows,chosen,hasher,model,thresholds)
    report={}
    def evaluate(k,x,r,y):
        a=decisions(x);b=decide(x,r)
        gained=int((~a&b&y).sum());lost=int((a&~b&y).sum())
        report[k]=dict(before=point(y,a),after=point(y,b),gained=gained,lost=lost)
        print(k,len(r),[(m["tp"],m["fp"]) for m in [report[k]["before"],report[k]["after"]]],flush=True)
    for k in ["blind","test"]:
        mask=f==k
        evaluate(k,x[mask],[rows[i] for i in np.where(mask)[0]],y[mask])
    rs=[];xs=[];ys=[]
    for k in PANELS+["fresh","dec17"]:
        p=OUT/k if k in PANELS else D/k
        r=read_json(p/"cohort.json")["rows"]
        v=extend(load(k)[0] if k in PANELS else cache(k,r),r)
        take=np.array([not gov(a["group"]) for a in r])
        if k in PANELS:
            take &= np.array([json.loads(l)["state"]!="error" for l in (p/"receipts.jsonl").read_text().splitlines()])
        rs.extend(a for a,b in zip(r,take) if b);xs.append(v[take]);ys.append(np.array([a["label"]=="PHISHING" for a in r])[take])
    evaluate("all",np.vstack(xs),rs,np.concatenate(ys))
    evaluate("dec",np.vstack(xs[-2:]),rs[-1297:],np.concatenate(ys[-2:]))
    r=read_json(P/"second.json")
    evaluate("second",extend(cache("second",r),r),r,np.array([a["label"]=="phishing" for a in r]))
    r=cases("historical")
    v,l,_,_=load("historical")
    mask=v[:,6]>0
    rr=[a for a,b in zip(r,mask) if b]
    evaluate("queries",extend(v[mask],rr),rr,l[mask])
    (R/"results.json").write_text(json.dumps(report,indent=2))
if __name__=="__main__":
    with threadpool_limits(limits=1):run()
