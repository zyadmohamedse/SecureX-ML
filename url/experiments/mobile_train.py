"""Mobile cycle. Select HTTP classifier on development domains only."""
from mobile_freeze import Q,template
from mixed_review import D,P,F,load,CORE,base,CUT,cache,np,joblib,read_json,point,torch,threadpool_limits,HistGradientBoostingClassifier,identity_bytes
from url_cycle_cache import cases
from urllib.parse import urlsplit
from collections import Counter
import json,re

def extras(u):
    p=urlsplit(u)
    host=p.hostname or ""
    path=p.path
    lower=path.lower()
    tokens=[t for t in path.split("/") if t]
    return [host.startswith("www."),len(host.split(".")[-1]),host.count("-"),
        sum("0"<=c<="9" for c in host),max(map(len,host.split("."))),len(tokens),
        max(map(len,tokens),default=0),len(tokens[-1]) if tokens else 0,
        sum("A"<=c<="Z" for c in path),sum("0"<=c<="9" for c in path),
        path.count("-"),path.count("_"),path.count("."),path.count("%"),
        path.endswith("/"),".php" in lower,".htm" in lower,"index." in lower,
        "login" in lower or "signin" in lower, "wp-" in lower, "//" in path,
        max(map(len,re.findall("[0-9]+",path)),default=0)]

def extend(x,records):
    return np.column_stack((x,np.array([extras(r["url"]) for r in records],float)))

def predict(model,x):
    return model.predict_proba(x[:,:model.n_features_in_])[:,1]

def train():
    records=read_json(Q/"cases.json")
    arows=read_json(P/"locked.json")
    cr=cases("calibration")
    cx,cy,cu,cg=load("calibration")
    seen=set()
    for k in CORE:
        if k!="calibration":seen.update(load(k)[3])
    cf=np.array([-1 if g in seen else int(g[:8],16)%10 for g in cg])
    allrows=cr+arows+records
    x=extend(np.vstack([cx,cache("locked",arows),cache("mobile28",records)]),allrows)
    y=np.r_[cy,[r["phish"] for r in arows],[r["label"]=="phishing" for r in records]]
    fold=np.array(["fit" if 0<=v<5 else "tune" if 5<=v<8 else "ignore" for v in cf]+
                  [r["fold"] for r in arows+records])
    fit=fold=="fit"
    val=fold=="review"
    test=fold=="blind"
    http=x[:,19]==0
    print("Fit",fit.sum(),"HTTP review",sum(val&http),flush=True)
    patterns=[template(r["url"]) for r in allrows]
    counts=Counter(p for p,m in zip(patterns,fit) if m)
    wt=np.array([max(1,counts[p]/5)**(-.5) if p else 1 for p in patterns])
    best=None
    trials={}
    for name,cols,leaves,weight in [("more",22,9,False),("structure",44,9,False),
                ("diverse",44,9,True),("wide",44,17,False),("diverse_wide",44,17,True)]:
        m=HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=leaves,learning_rate=.075,
            l2_regularization=1.,early_stopping=False,random_state=42)
        m.fit(x[fit,:cols],y[fit],sample_weight=wt[fit] if weight else None)
        scores=predict(m,x)
        cuts=[]
        for source in [np.arange(len(y))<len(cr),np.arange(len(y))>=len(cr)]:
            neg=np.sort(scores[(fold=="tune")&source&http&~y])[::-1]
            cuts.append(float(np.nextafter(neg[int(.012*len(neg))],np.inf)))
        cut=max(cuts)
        h=scores>=cut
        z=point(y[val&http],h[val&http])
        trials[name]=dict(cut=cut,review=z)
        print(name,z["recall"],z["fpr"],flush=True)
        rank=(z["fpr"]<=.015,z["recall"]-3*z["fpr"])
        if best is None or rank>best[0]:best=(rank,name,m,cut)
    _,name,m,cut=best
    lock=dict(name=name,threshold=cut,trials=trials,fit=int(fit.sum()),sha=identity_bytes(Q/"cases.json"))
    if (Q/"selection.json").exists(): assert lock==read_json(Q/"selection.json")
    else:
        (Q/"selection.json").write_text(json.dumps(lock,indent=2))
        joblib.dump(m,Q/"http.joblib")
    old=joblib.load(D/"tree19.joblib")
    t=read_json(P/"lock.json")["cut"]
    original=predict(old,x)>=t["current"]
    routed=np.where(http,predict(joblib.load(P/"mixed.joblib"),x)>=t["mixed"],original)
    candidate=np.where(http,predict(m,x)>=cut,original)
    novel=np.array([p!="" and p not in counts for p in patterns])
    report={}
    for k,mask in [("blind",test),("http",test&http),("https",test&~http),("novel_path",test&novel),("root",test&np.array([not p for p in patterns]))]:
        report[k]={n:point(y[mask],h[mask]) for n,h in dict(strict=base(x)>=CUT["strict"],standard=original,route=routed,candidate=candidate).items()}
        print(k,int(mask.sum()),[(z["tp"],z["fp"]) for z in report[k].values()])
    (Q/"blind.json").write_text(json.dumps(report,indent=2))
if __name__=="__main__":
    with threadpool_limits(limits=1):
        torch.set_num_threads(2)
        train()
