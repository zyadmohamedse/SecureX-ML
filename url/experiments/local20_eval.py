from local20 import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
report={}
def assess(tag,r,x,y,w=None):
    s=prior(x,r)
    b=s.copy()
    for scheme,(name,cut) in read_json(T/"choice.json").items():
        if name=="prior":continue
        model=name[:4]
        v=joblib.load(T/(model+".joblib")).decision_function(features(r,model))
        mask=x[:,19]==int(scheme)
        b[mask]+=float(name[4:])*v[mask]-cut
    for suffix,web in [("",False),("_web",w)]:
        if web is None:continue
        a=(s>=0)|web; c=(b>=0)|web
        gain=int((~a&c&y).sum());loss=int((a&~c&y).sum())
        k=tag+suffix
        report[k]=dict(before=point(y,a),after=point(y,c),gained=gain,lost=loss,p=binomtest(gain,gain+loss).pvalue if gain+loss else 1)
        print(k,len(y),gain,loss,[(m["tp"],m["fp"],*[round(100*m[t],3) for t in ["accuracy","recall","precision","fpr"]]) for m in [report[k]["before"],report[k]["after"]]],flush=True)
with threadpool_limits(limits=1):
    torch.set_num_threads(2)
    for k,file in [("blind",Q/"cases.json"),("external",R/"external.json"),("second",P/"second.json")]:
        r=[a for a in read_json(file) if a.get("fold","blind")=="blind"]
        assess(k,r,extend(cache("local19_"+k if k!="second" else k,r),r),np.array([a["label"]=="phishing" for a in r]))
    panels=[]
    for k in PANELS+["fresh","dec17"]:
        p=OUT/k if k in PANELS else D/k
        rows=read_json(p/"cohort.json")["rows"]
        x=extend(load(k)[0] if k in PANELS else cache(k,rows),rows)
        states={}
        for name in ["receipts.jsonl","answers.jsonl","retry.jsonl"]:
            if (p/name).exists():
                for line in (p/name).read_text().splitlines():
                    z=json.loads(line)
                    states[z["id"]]=z["state"]
        ok=np.array([states[r["id"]] in ("match","no_match") and not gov(r["group"]) for r in rows])
        w=np.array([states[r["id"]]=="match" for r in rows])
        y=np.array([r["label"]=="PHISHING" for r in rows])
        panels.append(([r for r,m in zip(rows,ok) if m],x[ok],y[ok],w[ok]))
    for tag,ps in [("all",panels),("dec",panels[-2:])]:
        r,x,y,w=zip(*ps)
        assess(tag,sum(r,[]),np.vstack(x),np.concatenate(y),np.concatenate(w))
    for k in ["blind","external","second","all","dec"]:
        assert report[k]["before"]==read_json(R/"verification.json")[k]["after"],k
    (T/"results.json").write_text(json.dumps(report,indent=2))
    fig,ax=plt.subplots(figsize=(8,3.6))
    for j,(v,color) in enumerate([("before","#36597A"),("after","#02856F")]):
        bars=ax.barh(np.arange(4)+j*.36,[100*report[k][v]["recall"] for k in ["all","all_web","dec","dec_web"]],height=.34,color=color,label=["Cycle 19","Cycle 20"][j])
        ax.bar_label(bars,fmt="%.2f",padding=3)
    ax.set_yticks(range(4),["All local","All + Web Risk","December local","December + Web Risk"])
    ax.set_xlim(0,105)
    ax.set_title("SecureX phishing recall (%) | Saved-response replay")
    ax.legend(loc="lower center",bbox_to_anchor=(.5,-.32),ncol=2)
    fig.tight_layout()
    fig.savefig(Path(__file__).resolve().parents[1]/"docs/learning/local20.png",dpi=150)
