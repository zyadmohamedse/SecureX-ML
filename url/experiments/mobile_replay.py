"""Replay the chosen mobile variant on the earlier locked cohorts."""
from mobile_train import *
from mixed_freeze import gov
from url_cycle_review import PANELS
from url_cycle_cache import OUT
def decisions(x):
    t=read_json(P/"lock.json")["cut"]
    https=predict(joblib.load(D/"tree19.joblib"),x)>=t["current"]
    http=predict(joblib.load(Q/"http.joblib"),x)>=read_json(Q/"selection.json")["threshold"]
    return np.where(x[:,19]==0,http,https)
def main():
    report={}
    for tag in ("locked","second","archive"):
        r=read_json(D/"benign_followup/controls.json" if tag=="archive" else P/(tag+".json"))
        if tag=="archive": r=[a for a in r if not gov(a["group"])]
        sub=np.array([a.get("fold","test")=="test" for a in r])
        y=np.array([a.get("phish",a.get("label")=="phishing") for a in r])
        x=extend(cache(tag,r),r)
        report[tag]=point(y[sub],decisions(x)[sub])
    allrows=[]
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
        h=decisions(x)
        allrows.append(np.column_stack((y,w,h,base(x)>=CUT["strict"],x[:,19]==0,x[:,6]>0))[ok])
        report[k]=point(y[ok],(w|h)[ok])
    for tag,panels in [("all",allrows),("dec",allrows[2:])]:
        y,w,h,s,http,q=np.vstack(panels).T
        report[tag+"_local"]=point(y,h)
        report[tag+"_web"]=point(y,h|w)
        report[tag+"_strict"]=point(y,s|w)
        report[tag+"_http"]=point(y[http],(h|w)[http])
        print("query count",q.sum())
    for k,z in report.items(): print(k,z['n'],z['tp'],z['fp'],round((z['recall'] or 0)*100,2),round((z['fpr'] or 0)*100,2))
    (Q/"replay.json").write_text(json.dumps(report,indent=2))
if __name__=="__main__":
    with threadpool_limits(limits=1):main()
