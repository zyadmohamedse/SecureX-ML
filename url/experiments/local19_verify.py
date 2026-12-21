from local19 import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
with threadpool_limits(limits=1):
    torch.set_num_threads(2)
    choice=read_json(R/"selection.json")["chosen"]
    hasher=HashingVectorizer(analyzer="char",ngram_range=(3,5),n_features=262144,alternate_sign=False,dtype=np.float32,binary=True)
    model=joblib.load(R/"expert.joblib")
    limits=read_json(P/"lock.json")["cut"]
    results=read_json(R/"results.json")
    for name,file in [("blind",Q/"cases.json"),("external",R/"external.json")]:
        rows=[r for r in read_json(file) if r.get("fold","blind")=="blind"]
        x=extend(cache("local19_"+name,rows),rows)
        a=decisions(x)
        b=judge(x,rows,choice,hasher,model,limits)
        y=np.array([r["label"]=="phishing" for r in rows])
        if name=="blind": assert point(y,b)==results[name]["after"]
        gained=int((~a&b&y).sum());lost=int((a&~b&y).sum())
        results[name]=dict(before=point(y,a),after=point(y,b),gained=gained,lost=lost,p=binomtest(gained,gained+lost).pvalue)
        for label,m in [("http",x[:,19]==0),("https",x[:,19]==1),("root",x[:,5]<=1),("deep",x[:,5]>1)]:
            results[name+"_"+label]=dict(before=point(y[m],a[m]),after=point(y[m],b[m]))
    (R/"verification.json").write_text(json.dumps(results,indent=2))
    for k,m in results.items():
        print(k,[(v["n"],v["tp"],v["fp"],round(v["accuracy"]*100,2),round((v["recall"] or 0)*100,2),round((v["fpr"] or 0)*100,2)) for v in [m["before"],m["after"]]])
    names=["external","blind","all","dec"]
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,key,title in zip(axes,["recall","fpr"],["Phishing recall (%)","False-positive rate (%)"]):
        for j,(model,label,col) in enumerate([("before","Android baseline","#315878"),("after","Local candidate","#008170")]):
            bars=ax.barh(np.arange(4)+.34*j,[results[k][model][key]*100 for k in names],height=.33,color=col,label=label)
            ax.bar_label(bars,fmt="%.2f",padding=3,fontsize=9)
        ax.set_yticks(range(4),["Unused archive domains","Earlier holdout","November–December","December subset"] if key=="recall" else [""]*4)
        ax.invert_yaxis()
        ax.set_xlim(0,110 if key=="recall" else max(1.8,125*max(results[k][v][key] for k in names for v in ["before","after"])))
        ax.set_title(title)
        ax.spines[["top","right","left"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=2,frameon=False)
    fig.suptitle("SecureX | Local detection without Web Risk",weight="bold")
    fig.tight_layout(rect=(0,.09,1,.97))
    fig.savefig(Path(__file__).resolve().parents[1]/"docs/learning/local19.png",dpi=140)
