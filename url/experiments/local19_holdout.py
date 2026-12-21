"""Freeze previously unused archived domains for a one-time local-only check."""
from mobile_freeze import *
R=Q/"local19"
assert not (R/"external.json").exists()
prior=set()
for file in [Q/"cases.json",P/"locked.json",P/"second.json",D/"benign_followup/controls.json",F/"cohort.json",D/"dec17/cohort.json",*(OUT/"webrisk_backend").glob("*/cohort.json"),OUT/"benign_archive_cohort.json",OUT/"tranco_94P72_cohort.json",OUT/"hybrid_release/phishing_cohort.json",EDGE.parent/"cohort.json",EDGE.parent.parent/"active_phishing_pilot/cohort.json"]:
    data=read_json(file)
    prior.update(registration(r["url"]) for r in (data if isinstance(data,list) else data.get("rows",data.get("cohort",[]))))
for folder in [F,D/"dec17",OUT/"graduation_benchmark"]:
    prior.update(registration(r["url"]) for r in rows(folder/"phishtank.csv.gz"))
    prior.update(registration(u) for u in (folder/"openphish.txt").read_text(encoding="utf-8-sig").splitlines())
old={identity(d).encode() for d in prior if d}
for f in D.glob("*/*.npz"):
    with np.load(f) as a:
        if "group" in a.files:old.update(a["group"])
candidates={}
claims=defaultdict(set)
for r in rows(EDGE):
    u=r["url"];d=registration(u)
    if not d or gov(d) or identity(d).encode() in old:continue
    claims[d].add(r["label"])
    if permitted(u) and (d not in candidates or identity(u)<identity(candidates[d]["url"])):
        candidates[d]=dict(group=d,url=u,label=r["label"])
pool={l:sorted([r for d,r in candidates.items() if claims[d]=={l}],key=lambda a:identity("local19"+a["group"])) for l in ("phishing","legitimate")}
n=min(2000,*map(len,pool.values()))
assert n>0
selected=pool["phishing"][:n]+pool["legitimate"][:n]
assert len(set(a["group"] for a in selected))==2*n
with (R/"external.json").open("x") as f:json.dump(selected,f)
print(n)
