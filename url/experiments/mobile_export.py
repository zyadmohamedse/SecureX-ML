"""Serialize numeric sklearn histogram trees for the private SecureX Android pilot."""
import struct,hashlib,json,joblib,math
from pathlib import Path
root=Path(__file__).resolve().parents[1]
d=root/"reports/url_challenger_v1/cycles_01"
q=d/"mixed_review/mobile"
out=q/"android"
out.mkdir(exist_ok=True)
def export():
    meta={"engine":"url-local-3","models":{}}
    with (out/"policy.bin").open("wb") as f:
        f.write(b"SXP1")
        for name,file,t in [("https",d/"tree19.joblib",json.loads((d/"mixed_review/lock.json").read_text())["cut"]["current"]),
                            ("http",q/"http.joblib",json.loads((q/"selection.json").read_text())["threshold"])]:
            m=joblib.load(file)
            assert m.classes_.tolist()==[False,True] and m.n_features_in_==(22 if name=="https" else 44)
            meta["models"][name]=dict(threshold=t,features=m.n_features_in_,trees=len(m._predictors))
            f.write(struct.pack(">di",float(m._baseline_prediction[0,0])-math.log(t/(1-t)),len(m._predictors)))
            for tree, in m._predictors:
                nodes=tree.nodes
                f.write(struct.pack(">i",len(nodes)))
                for n in nodes:
                    assert not n["is_categorical"]
                    leaf=bool(n["is_leaf"])
                    f.write(struct.pack(">bhhd",-1 if leaf else int(n["feature_idx"]),int(n["left"]),int(n["right"]),
                                        float(n["value"] if leaf else n["num_threshold"])))
    old=json.loads((root.parent/"core/ml/src/main/assets/e8/manifest.json").read_text())
    meta["sha256"]=old["sha256"]
    meta["sha256"]["policy.bin"]=hashlib.sha256((out/"policy.bin").read_bytes()).hexdigest()
    (out/"manifest.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(meta["models"],(out/"policy.bin").stat().st_size)
if __name__=="__main__":export()
