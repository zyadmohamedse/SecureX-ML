"""Check packaged files and published counts without reading any personal inputs."""
import ast
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

root = Path(__file__).resolve().parents[1]


def check(ok, label):
    if not ok:
        raise ValueError(label)


def rows(name):
    with (root / "research/comparisons" / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def verify_counts():
    details = rows("final124.csv")
    summary = rows("summary124.csv")
    check({r["method"] for r in summary} == {"review_or_high", "notify"}, "thresholds")
    for r in summary:
        group = [d for d in details if d["panel"] == "main" and d["origin"] == "model"
                 and d["method"] == r["method"]]
        check(sorted(d["lang"] for d in group) == ["en", "msa"], "language panels")
        n, pos, tp, fp, fn, tn = (int(r[k]) for k in "n positive tp fp fn tn".split())
        for key in ["n", "positive", "tp"]:
            check(sum(int(d[key]) for d in group) == int(r[key]), key)
        check(fp == sum(int(d["fp"]) + int(d["escalated"]) for d in group), "spam")
        check(tp + fn == pos and tn + fp == n - pos, "matrix")
        for key, value in dict(accuracy=(tp+tn)/n, precision=tp/(tp+fp), recall=tp/pos,
                               f1=2*tp/(2*tp+fp+fn), nonphish_per1000=10*fp/(fp+tn)).items():
            check(abs(float(r[key])-100*value) < .0051, key)
    manual = rows("manual127.csv")
    check(sorted(r["language"] for r in manual) == ["en", "msa"], "manual languages")
    for key, expected in dict(n=3507, phishing=1278, automatic_high=174, manual_high=208,
                              manual_high_tp=199, manual_review_or_high_tp=1083,
                              manual_unknown=2274).items():
        check(sum(int(r[key]) for r in manual) == expected, key)
    for r in rows("url.csv"):
        check(int(r["phish"]) + int(r["benign"]) == int(r["n"]), "panel")
        for a, b, key in [("correct", "n", "accuracy"), ("tp", "phish", "recall"),
                          ("fp", "benign", "fpr")]:
            check(abs(100*int(r[a])/int(r[b])-float(r[key])) < .0051, key)


def verify_assets():
    hashes = json.loads((root / "checksums.json").read_text())
    check(len(hashes) == 10, "asset inventory")
    for name, digest in hashes.items():
        check(hashlib.sha256((root/name).read_bytes()).hexdigest() == digest, name)
    manifest = json.loads((root/"url/deployment/assets/manifest.json").read_text())
    check(manifest["engine"] == "url-local-4", "engine")
    for name, digest in manifest["sha256"].items():
        check(hashes["url/deployment/assets/"+name] == digest, name)


def load_runners():
    with tempfile.TemporaryDirectory() as tmp:
        for track in ("url", "sms"):
            folder = root/track/"deployment"
            assets = folder/"assets"
            subprocess.run(["javac", "--release", "17", "-encoding", "UTF-8", "-d", tmp,
                            *map(str, folder.glob("*.java"))], check=True)
            args, payload = ["Probe124", str(assets)], bytes(4)
            if track == "url":
                with (assets/"tree.txt").open(encoding="utf8") as f:
                    names = next(s.strip().split("=", 1)[1] for s in f if s.startswith("feature_names="))
                args, payload = ["com.securex.core.ml.e8.MobileRunner", str(assets), names], b""
            subprocess.run(["java", "-cp", tmp, *args], input=payload, check=True)


if __name__ == "__main__":
    for track in ("url", "sms", "backend", "tests"):
        for p in (root/track).rglob("*.py"):
            ast.parse(p.read_text(encoding="utf-8-sig"), filename=str(p))
    verify_assets()
    verify_counts()
    load_runners()
    print("Verified source syntax, assets, aggregate counts and JVM startup with zero inputs.")
