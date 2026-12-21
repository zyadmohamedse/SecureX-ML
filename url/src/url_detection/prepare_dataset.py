"""Build the baseline URL-detection datasets from Tranco (benign) + OpenPhish (phishing).

Two granularities are written, because the two sources don't observe the same thing:

    url_baseline_v1.csv     one row per URL. Tranco only lists domains, so every
                            benign URL here is synthesized as https://<domain>/ —
                            its scheme, path and query are template output, not
                            observations. Kept for pipeline work; do not use it to
                            judge a model.

    domain_baseline_v1.csv  one row per registrable domain. Both classes are reduced
                            to the same thing, so nothing is fabricated for either
                            side. This is the dataset to evaluate on.

Every run also writes a manifest to data/manifests/ recording input checksums,
outputs, parameters and library versions.

Usage:
    python -m url_detection.prepare_dataset
"""

from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit
import hashlib
import json
import platform
import sys

import pandas as pd
import tldextract

from url_detection.features import HOSTING_PLATFORM_SUFFIXES, registrable_domain


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
MANIFEST_DIR = DATA_DIR / "manifests"


TRANCO_FILE = RAW_DIR / "tranco" / "top-1m.csv"
OPENPHISH_FILE = RAW_DIR / "openphish" / "openphish.txt"

URL_OUTPUT_FILE = PROCESSED_DIR / "url_baseline_v1.csv"
DOMAIN_OUTPUT_FILE = PROCESSED_DIR / "domain_baseline_v1.csv"

URL_CONFLICTS_FILE = INTERIM_DIR / "label_conflicts_url.csv"
DOMAIN_CONFLICTS_FILE = INTERIM_DIR / "label_conflicts_domain.csv"

TRANCO_LIMIT = 10_000
OPENPHISH_LIMIT = 10_000


def require(path):
    if not path.exists():
        sys.exit(f"Missing input file: {path}\nPut the raw source there and re-run.")
    return path


def hostname_of(url):
    try:
        return urlsplit(url).hostname or ""
    except ValueError:
        return ""


def load_tranco(limit=TRANCO_LIMIT):
    dataframe = pd.read_csv(
        require(TRANCO_FILE),
        names=["rank", "domain"],
        header=None,
        nrows=limit,
        dtype={"rank": "int64", "domain": "string"}
    )

    dataframe["domain"] = dataframe["domain"].str.strip().str.lower()
    dataframe = dataframe[dataframe["domain"].notna()].copy()

    # Synthesized: Tranco provides a domain, not a URL. See module docstring.
    dataframe["url"] = "https://" + dataframe["domain"] + "/"
    dataframe["domain"] = dataframe["domain"].map(registrable_domain)
    dataframe["label"] = "BENIGN"
    dataframe["source"] = "tranco"

    return dataframe[["url", "domain", "label", "source"]]


def load_openphish(limit=OPENPHISH_LIMIT):
    with open(require(OPENPHISH_FILE), "r", encoding="utf-8") as file:
        urls = [
            line.strip()
            for line in file
            if line.strip()
        ]

    urls = urls[:limit]

    dataframe = pd.DataFrame({
        "url": urls,
        "label": "PHISHING",
        "source": "openphish"
    })

    dataframe["domain"] = dataframe["url"].map(hostname_of).map(registrable_domain)

    return dataframe[["url", "domain", "label", "source"]]


def split_label_conflicts(dataset, key="url"):
    """Collapse exact (key, label) repeats, then quarantine keys carrying more than one label.

    An exact repeat is safe to collapse. The same key under conflicting labels is not:
    dropping on the key alone keeps whichever row sorted first, which here would always be
    the BENIGN one (benign is concatenated first), silently relabeling known phishing as
    safe. Conflicts are pulled out for review instead of resolved by accident.
    """
    dataset = dataset.drop_duplicates(subset=[key, "label"], keep="first")

    labels_per_key = dataset.groupby(key)["label"].transform("nunique")
    conflicts = dataset[labels_per_key > 1].sort_values(key).reset_index(drop=True)
    clean = dataset[labels_per_key == 1].reset_index(drop=True)

    return clean, conflicts


def write_conflicts(conflicts, path):
    if len(conflicts):
        INTERIM_DIR.mkdir(parents=True, exist_ok=True)
        conflicts.to_csv(path, index=False, encoding="utf-8")
    else:
        # A file left over from an earlier run would report conflicts that no longer exist.
        path.unlink(missing_ok=True)


def build_level(combined, key, columns, conflicts_path):
    before = len(combined)
    clean, conflicts = split_label_conflicts(combined, key=key)
    collapsed = before - len(clean) - len(conflicts)
    write_conflicts(conflicts, conflicts_path)
    return clean[columns], conflicts, collapsed


def sha256_of(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def describe_file(path, rows=None):
    entry = {
        "path": path.relative_to(PROJECT_ROOT).as_posix(),
        "bytes": path.stat().st_size,
        "sha256": sha256_of(path),
    }
    if rows is not None:
        entry["rows"] = rows
    return entry


def write_manifest(outputs, stats):
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    created = datetime.now(timezone.utc)
    manifest_path = MANIFEST_DIR / f"prepare_dataset_{created:%Y%m%dT%H%M%SZ}.json"

    manifest = {
        "script": "url_detection.prepare_dataset",
        "created_utc": created.isoformat(timespec="seconds"),
        "params": {
            "tranco_limit": TRANCO_LIMIT,
            "openphish_limit": OPENPHISH_LIMIT,
            "psl_private_domains": True,
            "hosting_platform_suffixes": HOSTING_PLATFORM_SUFFIXES,
        },
        # The Public Suffix List snapshot ships inside tldextract, so its version
        # decides how hostnames map to registrable domains.
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "tldextract": tldextract.__version__,
        },
        "inputs": [describe_file(TRANCO_FILE), describe_file(OPENPHISH_FILE)],
        "outputs": [describe_file(path, rows) for path, rows in outputs],
        "stats": stats,
    }

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path


def print_level(title, dataset, conflicts, collapsed, key, path):
    print(f"=== {title} ===")
    print("Total samples:", len(dataset))
    if collapsed:
        print("Exact duplicate rows collapsed:", collapsed)
    if len(conflicts):
        print(f"!! LABEL CONFLICTS: {conflicts[key].nunique()} {key}(s) carry more than one label.")
        print("   Held out of the dataset for review:", path)
    print()
    print("Class counts:")
    print(dataset["label"].value_counts())
    print()


def main():
    benign = load_tranco()
    phishing = load_openphish()

    combined = pd.concat(
        [benign, phishing],
        ignore_index=True
    )

    unparseable = combined["domain"].eq("")
    if unparseable.any():
        print(f"Dropped {int(unparseable.sum())} row(s) with no parseable hostname.")
        combined = combined[~unparseable].reset_index(drop=True)

    url_dataset, url_conflicts, url_collapsed = build_level(
        combined, "url", ["url", "domain", "label", "source"], URL_CONFLICTS_FILE
    )
    domain_dataset, domain_conflicts, domain_collapsed = build_level(
        combined, "domain", ["domain", "label", "source"], DOMAIN_CONFLICTS_FILE
    )

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    url_dataset.to_csv(URL_OUTPUT_FILE, index=False, encoding="utf-8")
    domain_dataset.to_csv(DOMAIN_OUTPUT_FILE, index=False, encoding="utf-8")

    manifest_path = write_manifest(
        outputs=[
            (URL_OUTPUT_FILE, len(url_dataset)),
            (DOMAIN_OUTPUT_FILE, len(domain_dataset)),
        ],
        stats={
            "url_level": {
                "rows": len(url_dataset),
                "duplicates_collapsed": url_collapsed,
                "conflicting_keys": int(url_conflicts["url"].nunique()) if len(url_conflicts) else 0,
                "class_counts": url_dataset["label"].value_counts().to_dict(),
            },
            "domain_level": {
                "rows": len(domain_dataset),
                "duplicates_collapsed": domain_collapsed,
                "conflicting_keys": int(domain_conflicts["domain"].nunique()) if len(domain_conflicts) else 0,
                "class_counts": domain_dataset["label"].value_counts().to_dict(),
            },
        },
    )

    print("Datasets created.")
    print()
    print_level("URL LEVEL (benign URLs synthesized)", url_dataset, url_conflicts,
                url_collapsed, "url", URL_CONFLICTS_FILE)
    print_level("DOMAIN LEVEL (use this one for evaluation)", domain_dataset, domain_conflicts,
                domain_collapsed, "domain", DOMAIN_CONFLICTS_FILE)
    print("Saved to:")
    print(URL_OUTPUT_FILE)
    print(DOMAIN_OUTPUT_FILE)
    print()
    print("Manifest:")
    print(manifest_path)


if __name__ == "__main__":
    main()
