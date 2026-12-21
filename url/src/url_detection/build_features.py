"""Apply lexical feature extraction to the baseline datasets.

Builds one feature matrix per granularity written by prepare_dataset:

    url_features_v1.csv     from url_baseline_v1.csv     (benign URLs synthesized)
    domain_features_v1.csv  from domain_baseline_v1.csv  (use this one for evaluation)

Usage:
    python -m url_detection.build_features
"""

from pathlib import Path
import sys

import pandas as pd

from url_detection.features import extract_domain_features, extract_url_features


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# (name, input file, key column, metadata columns, extractor, output file)
LEVELS = [
    (
        "URL",
        PROCESSED_DIR / "url_baseline_v1.csv",
        "url",
        ["url", "domain", "label", "source"],
        extract_url_features,
        PROCESSED_DIR / "url_features_v1.csv",
    ),
    (
        "DOMAIN",
        PROCESSED_DIR / "domain_baseline_v1.csv",
        "domain",
        ["domain", "label", "source"],
        extract_domain_features,
        PROCESSED_DIR / "domain_features_v1.csv",
    ),
]


def require(path):
    if not path.exists():
        sys.exit(
            f"Missing input file: {path}\n"
            "Run `python -m url_detection.prepare_dataset` first."
        )
    return path


def build(name, input_file, key, metadata_columns, extractor, output_file):
    dataset = pd.read_csv(require(input_file)).reset_index(drop=True)

    print(f"=== {name} LEVEL ===")
    print(f"Loaded {len(dataset):,} rows.")

    feature_rows = dataset[key].apply(
        extractor
    )

    features = pd.DataFrame(
        feature_rows.tolist()
    )

    result = pd.concat(
        [
            dataset[metadata_columns],
            features
        ],
        axis=1
    )

    result.to_csv(
        output_file,
        index=False,
        encoding="utf-8"
    )

    print(f"Rows: {len(result):,}")
    print(f"Features: {len(features.columns)}")

    print()
    print("Feature names:")
    for column in features.columns:
        print(f"  - {column}")

    print()
    print("Saved to:")
    print(output_file)
    print()


def main():
    for level in LEVELS:
        build(*level)


if __name__ == "__main__":
    main()
