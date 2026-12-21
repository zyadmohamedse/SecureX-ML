"""Derived model views, preserving original URLs and exact component spelling."""
import csv
import gzip
import hashlib
import json
import re
from pathlib import Path

from url_detection.collect_phishing_v2 import describe_file
from url_detection.e1_data import write_json
from url_detection.ingest_dataset_v2 import read_rows
from url_detection.release_dataset_v2 import check

HTTP_AUTHORITY = re.compile(r'^(https?)://([^/?#]*)', re.IGNORECASE | re.ASCII)
ASCII_DNS = re.compile(r'^[A-Za-z0-9_.-]+$', re.ASCII)


def model_view(url):
    """Only HTTP(S) scheme and plain ASCII DNS host case; never rebuild a URL."""
    if not isinstance(url, str) or not url: raise ValueError('nonempty URL required')
    match = HTTP_AUTHORITY.match(url)
    if not match: return url
    authority = match.group(2)
    userinfo, separator, hostport = authority.rpartition('@')
    if not separator: hostport = authority
    prefix = userinfo + '@' if separator else ''
    # Preserve IPv6 literals/zones, Unicode and percent-encoded host spelling.
    # Their canonical handling requires a separately reviewed policy.
    if ':' in hostport and not hostport.startswith('['):
        hostname, colon, port = hostport.rpartition(':')
        suffix = colon + port
    else:
        hostname, suffix = hostport, ''
    if ASCII_DNS.fullmatch(hostname): hostname = hostname.lower()
    converted = prefix + hostname + suffix
    return match.group(1).lower() + '://' + converted + url[match.end():]


def development_case_variants(url):
    """Exact-spelling variants for component-case tests; no URL reconstruction."""
    match = HTTP_AUTHORITY.match(url)
    if not match: return []
    result = [('scheme_case', match.group(1).upper() + url[len(match.group(1)):])]
    authority = match.group(2)
    prefix, separator, hostport = authority.rpartition('@')
    if not separator: hostport = authority
    hostname, colon, port = hostport.rpartition(':')
    if not colon: hostname, port = hostport, ''
    if ASCII_DNS.fullmatch(hostname):
        transformed = (prefix + '@' if separator else '') + hostname.upper() + (':' + port if colon else '')
        result.append(('host_case', url[:match.start(2)] + transformed + url[match.end(2):]))
    return [(name, value) for name, value in result if value != url]


def derived_partition(identity, split, root):
    if split not in {'TRAIN', 'VALIDATION'}: raise ValueError('E5 may derive TRAIN/VALIDATION only')
    spec = {'input': identity, 'split': split, 'view_code': describe_file(Path(__file__))}
    key = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    destination = root / key; marker = destination / 'manifest.json'
    if destination.exists():
        if not marker.exists(): raise ValueError('preserve partial derived partition')
        cached = json.loads(marker.read_text()); assert cached['spec'] == spec
        for item in cached['outputs']: check(item)
    else:
        destination.mkdir(parents=True)
        path = destination / (split.lower() + '.csv.gz')
        metadata = []; changed = 0
        with gzip.open(path, 'wt', encoding='utf-8', newline='') as stream:
            writer = None
            for number, row in read_rows(check(identity), {'format': 'csv', 'url_column': 'url', 'label_column': 'label'}):
                if row['split'] != split: raise ValueError('unexpected derived split')
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row) + ['original_url', 'original_physical_csv_row_number'])
                    writer.writeheader()
                original = row['url']; derived = model_view(original)
                changed += original != derived
                writer.writerow({**row, 'url': derived, 'original_url': original,
                    'original_physical_csv_row_number': number})
                metadata.append({'source': row['source'], 'provenance_sources': json.loads(row['provenance_sources_json']),
                    'url_sha256': hashlib.sha256(original.encode()).hexdigest(),
                    'physical_csv_row_number': number})
        if len(metadata) != identity['rows']: raise ValueError('derived count differs')
        meta_path = destination / 'original_metadata.json.gz'
        with gzip.open(meta_path, 'wt', encoding='utf-8') as stream: json.dump(metadata, stream)
        cached = {'status': 'DERIVED_MODEL_VIEW_NOT_A_DATASET_RELEASE', 'spec': spec,
            'changed_model_views': changed, 'outputs': [describe_file(path, len(metadata)), describe_file(meta_path)]}
        write_json(marker, cached)
    with gzip.open(check(cached['outputs'][1]), 'rt', encoding='utf-8') as stream: metadata = json.load(stream)
    return cached['outputs'][0], metadata, describe_file(marker)
