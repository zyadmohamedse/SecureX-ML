"""Pinned E1 inputs and compact content-addressed numerical feature caches."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import tldextract

from url_detection.collect_phishing_v2 import PROJECT_ROOT, describe_file
from url_detection.features import extract_url_features
from url_detection.ingest_dataset_v2 import read_rows
from url_detection.release_dataset_v2 import check

FEATURES=tuple(extract_url_features('https://example.invalid/'))


def write_json(path,value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def same_identity(left,right):
    def resolved(item):
        path=Path(item['path'])
        return (path if path.is_absolute() else PROJECT_ROOT/path).resolve()
    return resolved(left)==resolved(right) and all(left.get(k)==right.get(k) for k in ['bytes','sha256','rows'])


def release_inputs(pointer_path):
    pointer=json.loads(pointer_path.read_text())
    frozen_path=check(pointer['frozen_manifest']);frozen=json.loads(frozen_path.read_text())
    if frozen['status']!='FROZEN_RESEARCH_DATASET_V2_R2_READY_FOR_E1':
        raise ValueError('approved frozen v2-r2 release required')
    for split in ['train','validation']:
        item=pointer[split]
        if not any(same_identity(item,approved) for approved in frozen['artifacts']) or Path(item['path']).name!=split+'.csv.gz':
            raise ValueError('training pointer differs from approved partition')
        check(item)
    for identity in frozen['evidence']:
        check(identity)
    parent=json.loads(check(frozen['parent']).read_text())
    features_identity=next(i for i in parent['evidence'] if Path(i['path']).name=='features.py')
    check(features_identity)
    # Checksums protect reserved files without parsing them or making predictions.
    for identity in frozen['artifacts']:check(identity)
    return pointer,frozen,features_identity


def feature_cache(item,split,root):
    if split not in {'TRAIN','VALIDATION'}:raise ValueError('E1 cannot extract reserved test features')
    snapshot=Path(tldextract.__file__).parent/'.tld_set_snapshot'
    spec={'input':item,'split':split,'features':FEATURES,'dtype':'float64',
        'extractor':describe_file(Path(__file__).with_name('features.py')),
        'loader':describe_file(Path(__file__)),'tldextract_version':tldextract.__version__,
        'psl':describe_file(snapshot)}
    key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    destination=root/key
    marker=destination/'manifest.json'
    if destination.exists():
        if not marker.is_file():raise ValueError('incomplete feature cache; preserve and use a new cache root')
        cached=json.loads(marker.read_text())
        if cached['spec']!=json.loads(json.dumps(spec)):raise ValueError('cache specification mismatch')
        for identity in cached['outputs']:check(identity)
    else:
        if shutil.disk_usage(root.parent).free<500_000_000:raise ValueError('insufficient cache space')
        destination.mkdir(parents=True)
        x=np.lib.format.open_memmap(destination/'x.npy',mode='w+',dtype=np.float64,shape=(item['rows'],len(FEATURES)))
        y=np.lib.format.open_memmap(destination/'y.npy',mode='w+',dtype=np.uint8,shape=(item['rows'],))
        metadata=[];labels=Counter(); count=0
        for number,row in read_rows(check(item),{'format':'csv','url_column':'url','label_column':'label'}):
            if count>=item['rows'] or row['split']!=split or row['label'] not in {'BENIGN','PHISHING'}:
                raise ValueError('invalid frozen partition row')
            values=extract_url_features(row['url'])
            if tuple(values)!=FEATURES:raise ValueError('feature ordering changed')
            x[count]=tuple(values.values());y[count]=row['label']=='PHISHING';labels[row['label']]+=1
            if split=='VALIDATION':
                metadata.append({'source':row['source'],
                    'provenance_sources':json.loads(row['provenance_sources_json']),
                    'url_sha256':hashlib.sha256(row['url'].encode()).hexdigest(),
                    'physical_csv_row_number':number})
            count+=1
            if count%50000==0:print(json.dumps({'stage':'features','split':split,'rows':count}),flush=True)
        if count!=item['rows'] or not np.isfinite(x).all():raise ValueError('feature count or finiteness failed')
        x.flush();y.flush();del x,y
        with gzip.open(destination/'metadata.json.gz','wt',encoding='utf-8') as stream:
            json.dump(metadata,stream)
        check(item)
        cached={'status':'COMPLETED_E1_FEATURE_CACHE','spec':json.loads(json.dumps(spec)),
            'class_counts':dict(labels),'outputs':[describe_file(destination/name) for name in ['x.npy','y.npy','metadata.json.gz']]}
        write_json(marker,cached)
    with gzip.open(destination/'metadata.json.gz','rt',encoding='utf-8') as stream:metadata=json.load(stream)
    x=np.load(destination/'x.npy',mmap_mode='r',allow_pickle=False)
    y=np.load(destination/'y.npy',mmap_mode='r',allow_pickle=False)
    if x.shape!=(item['rows'],len(FEATURES)) or y.shape!=(item['rows'],):raise ValueError('cache shape mismatch')
    if split=='VALIDATION' and len(metadata)!=len(y):raise ValueError('metadata alignment failed')
    return x,y,metadata,describe_file(marker)
