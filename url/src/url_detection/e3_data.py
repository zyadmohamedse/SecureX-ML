"""TRAIN-only character vocabulary and immutable raw-URL encoding caches."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from url_detection.collect_phishing_v2 import describe_file
from url_detection.e1_data import write_json
from url_detection.ingest_dataset_v2 import read_rows
from url_detection.release_dataset_v2 import check

PAD,UNKNOWN,TRUNCATION=0,1,2


def tokenizer_from_training(item,maximum_length=256,tail_length=64):
    if maximum_length<16 or not 0<tail_length<maximum_length-2:
        raise ValueError('invalid character sequence policy')
    characters=set();lengths=[];counts=Counter()
    for _,row in read_rows(check(item),{'format':'csv','url_column':'url','label_column':'label'}):
        if row['split']!='TRAIN':raise ValueError('vocabulary may fit TRAIN only')
        characters.update(row['url']);lengths.append(len(row['url']));counts[row['label']]+=1
    if len(lengths)!=item['rows'] or len(characters)+3>np.iinfo(np.uint16).max:
        raise ValueError('training vocabulary count or token capacity failed')
    return {'kind':'observed TRAIN Unicode codepoints, exact URL case/encoding retained',
        'characters':sorted(characters),'pad_id':PAD,'unknown_id':UNKNOWN,'truncation_id':TRUNCATION,
        'maximum_length':maximum_length,'tail_length':tail_length,
        'head_length':maximum_length-tail_length-1,'vocabulary_fit_input':item,
        'training_profile':{'rows':len(lengths),'class_counts':dict(counts),'vocabulary_size':len(characters)+3,
            'url_length_p95':float(np.percentile(lengths,95)),'url_length_p99':float(np.percentile(lengths,99)),
            'url_length_max':int(max(lengths)),'over_maximum_length_rows':int(np.sum(np.asarray(lengths)>maximum_length))},
        'policy':'No URL normalization, lowercasing or percent decoding. Overlong input keeps head + explicit TRUNCATION token + tail. Dataset originals remain unchanged.'}


def encode_url(url,tokenizer,mapping=None):
    if not isinstance(url,str) or not url:raise ValueError('nonempty original URL required')
    mapping=mapping or {char:index+3 for index,char in enumerate(tokenizer['characters'])}
    limit=tokenizer['maximum_length'];head=tokenizer['head_length'];tail=tokenizer['tail_length']
    if len(url)>limit:
        ids=[mapping.get(c,UNKNOWN) for c in url[:head]]+[TRUNCATION]+[mapping.get(c,UNKNOWN) for c in url[-tail:]]
    else:ids=[mapping.get(c,UNKNOWN) for c in url]
    result=np.zeros(limit,dtype=np.uint16);result[:len(ids)]=ids
    return result


def sequence_cache(item,split,tokenizer,cache_root):
    if split not in {'TRAIN','VALIDATION'}:raise ValueError('reserved test encoding is prohibited during E3')
    spec={'input':item,'split':split,'tokenizer':tokenizer,
        'encoder':describe_file(Path(__file__)),'reader':describe_file(Path(__file__).with_name('ingest_dataset_v2.py')),
        'dtype':'uint16','numpy_version':np.__version__}
    key=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()
    destination=cache_root/key;marker=destination/'manifest.json'
    if destination.exists():
        if not marker.is_file():raise ValueError('preserve incomplete sequence cache; use a new root')
        cached=json.loads(marker.read_text())
        if cached['spec']!=spec:raise ValueError('sequence cache specification mismatch')
        for identity in cached['outputs']:check(identity)
    else:
        destination.mkdir(parents=True)
        x=np.lib.format.open_memmap(destination/'tokens.npy',mode='w+',dtype=np.uint16,
            shape=(item['rows'],tokenizer['maximum_length']))
        y=np.lib.format.open_memmap(destination/'labels.npy',mode='w+',dtype=np.uint8,shape=(item['rows'],))
        mapping={char:index+3 for index,char in enumerate(tokenizer['characters'])}
        counts=Counter();metadata=[];count=0
        for number,row in read_rows(check(item),{'format':'csv','url_column':'url','label_column':'label'}):
            if count>=item['rows'] or row['split']!=split or row['label'] not in {'BENIGN','PHISHING'}:
                raise ValueError('invalid frozen sequence row')
            tokens=encode_url(row['url'],tokenizer,mapping)
            x[count]=tokens;y[count]=row['label']=='PHISHING'
            counts[row['label']]+=1;counts['truncated_rows']+=len(row['url'])>tokenizer['maximum_length']
            counts['unknown_retained_characters']+=int(np.sum(tokens==UNKNOWN))
            counts['retained_tokens']+=int(np.sum(tokens!=PAD))
            if split=='VALIDATION':metadata.append({'source':row['source'],
                'provenance_sources':json.loads(row['provenance_sources_json']),
                'url_sha256':hashlib.sha256(row['url'].encode()).hexdigest(),'physical_csv_row_number':number})
            count+=1
            if count%50000==0:print(json.dumps({'stage':'character_encoding','split':split,'rows':count}),flush=True)
        if count!=item['rows']:raise ValueError('sequence row count differs')
        x.flush();y.flush();del x,y
        with gzip.open(destination/'metadata.json.gz','wt',encoding='utf-8') as stream:json.dump(metadata,stream)
        check(item)
        cached={'status':'COMPLETED_E3_RAW_URL_SEQUENCE_CACHE','spec':spec,'counts':dict(counts),
            'outputs':[describe_file(destination/name) for name in ['tokens.npy','labels.npy','metadata.json.gz']]}
        write_json(marker,cached)
    x=np.load(destination/'tokens.npy',mmap_mode='r',allow_pickle=False)
    y=np.load(destination/'labels.npy',mmap_mode='r',allow_pickle=False)
    with gzip.open(destination/'metadata.json.gz','rt',encoding='utf-8') as stream:metadata=json.load(stream)
    if x.shape!=(item['rows'],tokenizer['maximum_length']) or y.shape!=(item['rows'],):
        raise ValueError('sequence cache shape differs')
    if split=='VALIDATION' and len(metadata)!=len(y):raise ValueError('sequence metadata misalignment')
    return x,y,metadata,describe_file(marker),cached['counts']
