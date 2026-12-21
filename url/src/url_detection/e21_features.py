"""Versioned URL-only additions; originals and the E1 extractor are unchanged."""
from collections import Counter
import math
import re
from urllib.parse import unquote, urlsplit

from url_detection.features import count_digits, registrable_domain

MAX_ANALYSIS = 16384
AUTHORITY = ('authority_parse_error','authority_userinfo_present','authority_userinfo_length',
             'authority_explicit_port','authority_nondefault_port','authority_invalid_port',
             'registered_domain_length','subdomain_text_length','max_host_label_length')
STATISTICS = ('analysis_truncated','host_entropy','path_entropy','query_entropy',
              'host_digit_ratio','path_digit_ratio','query_digit_ratio','longest_digit_run',
              'path_segment_count','max_path_segment_length','query_parameter_count',
              'max_query_value_length','repeated_query_key_count')
ENCODING = ('valid_escape_count','invalid_percent_count','encoded_separator_count',
            'decoded_length_ratio','decoded_entropy_delta','nested_url_count',
            'cross_domain_nested_url_count','decoded_dot_count_delta')
GROUPS = (AUTHORITY, STATISTICS, ENCODING)
ESCAPE = re.compile(r'%[0-9a-fA-F]{2}')
SEPARATOR = re.compile(r'%(?:2f|3a|40|3f|26|3d|23|5c)',re.I)
NESTED = re.compile(r'https?://[^/?#&\s<>"\\]+',re.I)


def entropy(text):
    if not text: return 0.
    n=len(text)
    return -sum((v/n)*math.log2(v/n) for v in Counter(text).values())


def additions(url):
    if not isinstance(url,str): raise TypeError('URL string required')
    text=url.strip()[:MAX_ANALYSIS]
    host=path=query=fragment=authority=''; parse_error=0; port_invalid=0; port=None; scheme=''
    try:
        parts=urlsplit(text); host=parts.hostname or ''; path=parts.path; query=parts.query
        fragment=parts.fragment; authority=parts.netloc; scheme=parts.scheme.lower()
        try: port=parts.port
        except ValueError: port_invalid=1
    except ValueError: parse_error=1
    host=host.rstrip('.')
    domain=registrable_domain(host) if host else ''
    subdomain=host[:-(len(domain)+1)] if domain and host.endswith('.'+domain) else ''
    userinfo,at,hostport=authority.rpartition('@')
    if not at: hostport=authority
    explicit = bool(hostport.startswith('[') and ']:' in hostport or not hostport.startswith('[') and ':' in hostport)
    default={'http':80,'https':443}.get(scheme)
    a=dict(zip(AUTHORITY,[parse_error,int(bool(at)),len(userinfo) if at else 0,
        int(explicit),int(port is not None and port!=default),port_invalid,
        len(domain),len(subdomain),max(map(len,host.split('.')),default=0)]))
    segments=[s for s in path.split('/') if s]
    parameters=[p for p in query.split('&') if p]
    keys=[p.partition('=')[0] for p in parameters]
    b=dict(zip(STATISTICS,[int(len(url.strip())>MAX_ANALYSIS),entropy(host),entropy(path),entropy(query),
        count_digits(host)/max(1,len(host)),count_digits(path)/max(1,len(path)),count_digits(query)/max(1,len(query)),
        max((len(m.group()) for m in re.finditer(r'[0-9]+',text)),default=0),len(segments),
        max(map(len,segments),default=0),len(parameters),
        max((len(p.partition('=')[2]) for p in parameters),default=0),len(keys)-len(set(keys))]))
    decoded=unquote(text,encoding='utf-8',errors='replace')
    nested=[]
    # Inspect text in URL components, never fetch or resolve a redirect.
    for part in [path,query,fragment]:
        for match in NESTED.finditer(unquote(part,encoding='utf-8',errors='replace')):
            if len(nested)>=16: break
            try: nested.append(registrable_domain(urlsplit(match.group()).hostname or ''))
            except ValueError: nested.append('')
    valid=len(ESCAPE.findall(text))
    c=dict(zip(ENCODING,[valid,text.count('%')-valid,len(SEPARATOR.findall(text)),
        len(decoded)/max(1,len(text)),entropy(decoded)-entropy(text),len(nested),
        sum(bool(d) and bool(domain) and d!=domain for d in nested),decoded.count('.')-text.count('.')]))
    return a,b,c
