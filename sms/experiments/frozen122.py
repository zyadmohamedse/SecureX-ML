"""Save the exact candidate and numerical panel identities before first use."""
from candidate122 import *
from hashlib import sha256
import json,sys
LOCK=OUT/'frozen122.json'
def hashes():
    files=[Path(__file__).with_name(n+'.py') for n in ['candidate122','consent122','safety122','review121','mobile119_followup','mobile119_policy','pair122','nested122']]
    files+=[D/'en_119cal.npz']
    for l in ('en','msa'):
        files+=[D/f'{l}_{suffix}' for suffix in ['119weights.npz','119pool.npy','bridge121.npz','pair122.npz','119.bin']]
        files+=[DEST/f'{l}.bin',D/f'bridge121/{l}.bin']
        for k in (['held122','public122'] if l=='en' else ['public122']):
            files.extend([D/f'{l}_118_{k}.npz',D/f'{l}_s110_{k}_x.npz'])
    return {str(x).replace('\\','/'):sha256(x.read_bytes()).hexdigest() for x in files}
def check():
    if hashes()!=json.loads(LOCK.read_text()):raise RuntimeError('Frozen input changed')
if __name__=='__main__':
    if sys.argv[1]=='lock':
        with LOCK.open('x') as f:json.dump(hashes(),f,indent=2)
    elif sys.argv[1]=='verify':check()
    elif sys.argv[1]=='evaluate':
        check()
        if (OUT/'fresh122.csv').exists():raise RuntimeError('Already evaluated. Use reproduce for an explicit replay.')
        replay(True)
    elif sys.argv[1]=='reproduce':
        check()
        old=(OUT/'fresh122.csv').read_bytes()
        replay(True)
        assert (OUT/'fresh122.csv').read_bytes()==old
    else:raise ValueError(sys.argv[1])
