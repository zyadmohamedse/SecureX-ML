"""Bounded follow-up. Distinguish proposed priority interruptions from broad detection."""
from delivery121 import *
from mobile119_notify import project as inbox

def review(l,f,a,t,m):
    _,known,sale,protect,act,live,notice,link,contact,risk,danger=f.T
    local,real,mix,external=m.transpose(1,0,2)
    support=np.minimum(mix,external)
    if l=='en':
        recover=known&live&act&~sale&~t&protect&~notice&(local[:,1]>0)&(support[:,1]>.75)
        defer=known&~act&~protect&(local[:,0]>0)&(support[:,0]>.75)
        a=(a|recover)&~defer
    else:
        t=t|(~a&known&~danger&(local[:,2]>.75)&(support[:,2]>1))
    priority=a&known&(mix[:,1]>.5)
    return a,t,priority

def run(l):
    dest=D/'bridge121'
    rows=[]
    with (dest/f'{l}.policy').open('wb') as out:
        for k in keys(l)+['audit118','blind119']:
            v=data(l,k);j=v['j']
            if not j.any():continue
            for o in (['out','source'] if k in ('main','ots') and (l,k)!=('msa','ots') else ['out']):
                f=flags(v)
                x=np.load(D/f'{l}_119{o}_{k}.npy')
                w=np.load(D/f'{l}_119evidence_{o}_{k}.npy')
                a,r,t=(routed if o=='out' else route)(l,f,x,w)
                m=np.load(D/f'{l}_bridge121_{o}_{k}.npy')
                p,tag,push=review(l,f,a,t,m)
                if o=='out':
                    emit(out,text(l,k)[j],f[j],np.select([push[j],p[j],tag[j]],[1,3,2],0))
                for name,pred,info in [('119',a,t),('121',p,tag),('priority',push,tag)]:
                    rows.append(dict(lang=l,panel=k,origin=o,method=name,**measure(v['y'][j],a[j],pred[j],info[j])))
    return rows
def report():
    rows=run('en')+run('msa')
    write('review121.csv',rows)
    idx={(r['lang'],r['panel'],r['method']):r for r in rows if r['origin']=='out'}
    mix=[]
    for (l,k,m),r in idx.items():
        if k not in ('main','ots','smishx_screened','blind119','reserve116') or not r['positive']:continue
        for rate in (.01,.05,.10):
            mix.append(dict(lang=l,panel=k,method=m,**inbox(r,r if r['spam'] else idx[l,'ots',m],rate)))
    write('review121-inbox.csv',mix)
if __name__=='__main__':report()
