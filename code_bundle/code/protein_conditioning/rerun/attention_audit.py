"""CPU analysis on captured measured pairs; rank agreement, top-decile discrimination.
Restrict to fresh scores for the main comparison; stale rows reported separately.
"""
import argparse
import numpy as np
from .common import OUT,read,write

def ranks(x):
    x=np.asarray(x); order=np.argsort(x,kind='stable'); r=np.empty(len(x),float)
    _,start,count=np.unique(x[order],return_index=True,return_counts=True)
    for i,n in zip(start,count): r[order[i:i+n]]=i+(n-1)/2
    return r

def metric(x,y):
    if len(x)<3: return None
    rx,ry=ranks(x),ranks(y)
    if np.std(rx)==0 or np.std(ry)==0: rho=None
    else: rho=float(np.corrcoef(rx,ry)[0,1])
    high=y>=np.quantile(y,.9); n=int(high.sum()); m=len(y)-n
    auc=float((rx[high].sum()-n*(n-1)/2)/(n*m)) if n and m else None
    return dict(n=len(x),spearman=rho,auc_top_decile=auc)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--panel',choices=['pilot','final'],default='pilot'); a=p.parse_args(); folder=OUT/a.panel; meta=read(folder/'capture.json'); rows=[]
    for rec in meta['states']:
        with np.load(folder/'states'/(rec['state']+'.npz')) as s:
            i,j=np.where(s['known']); tv=s['dep'][i,j]; attention=s['attention'][i,j]
            # On stale states this compares fresh attention to cached TV, not current TV.
            # At refresh, all pairs measured at same state. Keep directed TV and symmetric attention.
            for label,sel in [('all',np.ones(len(i),bool)),('target_family_given',s['fam'][0,j]<int(s['fam'].max())),('target_family_unknown',s['fam'][0,j]==int(s['fam'].max()))]:
                # use stored explicit family mask (if present); max(fam) may be misleading
                if label!='all' and 'family_given' in s: sel=s['family_given'][j] if label=='target_family_given' else ~s['family_given'][j]
                rows.append(dict(**rec,stratum=label,attention=metric(attention[sel],tv[sel]),sequence_distance=metric(-np.abs(i-j)[sel],tv[sel])))
    summary=[]
    for age in sorted({r['age'] for r in rows}):
        for label in ('all','target_family_given','target_family_unknown'):
            for signal in ('attention','sequence_distance'):
                for key in ('spearman','auc_top_decile'):
                    by={}
                    for r in rows:
                        m=r[signal]
                        if r['age']==age and r['stratum']==label and m and m[key] is not None: by.setdefault(r['reference_id'],[]).append(m[key])
                    summary.append(dict(age=age,stratum=label,signal=signal,metric=key,n_refs=len(by),mean=float(np.mean([np.mean(v) for v in by.values()])) if by else None,per_reference={k:float(np.mean(v)) for k,v in by.items()}))
    write(folder/'attention_audit.json',dict(rows=rows,summary=summary,note='Fresh states are primary; measured pairs only. TV is directional argmax-probe sensitivity, attention symmetrized. High sensitivity = within-state top decile, ties retained. Stale comparison is descriptive.')); print(folder/'attention_audit.json')
if __name__=='__main__': main()
