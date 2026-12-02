"""Fold native controls and new generated arms with one ESMFold instance.
Strict coordinate validation; writes raw predictions and independent TM scores.
"""
import argparse
import hashlib
from pathlib import Path
import numpy as np
from .common import ROOT,OUT,read,write,refs
from protein_conditioning import paths
from protein_conditioning.evaluation.reference_tm import read_pdb_ca
from protein_conditioning.preparation.fetch_structures import domain_ids

def validated_ref(ref,structures,full_seq=None):
    file=Path(structures)/(ref['domain_id']+'.pdb')
    if not file.exists(): raise FileNotFoundError(file)
    ca,seq=read_pdb_ca(file)
    if full_seq is None:
        m=np.array(ref['residue_mapping']); expected=ref['sequence']
        if len(m)!=len(expected) or (m<0).any() or (m>=len(ca)).any() or len(set(m))!=len(m): raise ValueError(f'invalid mapping {file}')
        if ''.join(seq[i] for i in m)!=expected: raise ValueError(f'sequence mismatch {file}')
        return ca[m],expected
    offset=seq.find(full_seq)
    if offset<0 or seq.find(full_seq,offset+1)>=0: raise ValueError(f'full domain not exactly mapped: {file}')
    return ca[offset:offset+len(full_seq)],full_seq

def align(pred,seq,target,tseq):
    from tmtools import tm_align
    if len(pred)!=len(seq) or len(target)!=len(tseq) or not np.isfinite(pred).all() or not np.isfinite(target).all(): raise ValueError('invalid coordinates')
    r=tm_align(np.asarray(pred,dtype=np.float64),np.asarray(target,dtype=np.float64),seq,tseq)
    return float(r.tm_norm_chain2)

def target_digest(target):
    ca,seq=target
    return hashlib.sha256(np.asarray(ca,dtype='<f8').tobytes()+seq.encode()).hexdigest()

def run_panel(a,scorer,panel_name):
    panel=refs(panel_name=='pilot'); rd={r['reference_id']:r for r in panel}; validated={k:validated_ref(r,a.structures) for k,r in rd.items()}
    folder=OUT/panel_name; native_path=folder/'native.json'
    def fold_jobs(jobs,dest):
        # Save each completed batch, including coordinates, so a time limit need not lose earlier results.
        rows=read(dest) if dest.exists() else []; seen={x['key']:x for x in rows}
        jobs=[j for j in jobs if j['key'] not in seen or seen[j['key']]['sequence']!=j['sequence'] or seen[j['key']].get('target_sha')!=target_digest(j['target']) or seen[j['key']].get('fold_model')!='facebook/esmfold_v1']
        for s in range(0,len(jobs),a.batch):
            chunk=jobs[s:s+a.batch]; pred=scorer.fold([x['sequence'] for x in chunk],batch_size=a.batch)
            for i,j in enumerate(chunk):
                ca,tseq=j['target']; sq=j['sequence']; tm=align(pred['ca'][i],sq,ca,tseq)
                rid=j['reference_id']; other=None
                if j.get('kind')=='generated':
                    ids=sorted(rd); other=ids[(ids.index(rid)+1)%len(ids)] if len(ids)>1 else None
                perm=align(pred['ca'][i],sq,*validated[other]) if other else None
                key=j['key']; row={k:v for k,v in j.items() if k!='target'}; row.update(plddt=float(pred['plddt'][i]),reference_tm=tm,permuted_reference_id=other,permuted_tm=perm,ca=np.asarray(pred['ca'][i]).tolist(),target_sha=target_digest(j['target']),fold_model='facebook/esmfold_v1')
                for raw in ('plddt_res','cb','o_atom','atom14','atom14_exists'):
                    if raw in pred: row[raw]=np.asarray(pred[raw][i]).tolist()
                for metric in ('ptm','pae','foldable'):
                    value=float(pred[metric][i]); row[metric]=value if np.isfinite(value) else None
                if j.get('kind')=='native_full_domain':
                    short_ca,short_seq=validated[rid]
                    row['tm_on_original_region']=align(pred['ca'][i][:len(short_seq)],sq[:len(short_seq)],short_ca,short_seq)
                rows=[r for r in rows if r['key']!=key]+[row]
            write(dest,rows); print(dest.name,len(rows),flush=True)
    if a.native:
        jobs=[dict(key=k,reference_id=k,kind='native',sequence=r['sequence'],target=validated[k]) for k,r in rd.items()]
        ids,pf=domain_ids(str(ROOT/'data/clustered_cath/devcand_ids.txt'),str(ROOT/'data/clustered_cath/heldout_patterns.json'))
        for k,r in rd.items():
            if not r.get('truncated'): continue
            candidates=[s for d,s in zip(ids,pf['seqs']) if d==r['domain_id'] and s.startswith(r['sequence'])]
            if len(candidates)!=1: print('skip ambiguous full domain',k); continue
            try: target=validated_ref(r,a.structures,candidates[0])
            except ValueError as e: print('skip full domain:',e); continue
            jobs.append(dict(key=k+'_full',reference_id=k,kind='native_full_domain',sequence=candidates[0],target=target))
        fold_jobs(jobs,native_path)
        rows=read(native_path); print('Native evaluability (TM >= .5; report original panel too):',[(r['reference_id'],round(r['reference_tm'],3),r['reference_tm']>=.5) for r in rows if r['kind']=='native'])
    if a.rescore_original and panel_name=='final':
        rescore_original(validated,folder)
    if a.generated:
        for file in sorted((folder/'generated').glob('*.json')):
            if a.conditions and file.stem not in a.conditions: continue
            g=read(file)
            # Fold completed individual cells even if generation was interrupted.
            if not g.get('cells'): continue
            jobs=[dict(key=f'{c["reference_id"]}|{c["seed"]}',reference_id=c['reference_id'],seed=c['seed'],kind='generated',sequence=c['sequence'],target=validated[c['reference_id']]) for c in g['cells'] if not a.seeds or c['seed'] in a.seeds]
            fold_jobs(jobs,folder/'folded'/(file.stem+'.json'))
def rescore_original(validated,folder):
    """CPU: identical full-length TM-align convention for old and new outputs."""
    ids=sorted(validated)
    # paths.GENERATED/FOLDED, not ROOT/'results', so that PFC_RESULTS can point
    # this at a second backbone's panel. Both panels are then rescored by the
    # SAME TM-align convention, which is the only reason their TM-scores may be
    # drawn on one axis. Give the second panel its own RERUN_OUT, or its
    # rescored files collide with the first panel's by condition id.
    for file in sorted(Path(paths.GENERATED).glob('experiment*.json')):
        folded=Path(paths.FOLDED)/file.name; coord=folded.with_name(folded.stem+'_ca.npz')
        if not folded.exists() or not coord.exists(): continue
        g=read(file); f=read(folded)
        if f.get('source_fingerprint')!=g.get('fingerprint'): raise ValueError(f'legacy fingerprint mismatch {file.name}')
        index={(r['reference_id'],r['seed']):r for r in f['cells']}; rows=[]
        with np.load(coord) as ca:
            for c in g['cells']:
                rid=c['reference_id']; seed=c['seed']; key=f'{rid}|{seed}'
                if key not in ca or (rid,seed) not in index or rid not in validated: continue
                r=index[rid,seed]; seq=c['sequence']; other=ids[(ids.index(rid)+1)%len(ids)]
                rows.append(dict(reference_id=rid,seed=seed,sequence=seq,plddt=r['plddt'],reference_tm=align(ca[key],seq,*validated[rid]),permuted_reference_id=other,permuted_tm=align(ca[key],seq,*validated[other])))
        write(folder/'rescored_original'/file.name,rows)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--native',action='store_true'); p.add_argument('--generated',action='store_true'); p.add_argument('--rescore-original',action='store_true'); p.add_argument('--panel',choices=['pilot','final','both'],default='final'); p.add_argument('--structures',default=paths.STRUCTURES); p.add_argument('--batch',type=int,default=4); p.add_argument('--conditions',nargs='*'); p.add_argument('--seeds',nargs='+',type=int); a=p.parse_args()
    if not(a.native or a.generated or a.rescore_original): p.error('choose --native, --generated or --rescore-original')
    if a.batch<1: p.error('positive batch required')
    scorer=None
    if a.native or a.generated:
        from protein_conditioning.metrics import ESMFoldScorer
        scorer=ESMFoldScorer()
    for panel in (['final','pilot'] if a.panel=='both' else [a.panel]): run_panel(a,scorer,panel)
if __name__=='__main__': main()
