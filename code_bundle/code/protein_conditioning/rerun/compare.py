"""CPU tables for new results and original matched conditions. No ESMFold needed."""
import argparse
import numpy as np
from .common import OUT,ROOT,read,write,refs

def aggregate(rows):
    by={}
    for r in rows: by.setdefault(r['reference_id'],[]).append(r)
    if not by: return None
    def avg(fn): return float(np.mean([np.mean([fn(r) for r in rr]) for rr in by.values()]))
    return {'n_references':len(by),'n_structures':len(rows),'mean_reference_tm':avg(lambda r:r['reference_tm']),'recovery_rate':avg(lambda r:r['reference_tm']>=.5),'mean_plddt':avg(lambda r:r['plddt'])}

def paired(a,b,metric,ids=None,seed=1729):
    """Pair exact reference/seed cells; bootstrap independent references, not seeds."""
    def index(rows):
        out={}
        for r in rows:
            k=(r['reference_id'],r['seed'])
            if k in out: raise ValueError('duplicate cell '+str(k))
            v=(float(r['reference_tm']>=.5) if metric=='recovery' else r.get(metric))
            if v is not None and np.isfinite(v) and (ids is None or k[0] in ids): out[k]=float(v)
        return out
    x,y=index(a),index(b); keys=sorted(x.keys()&y.keys()); by={}
    for k in keys: by.setdefault(k[0],[]).append(x[k]-y[k])
    if not by: return None
    d=np.array([np.mean(v) for v in by.values()]); rng=np.random.default_rng(seed)
    ci=np.quantile(d[rng.integers(len(d),size=(10000,len(d)))].mean(1),[.025,.975]).tolist() if len(d)>1 else None
    return dict(delta_a_minus_b=float(d.mean()),ci95=ci,n_refs=len(by),n_pairs=len(keys),only_a=len(x.keys()-y.keys()),only_b=len(y.keys()-x.keys()),per_reference={k:float(np.mean(v)) for k,v in by.items()},paired_keys=[list(k) for k in keys])

def sequence_table(folder,panel):
    from itertools import combinations
    rd={r['reference_id']:r['sequence'] for r in refs(panel=='pilot')}
    result={}
    for file in sorted((folder/'generated').glob('*.json')):
        g=read(file); by={}
        for c in g.get('cells',[]): by.setdefault(c['reference_id'],[]).append(c)
        rows=[]
        for rid,cs in by.items():
            native=np.array(list(rd[rid])); arr=[np.array(list(c['sequence'])) for c in cs]
            if any(x.shape!=native.shape for x in arr): raise ValueError('wrong sequence length')
            pos=cs[0]['conditioned_positions']; mask=np.zeros(len(native),bool); mask[pos]=True
            if any(c['conditioned_positions']!=pos for c in cs): raise ValueError('conditioned positions changed across seeds')
            def ident(sel): return float(np.mean([(x[sel]==native[sel]).mean() for x in arr])) if sel.any() else None
            def div(sel): return float(np.mean([(x[sel]!=y[sel]).mean() for x,y in combinations(arr,2)])) if len(arr)>1 and sel.any() else None
            all_pos=np.ones(len(native),bool)
            nfe=[c['budget'].get('total_nfe') for c in cs]; nfe=[v for v in nfe if v is not None]
            rows.append(dict(reference_id=rid,n_seeds=len(cs),seeds=[c['seed'] for c in cs],identity=ident(all_pos),identity_conditioned=ident(mask),identity_unconditioned=ident(~mask),diversity=div(all_pos),diversity_conditioned=div(mask),diversity_unconditioned=div(~mask),mean_nfe=float(np.mean(nfe)) if nfe else None,mean_seconds=float(np.mean([c['budget']['seconds_total'] for c in cs])),constraint_satisfaction=[c['constraint_satisfaction'] for c in cs]))
        result[file.stem]=dict(complete=g.get('complete',False),config=g['config'],per_reference=rows)
    write(folder/'sequence_summary.json',result)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--panel',choices=['pilot','final'],default='final'); a=p.parse_args(); folder=OUT/a.panel
    nat=read(folder/'native.json') if (folder/'native.json').exists() else []; good={r['reference_id'] for r in nat if r['kind']=='native' and r['reference_tm']>=.5}; complete={r['reference_id'] for r in refs(a.panel=='pilot') if not r.get('truncated')}; table={}; records={}
    def add(name,rows):
        records[name]=rows
        table[name]={'all':aggregate(rows),'complete_domains':aggregate([r for r in rows if r['reference_id'] in complete]),'native_evaluable':aggregate([r for r in rows if r['reference_id'] in good]),'native_evaluable_complete':aggregate([r for r in rows if r['reference_id'] in good&complete])}
    if a.panel=='final':
        root=ROOT/'results'
        for f in sorted((root/'reference_tm').glob('experiment*.json')):
            fold=root/'folded'/f.name
            if not fold.exists(): continue
            fm={(x['reference_id'],x['seed']):x for x in read(fold)['cells']}
            rr=[dict(x,plddt=fm[(x['reference_id'],x['seed'])]['plddt']) for x in read(f)['cells'] if (x['reference_id'],x['seed']) in fm]
            rescored=folder/'rescored_original'/f.name
            add('original/'+f.stem,read(rescored) if rescored.exists() else rr)
    for f in sorted((folder/'folded').glob('*.json')): add(f.stem,read(f))
    base='original/experiment1_fraction25_random_block1_family_confidence'
    contrasts=[]
    for name in records:
        if name.startswith('dplm_f'):
            suffix=name[len('dplm_'):]; fraction=suffix.split('_')[0][1:]; arm=suffix.split('_')[1]
            legacy=f'original/experiment1_fraction{fraction}_random_block1_family_confidence'
            if arm=='confidence': contrasts.append((name, 'mdm_'+suffix if 'mdm_'+suffix in records else legacy))
            if name=='dplm_f0_native': contrasts.append((name,'dplm_f0_confidence'))
            if name=='dplm_f100_pattern_shuffle': contrasts.append(('dplm_f100_confidence',name))
            if name=='dplm_f25_exact': contrasts.append(('dplm_f25_confidence',name))
        if name.startswith('mdm_f25_true_tau'):
            contrasts.append((name,base)); contrasts.append((name,'mdm_f25_matched' if 'mdm_f25_matched' in records else 'original/experiment3_fraction25_random_block1_family_confidence_steps200'))
            for arm in ('coverage','shuffled','family_hidden'): contrasts.append((name,name.replace('_true_tau','_'+arm+'_tau')))
    paired_rows=[]
    for a_name,b_name in contrasts:
        if a_name not in records or b_name not in records: continue
        for label,subset in [('all',None),('complete',complete),('native_evaluable',good),('complete_native_evaluable',good&complete)]:
            for metric in ('reference_tm','plddt','recovery','permuted_tm'):
                if metric=='permuted_tm' and any(n.startswith('original/') and not (folder/'rescored_original'/(n.split('/',1)[1]+'.json')).exists() for n in (a_name,b_name)): continue
                v=paired(records[a_name],records[b_name],metric,subset)
                if v: paired_rows.append(dict(a=a_name,b=b_name,subset=label,metric=metric,**v))
    write(folder/'paired_comparisons.json',dict(contrasts=paired_rows,note='Paired reference/seed intersection; reference-level bootstrap, descriptive, not multiplicity-adjusted. Missing cells explicitly counted.'))
    write(folder/'comparison.json',{'native_evaluable_ids':sorted(good),'complete_domain_ids':sorted(complete),'note':'Reference-level means; original rows are legacy scoring results. Compare identical reference and seed subsets, not arbitrary rows. Native evaluability is a sensitivity analysis, not proof of physical foldability.','conditions':table})
    sequence_table(folder,a.panel)
    traj={f.stem:read(f) for f in (folder/'trajectory').glob('*.json')}
    contrasts=[]
    for name,data in traj.items():
        if not name.startswith('mdm_f25_true_tau') or not data.get('complete'): continue
        for b in ['original_confidence']+[name.replace('_true_tau','_'+arm+'_tau') for arm in ('coverage','shuffled','family_hidden')]:
            if b not in traj or not traj[b].get('complete'): continue
            if data['config']['steps']!=traj[b]['config']['steps'] or data['config']['checkpoint_sha']!=traj[b]['config']['checkpoint_sha']: raise ValueError('trajectory replay settings differ')
            v=paired(data['cells'],traj[b]['cells'],'mean_factorization_error')
            if v: contrasts.append(dict(a=name,b=b,**v))
    write(folder/'trajectory_comparisons.json',dict(contrasts=contrasts,note='Same selected step indices; multi-residue groups only. Different full trajectories may encounter different states.'))
    print(folder/'comparison.json')
if __name__=='__main__': main()
