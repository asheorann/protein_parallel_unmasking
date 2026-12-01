"""Read saved outputs, no checkpoint or GPU needed."""
import numpy as np
from .common import ROOT, OUT, read, write, refs

def main():
    d=ROOT/'results'; out={}; gen={}
    for p in sorted((d/'generated').glob('*.json')):
        g=read(p); gen[p.stem]=g
        v=[s['margin_vs_sensitivity']['mean_sensitivity'] for c in g['cells'] for s in c['log'] if s.get('margin_vs_sensitivity',{}).get('mean_sensitivity') is not None]
        if v:
            out[p.stem]={'n_step_summaries':len(v),'mean_sensitivity_quantiles':dict(zip(['min','median','p90','p99','max'],np.quantile(v,[0,.5,.9,.99,1]).tolist())), 'mean_firing':float(np.mean([c['summary']['firing_fraction'] for c in g['cells']]))}
    prefix='experiment3_fraction25_random_block1_family_'
    a=gen[prefix+'probe10']; b=gen[prefix+'probe10_family_hidden']; lookup={(c['reference_id'],c['seed']):c for c in b['cells']}
    eq=[]
    for c in a['cells']:
        z=lookup[(c['reference_id'],c['seed'])]; eq.append([c['sequence']==z['sequence'], [(s['selected'],s['tokens']) for s in c['log']]==[(s['selected'],s['tokens']) for s in z['log']]])
    comparisons={}
    for name in ['experiment1_fraction25_random_block1_family_confidence']+[prefix+x for x in ['probe5','probe10','probe10_family_hidden','confidence_steps150','confidence_steps200','attention_dapd']]:
        g=gen[name]; r=read(d/'reference_tm'/f'{name}.json'); f=read(d/'folded'/f'{name}.json'); e=d/'factorization'/f'{name}.json'
        comparisons[name]={'nfe':float(np.mean([c['budget']['total_nfe'] for c in g['cells']])), 'plddt':float(np.mean([c['plddt'] for c in f['cells']])), 'tm':float(np.mean([c['reference_tm'] for c in r['cells']])), 'factorization_error':read(e)['mean_factorization_error'] if e.exists() else None}
    native=[]; full=read(d/'reference_tm'/'experiment1_fraction100_random_block1_family_confidence.json')['cells']
    for r in refs():
        v=[c['reference_tm'] for c in full if c['reference_id']==r['reference_id']]; native.append({'reference_id':r['reference_id'],'domain_id':r['domain_id'],'length':r['length'],'truncated':r.get('truncated'),'full_conditioning_tm':v})
    write(OUT/'cpu_audit.json',{'sensitivity_summary':out,'matched_budget':comparisons,'ablation_identical':{'n':len(eq),'sequences':sum(x[0] for x in eq),'trajectories':sum(x[1] for x in eq)},'reference_panel':native,'limitation':'No full dependency matrices or per-position rankings in original logs; new inference needed for exact counterfactuals.'})
    print(OUT/'cpu_audit.json')
if __name__=='__main__': main()
