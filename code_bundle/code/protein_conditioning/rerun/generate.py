"""Small production reruns with explicit arms, separate immutable output files."""
import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch
from .common import OUT, read, write, refs, pattern
from protein_conditioning import paths
from protein_conditioning.alphabet import AA20
from protein_conditioning.sampling.conditioned_sampler import sample_conditioned, family_compliance, exact_compliance

class DPLMAdapter(torch.nn.Module):
    """Official DPLM logits in our AA20 order, with output-only family projection.
    Uses the same absorbing sampler as MDM, NOT DPLM's native remasking policy.
    No family input is passed to DPLM.
    """
    def __init__(self, backbone, lut):
        super().__init__(); self.backbone=backbone; t=backbone.tokenizer
        aa=[int(t.convert_tokens_to_ids(x)) for x in AA20]
        special=[int(backbone.mask_id),int(backbone.bos_id),int(backbone.eos_id)]
        if len(set(aa+special))!=23 or any(t.convert_ids_to_tokens(i)!=x for x,i in zip(AA20,aa)):
            raise ValueError('DPLM vocabulary mapping failed')
        self.register_buffer('aa_ids',torch.tensor(aa,dtype=torch.long)); self.register_buffer('input_lut',torch.tensor(aa+[special[0]],dtype=torch.long))
        self.register_buffer('fam_lut',torch.as_tensor(lut,dtype=torch.long)); self.n_fam=int(max(lut))+1; self.bos,self.eos=special[1:]
    def forward(self,ids,fam,bind=True):
        body=self.input_lut[ids]; B=ids.shape[0]
        x=torch.cat([body.new_full((B,1),self.bos),body,body.new_full((B,1),self.eos)],1)
        logits=self.backbone(input_ids=x)[:,1:-1].index_select(-1,self.aa_ids)
        if bind:
            allow=(fam[...,None]==self.n_fam)|(fam[...,None]==self.fam_lut)
            logits=logits.masked_fill(~allow,-torch.inf)
        return logits,None

def load_dplm(name,lut,device):
    from byprot.models.dplm import DiffusionProteinLanguageModel
    b=DiffusionProteinLanguageModel.from_pretrained(name).eval()
    return DPLMAdapter(b,lut).eval().to(device)

@torch.no_grad()
def native_dplm(model, length, seed, steps, device):
    """Official DPLM remasking API, unconditional only. Count actual backbone calls.
    This is a matched-iteration comparison, not the published 500-step benchmark.
    """
    torch.manual_seed(seed)
    b=model.backbone
    x=torch.full((1,length+2),int(b.mask_id),dtype=torch.long,device=device)
    x[:,0]=model.bos; x[:,-1]=model.eos
    calls=[]
    hook=b.register_forward_hook(lambda *args: calls.append(1))
    # DPLM generate may call .forward directly, bypassing module hooks. Do
    # not report hook counts as NFE unless the implementation guarantees it.
    from protein_conditioning.sampling.compute_budget import now
    t=now()
    try:
        out=b.generate(input_tokens=x,tokenizer=b.tokenizer,max_iter=steps,
                       sampling_strategy='gumbel_argmax',partial_masks=x.ne(b.mask_id))
    finally: hook.remove()
    seconds=now()-t
    if not isinstance(out,torch.Tensor) or out.shape!=x.shape:
        raise ValueError('unexpected DPLM generate return; check installed upstream version')
    if int(out[0,0])!=model.bos or int(out[0,-1])!=model.eos: raise ValueError('native DPLM boundary tokens changed')
    reverse={int(i):aa for i,aa in zip(model.aa_ids.tolist(),AA20)}
    try: seq=''.join(reverse[int(t)] for t in out[0,1:-1].tolist())
    except KeyError as e: raise ValueError('native DPLM emitted noncanonical amino acid') from e
    return dict(sequence=seq,log=[],budget=dict(total_nfe=None,model_calls=None,observed_module_hook_calls=len(calls),requested_iterations=steps,seconds_total=seconds),summary=dict(rule='dplm_native',steps_requested=steps))


def save_trace(dest, records):
    dest=Path(dest); dest.parent.mkdir(parents=True,exist_ok=True)
    data={f'{r["kind"]}_{r["step"]:03d}_{k}':v for r in records for k,v in r.items() if k not in ('kind','step')}
    tmp=dest.with_suffix('.tmp.npz'); np.savez_compressed(tmp,**data); tmp.replace(dest)


def resolve_tau(a, model_id):
    if not {'true','coverage','shuffled','family_hidden'}.intersection(a.arms): return
    if a.exploratory:
        if a.tau is None or not 0<a.tau<=1.01: raise ValueError('exploratory dependency runs need explicit tau')
        return
    frozen=read(OUT/'pilot'/'frozen_tau.json')
    if frozen['status']!='accepted': raise ValueError('pilot rejected; use explicit --exploratory for follow-up only')
    t=frozen['selected']['tau']; meta=frozen['capture']
    if a.model!='mdm' or meta['checkpoint_sha']!=model_id or a.probes!=meta['probes'] or a.refresh!=meta['refresh'] or a.steps!=100 or a.fractions!=[25]:
        raise ValueError('frozen pilot applies only to MDM, 25%, original 100-step schedule and captured probes/refresh')
    if a.tau is not None and a.tau!=t: raise ValueError('explicit tau differs from frozen pilot')
    a.tau=t

def main():
    p=argparse.ArgumentParser(); p.add_argument('--model',choices=['mdm','dplm','esm'],required=True); p.add_argument('--ckpt',default='ckpt/clustered_cath/dms6.pt'); p.add_argument('--dplm',default='airkingbd/dplm_150m'); p.add_argument('--device',default='cuda'); p.add_argument('--panel',choices=['pilot','final'],default='final'); p.add_argument('--fractions',nargs='+',type=int,default=[0,25,70,100]); p.add_argument('--arms',nargs='+',choices=['confidence','exact','pattern_shuffle','true','coverage','shuffled','family_hidden','matched','native'],default=['confidence']); p.add_argument('--seeds',nargs='+',type=int,default=[0,1]); p.add_argument('--tau',type=float); p.add_argument('--probes',type=int,default=10); p.add_argument('--refresh',default='fixed10'); p.add_argument('--steps',type=int,default=100); p.add_argument('--matched-steps',type=int); p.add_argument('--limit',type=int); p.add_argument('--exploratory',action='store_true'); p.add_argument('--trace-seeds',nargs='*',type=int,default=[0]); a=p.parse_args()
    if any(x<0 or x>100 for x in a.fractions): p.error('fractions must be in [0,100]')
    dep_arms={'true','coverage','shuffled','family_hidden'}
    if 'native' in a.arms and (a.model!='dplm' or a.fractions!=[0]): p.error('native DPLM arm is unconditional only')
    if 'matched' in a.arms and not a.matched_steps: p.error('provide --matched-steps from actual measured probe NFE')
    if a.model=='dplm' and 'family_hidden' in a.arms: p.error('DPLM has no learned family channel')
    masks=read(paths.PILOT_MASKS if a.panel=='pilot' else paths.MASKS); lut=np.array(masks['fam_lut']); panel=refs(a.panel=='pilot')[:a.limit]
    if a.model in ('mdm','esm'):
        from protein_conditioning.experiments.generate_sequences import load_arm,check_family_table,checkpoint_digest
        model,ck=load_arm(a.ckpt,a.device); check_family_table(ck,masks); model_id=checkpoint_digest(a.ckpt)
    else: model=load_dplm(a.dplm,lut,a.device); model_id=a.dplm
    resolve_tau(a,model_id)
    folder=OUT/a.panel/'generated'; folder.mkdir(parents=True,exist_ok=True)
    for f in a.fractions:
        for arm in a.arms:
            if arm=='exact' and f==0: continue
            if arm=='pattern_shuffle' and f!=100: continue
            tag=f'{a.model}_f{f}_{arm}' + (f'_tau{a.tau:.12g}_p{a.probes}_{a.refresh}' if arm in dep_arms else '')
            dest=folder/(tag+'.json')
            config=dict(protocol='v3',exploratory=a.exploratory,trace_seeds=a.trace_seeds,reference_mask_sha=hashlib.sha256(Path(paths.PILOT_MASKS if a.panel=='pilot' else paths.MASKS).read_bytes()).hexdigest(),model=a.model,model_id=model_id,fraction=f,arm=arm,panel=a.panel,seeds=a.seeds,steps=a.steps,matched_steps=a.matched_steps,tau=a.tau,probes=a.probes,refresh=a.refresh,reference_ids=[r['reference_id'] for r in panel])
            old=read(dest) if dest.exists() else {'config':config,'cells':[],'complete':False}
            if old['config']!=config: raise ValueError(f'configuration differs at {dest}; archive old output first')
            done={(c['reference_id'],c['seed']) for c in old['cells']}
            for ref in panel:
                fam,giv,aa=pattern(ref,masks,f)
                if arm=='pattern_shuffle':
                    # Fixed per-reference pattern, not seed-specific. Composition retained.
                    seed=int.from_bytes(hashlib.sha256(ref['reference_id'].encode()).digest()[:8],'little'); fam=np.random.default_rng(seed).permutation(fam)
                for seed in a.seeds:
                    if (ref['reference_id'],seed) in done: continue
                    kw=dict(steps=a.steps,seed=seed,device=a.device)
                    if arm in dep_arms: kw.update(rule='low_dep',probes=a.probes,refresh=a.refresh,tau=a.tau,dependency_control='true' if arm=='family_hidden' else arm,hide_family=arm=='family_hidden')
                    if arm=='matched': kw['steps']=min(a.matched_steps,len(fam))
                    if arm=='exact': kw.update(aa_pattern=aa,exact_given=giv)
                    trace_records=[]
                    if arm=='native':
                        result=native_dplm(model,len(fam),seed,a.steps,a.device)
                    else:
                        if seed in a.trace_seeds: kw['trace']=trace_records.append
                        result=sample_conditioned(model,fam,giv,**kw)
                    if len(result['sequence'])!=len(fam) or any(x not in AA20 for x in result['sequence']): raise ValueError('invalid sequence')
                    trace_path=None
                    if trace_records:
                        trace_path=folder.parent/'traces'/tag/f'{ref["reference_id"]}_seed{seed}.npz'
                        save_trace(trace_path,trace_records)
                        trace_path=str(trace_path.relative_to(OUT))
                    compliance=exact_compliance(result['sequence'],aa,giv) if arm=='exact' else family_compliance(result['sequence'],fam,giv,lut)
                    if compliance is not None and compliance!=1.: raise RuntimeError('constraint violation')
                    old['cells'].append(dict(reference_id=ref['reference_id'],domain_id=ref['domain_id'],seed=seed,conditioned_positions=np.flatnonzero(giv).tolist(),supplied_family_labels=fam[giv].tolist(),constraint_satisfaction=compliance,trace_file=trace_path,**result)); write(dest,old)
            old['complete']=True; write(dest,old); print(tag,len(old['cells']),flush=True)
if __name__=='__main__': main()
