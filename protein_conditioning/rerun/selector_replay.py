"""Shared-state tau sweep. Capture once; select and summarize repeatedly on CPU.
Independent leave-one-out TV scores use actual sampled proposal tokens, not
argmax probes. They are a sensitivity surrogate, NOT total correlation.
"""
import argparse
import numpy as np
from .common import ROOT, OUT, MASK25, read, write
from protein_conditioning.sampling.position_selectors import confidence_topk, greedy_low_dependency

def control_matrix(dep, known, mode, seed=0):
    if mode == 'true': return dep
    out=dep.copy()
    if mode == 'coverage': out[known]=0
    elif mode == 'shuffled':
        # Shuffle within each probed row: preserve row coverage and distribution.
        rng=np.random.default_rng(seed)
        for i in range(len(out)):
            out[i,known[i]]=rng.permutation(out[i,known[i]])
    else: raise ValueError(mode)
    return out

def choose(conf,dep,known,avail,k,tau):
    # Same rule as production, with explicit veto accounting.
    sel, info=greedy_low_dependency(conf,dep,known,avail,k,tau=tau)
    order=np.argsort(-np.where(avail,conf,-np.inf),kind='stable'); chosen=[int(order[0])]; unknown=high=0
    while len(chosen)<min(k,int(avail.sum())):
        pick=None
        for i in order:
            if not avail[i] or i in chosen: continue
            vals=[]; ok=True
            for j in chosen:
                v=[dep[x,y] for x,y in [(i,j),(j,i)] if known[x,y]]
                if not v: ok=False; break
                vals.append(max(v))
            if not ok: unknown+=1
            elif max(vals)>=tau: high+=1
            else: pick=int(i); break
        if pick is None: break
        chosen.append(pick)
    return sel,dict(info,unknown_veto=unknown,numeric_veto=high)

def candidates(s, taus):
    conf,dep,known,avail,k=(s[x] for x in ('conf','dep','known','avail','k')); k=int(k)
    base=confidence_topk(conf,avail,k)
    yield 'confidence',None,base,{}
    for tau in taus:
        for mode in ('true','coverage','shuffled'):
            matrices=s['shuffled_deps'] if mode=='shuffled' else [control_matrix(dep,known,mode)]
            for rep,d in enumerate(matrices):
                sel,info=choose(conf,d,known,avail,k,tau)
                yield mode,float(tau),sel,dict(info,shuffle_rep=rep if mode=='shuffled' else None)

def capture(a):
    import torch
    from protein_conditioning.experiments.generate_sequences import load_arm,check_family_table,checkpoint_digest
    from protein_conditioning.model import ID_MASK
    from protein_conditioning.samplers_reference import _cat64
    from protein_conditioning.sampling.dependency_probes import probe_dependency
    from protein_conditioning.sampling.dependency_cache import Cache
    from protein_conditioning.sampling.dependency_attention import default_attention_layers,dependency_from_attention
    from protein_conditioning import paths
    device=a.device; model,ck=load_arm(a.ckpt,device); masks=read(paths.PILOT_MASKS if a.panel=='pilot' else paths.MASKS); check_family_table(ck,masks)
    prefix='pilot' if a.panel=='pilot' else 'experiment1'
    g=read(ROOT/'results'/'generated'/f'{prefix}_{MASK25}_confidence.json')
    chosen=[c for c in g['cells'] if c['seed'] in a.seeds]
    out=OUT/a.panel/'states'; out.mkdir(parents=True,exist_ok=True)
    if list(out.glob('*.npz')): raise SystemExit(f'{out} already contains captures; move it before recapturing')
    meta=[]
    with torch.no_grad():
        for ci,c in enumerate(chosen):
            rec=masks['masks'][MASK25][c['reference_id']]; L=rec['length']; K=model.n_fam
            ids=torch.full((1,L),ID_MASK,device=device,dtype=torch.long); fam=torch.full_like(ids,K)
            fam[0,rec['selected_positions']]=torch.tensor(rec['supplied_family_labels'],device=device)
            cache=Cache(L)
            family_given=np.zeros(L,bool); family_given[rec["selected_positions"]]=True
            # Fresh at 0,20,40,60,80; stale at +5. Preserve original reveal groups.
            for row in c['log']:
                t=row['step']; avail=(ids[0]==ID_MASK).cpu().numpy(); k=row['k']
                if t in a.steps or t in [x+5 for x in a.steps]:
                    lg,_,attns=model(ids,fam,bind=True,attn_layers=default_attention_layers(len(model.blocks))); attention,attention_known,_=dependency_from_attention(attns,avail); torch.manual_seed(100000*ci+t+1729)
                    tok,conf=_cat64(lg[0],1.,'gumbel'); conf=conf.cpu().numpy()
                    if t in a.steps:
                        pool=confidence_topk(conf,avail,a.probes)
                        dep,known,ex=probe_dependency(model,ids,fam,pool,avail,base_logits=lg)
                        cache.put(dep,known,probed=pool)
                        shuffled_deps=np.stack([control_matrix(dep,known,"shuffled",100000*ci+t+7919+1009*r) for r in range(a.shuffles)])
                        probe_positions=pool.copy(); probe_tokens=np.asarray(ex["probe_tokens"]); refresh_attention=attention.copy()
                    name=f'{c["reference_id"]}_seed{c["seed"]}_step{t:03d}'
                    np.savez_compressed(out/f'{name}.npz',ids=ids.cpu().numpy(),fam=fam.cpu().numpy(),conf=conf,tokens=tok.cpu().numpy(),probs=torch.softmax(lg[0].double(),-1).cpu().numpy(),dep=cache.dep,shuffled_deps=shuffled_deps,attention=attention,attention_known=attention_known,refresh_attention=refresh_attention,family_given=family_given,probe_positions=probe_positions,probe_tokens=probe_tokens,known=cache.known,avail=avail,k=k,shuffle_seed=100000*ci+t+7919,age=0 if t in a.steps else 5)
                    meta.append({'state':name,'reference_id':c['reference_id'],'seed':c['seed'],'step':t,'k':k,'age':0 if t in a.steps else 5})
                pos=row['selected']; tk=torch.tensor(row['tokens'],device=device); ids[0,pos]=tk; fam[0,pos]=torch.where(fam[0,pos]==K,model.fam_lut[tk],fam[0,pos]); cache.drop(pos)
    write(out.parent/'capture.json',{'checkpoint_sha':checkpoint_digest(a.ckpt),'panel':a.panel,'probes':a.probes,'shuffles':a.shuffles,'refresh':'fixed10','states':meta,'note':'Confidence trajectory states from original results; fresh shared proposals, not exact historical Gumbel rankings. Cache age 0 or 5 on a common trajectory.'})

def select(a):
    folder=OUT/a.panel; files=sorted((folder/'states').glob('*.npz'))
    if not files: raise SystemExit('run capture first')
    meta=read(folder/'capture.json')
    if {p.stem for p in files}!={r['state'] for r in meta['states']}: raise SystemExit('incomplete capture')
    if a.panel=='pilot':
        vals=[]
        for p in files:
            with np.load(p) as s:
                if int(s['age'])==0: vals.extend(s['dep'][s['known']].tolist())
        if not vals: raise SystemExit('no measured pairs')
        quant=dict(zip(['p50','p75','p90','p95','p99','max'],np.quantile(vals,[.5,.75,.9,.95,.99,1]).tolist()))
        taus=sorted(set([max(1e-9,quant[x]) for x in ['p50','p75','p90','p95']]+[.30,1.01]))
        write(folder/'thresholds.json',{'quantiles':quant,'taus':taus,'n_measured_pairs':len(vals)})
    else:
        frozen=read(OUT/'pilot'/'frozen_tau.json')
        if frozen['status']!='accepted': raise SystemExit('no accepted pilot for final shared-state test')
        if frozen['capture']['checkpoint_sha']!=meta['checkpoint_sha'] or frozen['capture']['probes']!=meta['probes']: raise ValueError('final capture differs from frozen pilot')
        taus=[frozen['selected']['tau']]
    if a.panel=='pilot' and (folder/'frozen_tau.json').exists(): (folder/'frozen_tau.json').unlink()
    rows=[]
    for p in files:
        with np.load(p) as s:
            base=confidence_topk(s['conf'],s['avail'],int(s['k'])); probs=s['probs']; tok=s['tokens']
            for mode,tau,sel,info in candidates(s,taus):
                rows.append(dict(state=p.stem,mode=mode,tau=tau,selected=sel.tolist(),changed=not np.array_equal(sel,base),mean_committed_prob=float(probs[sel,tok[sel]].mean()),**info))
    for old in ('scored.json','summary.json'):
        if (folder/old).exists(): (folder/old).unlink()
    write(folder/'selections.json',rows)

def score(a):
    import torch
    import hashlib
    from protein_conditioning.experiments.generate_sequences import load_arm,checkpoint_digest
    folder=OUT/a.panel; meta=read(folder/'capture.json'); assert meta['checkpoint_sha']==checkpoint_digest(a.ckpt),'wrong checkpoint for replay'
    model,_=load_arm(a.ckpt,a.device); rows=read(folder/'selections.json'); by={}
    if a.panel=='pilot':
        for name in ('frozen_tau.json','summary.json','scored.json'):
            if (folder/name).exists(): (folder/name).unlink()
    for r in rows: by.setdefault(r['state'],[]).append(r)
    if set(by)!={r['state'] for r in meta['states']}: raise ValueError('incomplete selections')
    # Independent inference may be interrupted. Commit each state's scores.
    # Resume only from identical capture metadata and selection instructions.
    partial_path=folder/'scored_partial.json'
    sig=hashlib.sha256((folder/'capture.json').read_bytes()+(folder/'selections.json').read_bytes()).hexdigest()
    partial=read(partial_path) if partial_path.exists() else {'signature':sig,'states':{}}
    if partial['signature']!=sig: partial={'signature':sig,'states':{}}
    with torch.no_grad():
        for name,rs in by.items():
            if name in partial['states']:
                cached=partial['states'][name]
                if len(cached)!=len(rs): raise ValueError('partial score length mismatch')
                for r,v in zip(rs,cached): r.update(v)
                continue
            with np.load(folder/'states'/f'{name}.npz') as s:
                ids=torch.as_tensor(s['ids'],device=a.device); fam=torch.as_tensor(s['fam'],device=a.device); tok=s['tokens']; probs=s['probs']; K=model.n_fam
                groups=list(dict.fromkeys(tuple(r['selected']) for r in rs)); work=[]
                for group in groups:
                    if len(group)<2: continue
                    for j in group: work.append((group,j))
                tv={g:[] for g in groups}
                for start in range(0,len(work),a.batch):
                    chunk=work[start:start+a.batch]; ip=ids.repeat(len(chunk),1); fp=fam.repeat(len(chunk),1)
                    for b,(group,j) in enumerate(chunk):
                        for i in group:
                            if i!=j:
                                ip[b,i]=int(tok[i]); fp[b,i]=torch.where(fp[b,i]==K,model.fam_lut[int(tok[i])],fp[b,i])
                    lg,_=model(ip,fp,bind=True); pp=torch.softmax(lg.double(),-1).cpu().numpy()
                    for b,(group,j) in enumerate(chunk): tv[group].append(float(.5*np.abs(pp[b,j]-probs[j]).sum()))
                for r in rs:
                    v=tv[tuple(r['selected'])]; r['independent_tv']=float(np.mean(v)) if v else None
                    r['independent_tv_per_residue']=v
                partial['states'][name]=[{k:r[k] for k in ('independent_tv','independent_tv_per_residue')} for r in rs]
                write(partial_path,partial)
    write(folder/'scored.json',rows); summarize(a.panel)

def summarize(panel):
    folder=OUT/panel; rows=read(folder/'scored.json'); stateinfo={x['state']:x for x in read(folder/'capture.json')['states']}; base={r['state']:r for r in rows if r['mode']=='confidence'}; groups={}
    for r in rows:
        if r['independent_tv'] is None: continue
        groups.setdefault((r['mode'],r['tau']),[]).append(r)
    summary=[]
    for (mode,tau),rs in groups.items():
        per={}
        for r in rs:
            b=base[r['state']]; per.setdefault(stateinfo[r['state']]['reference_id'],[]).append([b['independent_tv']-r['independent_tv'],b['independent_tv'],b['mean_committed_prob']-r['mean_committed_prob']])
        v=np.array([np.mean(x,axis=0) for x in per.values()]); rel=float(v[:,0].mean()/v[:,1].mean()) if v[:,1].mean()>0 else None
        summary.append(dict(mode=mode,tau=tau,n_states=len({r['state'] for r in rs}),n_rows=len(rs),n_refs=len(per),per_reference={k:dict(reduction=float(np.mean(x,axis=0)[0]),baseline_error=float(np.mean(x,axis=0)[1]),probability_cost=float(np.mean(x,axis=0)[2])) for k,x in per.items()},mean_error=float(np.mean([r['independent_tv'] for r in rs])),paired_reduction=float(v[:,0].mean()),relative_reduction=rel,probability_cost=float(v[:,2].mean()),changed_fraction=float(np.mean([r['changed'] for r in rs])),numeric_veto=sum(r.get('numeric_veto',0) for r in rs),unknown_veto=sum(r.get('unknown_veto',0) for r in rs),fallback=sum(r.get('fallback',0) for r in rs)))
    write(folder/'summary.json',summary)
    for r in summary: print(r)

def freeze(a):
    folder=OUT/'pilot'; frozen=folder/'frozen_tau.json'
    if frozen.exists(): frozen.unlink()
    rows=read(folder/'summary.json'); table={(r['mode'],r['tau']):r for r in rows}; eligible=[]
    for r in rows:
        if r['mode']!='true' or r['tau']>=1.01: continue
        cov=table['coverage',r['tau']]; sh=table['shuffled',r['tau']]
        if r['relative_reduction'] is not None and r['relative_reduction']>=.10 and r['probability_cost']<=.05 and r['paired_reduction']>max(cov['paired_reduction'],sh['paired_reduction']) and r['numeric_veto']>0:
            eligible.append(r)
    best=max(eligible,key=lambda r:(r['paired_reduction'],r['tau'])) if eligible else None
    result={'status':'accepted' if best else 'rejected','selected':best,'criteria':'Proposed pilot screen: >=10% relative TV reduction vs confidence, beats coverage and shuffled, probability cost <=0.05, numeric veto observed. Not significance. Shared-state calibration only.', 'capture':read(folder/'capture.json')}
    write(folder/'frozen_tau.json',result); print(result['status'],best)

def main():
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['capture','select','score','summarize','freeze']); p.add_argument('--panel',choices=['pilot','final'],default='pilot'); p.add_argument('--ckpt',default='ckpt/clustered_cath/dms6.pt'); p.add_argument('--device',default='cuda'); p.add_argument('--probes',type=int,default=10); p.add_argument('--seeds',nargs='+',type=int,default=[0]); p.add_argument('--steps',nargs='+',type=int,default=[0,20,40,60,80]); p.add_argument('--batch',type=int,default=16); p.add_argument('--shuffles',type=int,default=5); a=p.parse_args()
    if a.shuffles<1: p.error('need at least one shuffle')
    if a.action=='capture' and a.panel=='pilot' and (OUT/'pilot'/'frozen_tau.json').exists(): (OUT/'pilot'/'frozen_tau.json').unlink()
    if a.action=='freeze' and a.panel!='pilot': p.error('freeze uses pilot only')
    if a.action=='summarize': summarize(a.panel)
    else: globals()[a.action](a)
if __name__=='__main__': main()
