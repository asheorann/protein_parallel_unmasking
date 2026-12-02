"""Fixed held-out positions: family-channel information propagation, not full sequence likelihood."""
import argparse
import hashlib
import numpy as np
import torch
from .common import OUT, read, write, refs
from protein_conditioning import paths
from protein_conditioning.alphabet import AA_IDX
from protein_conditioning.model import ID_MASK
from protein_conditioning.experiments.generate_sequences import load_arm, check_family_table, checkpoint_digest

@torch.no_grad()
def evaluate(model, ref, seed, fractions, device):
    L=ref['length']; rng=np.random.default_rng(seed)
    order=rng.permutation(L); hold=order[:max(1,round(.1*L))]; supply=order[len(hold):]
    fam=np.array(ref['family']); aa=np.array([AA_IDX[x] for x in ref['sequence']]); K=model.n_fam
    ids=torch.full((1,L),ID_MASK,device=device,dtype=torch.long)
    rows=[]
    for f in fractions:
        n=round(L*f/100)
        if n>len(supply): raise ValueError('fraction leaves too few held-out positions')
        pos=supply[:n]; labels=fam[pos]; shuffled=np.random.default_rng(seed+1000+f).permutation(labels)
        for mode,vals in [('true',labels),('shuffled',shuffled)]:
            given=torch.full_like(ids,K); given[0,pos]=torch.as_tensor(vals,device=device)
            lg,_=model(ids,given,bind=True)
            logp=torch.log_softmax(lg[0,hold].double(),-1)/np.log(2)
            target=torch.as_tensor(aa[hold],device=device)
            nll=-logp[torch.arange(len(hold),device=device),target]
            probs=logp.exp2(); entropy=-(probs*torch.where(torch.isfinite(logp),logp,0)).sum(-1)
            rows.append(dict(reference_id=ref['reference_id'],mask_seed=seed,fraction=f,mode=mode,holdout=hold.tolist(),supplied=pos.tolist(),labels=vals.tolist(),nll_bits=nll.cpu().tolist(),entropy_bits=entropy.cpu().tolist(),probabilities=probs.cpu().tolist(),accuracy=(probs.argmax(-1)==target).cpu().tolist()))
    return rows

def main():
    p=argparse.ArgumentParser(); p.add_argument('--ckpt',default='ckpt/clustered_cath/dms6.pt'); p.add_argument('--device',default='cuda'); p.add_argument('--panel',choices=['final','pilot'],default='final'); p.add_argument('--fractions',nargs='+',type=int,default=[0,25,50,70,90]); p.add_argument('--mask-seeds',nargs='+',type=int,default=[0,1,2]); a=p.parse_args()
    if any(not 0<=f<=90 for f in a.fractions): p.error('hold out 10%; fractions must be 0..90')
    model,ck=load_arm(a.ckpt,a.device); check_family_table(ck,read(paths.MASKS if a.panel=='final' else paths.PILOT_MASKS))
    dest=OUT/a.panel/'information.json'; rows=[]; digest=checkpoint_digest(a.ckpt)
    for ref in refs(a.panel=='pilot'):
        for seed in a.mask_seeds:
            # independent stable random order per reference; same across fractions
            s=int.from_bytes(hashlib.sha256(f'{ref["reference_id"]}:{seed}'.encode()).digest()[:4],'little')
            rows.extend(evaluate(model,ref,s,a.fractions,a.device))
        write(dest,dict(checkpoint_sha=digest,fractions=a.fractions,mask_seeds=a.mask_seeds,rows=rows,complete=False))
    summary=[]
    for f in a.fractions:
        for mode in ('true','shuffled'):
            by={}
            for r in rows:
                if r['fraction']==f and r['mode']==mode: by.setdefault(r['reference_id'],[]).append(float(np.mean(r['nll_bits'])))
            summary.append(dict(fraction=f,mode=mode,n_refs=len(by),mean_nll_bits=float(np.mean([np.mean(v) for v in by.values()])),per_reference={k:float(np.mean(v)) for k,v in by.items()}))
    write(dest,dict(checkpoint_sha=digest,fractions=a.fractions,mask_seeds=a.mask_seeds,rows=rows,summary=summary,complete=True)); print(summary)
if __name__=='__main__': main()
