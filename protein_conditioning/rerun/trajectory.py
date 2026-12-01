"""Independent TV replay on new absorbing trajectories and original confidence control."""
import argparse
import hashlib
import numpy as np
from .common import OUT,ROOT,read,write,refs,MASK25
from protein_conditioning import paths
from protein_conditioning.experiments.generate_sequences import load_arm,checkpoint_digest,check_family_table
from protein_conditioning.evaluation.factorization_error import trajectory_error

def main():
    p=argparse.ArgumentParser(); p.add_argument('--ckpt',default='ckpt/clustered_cath/dms6.pt'); p.add_argument('--device',default='cuda'); p.add_argument('--panel',choices=['final','pilot'],default='final'); p.add_argument('--seeds',nargs='+',type=int,default=[0]); p.add_argument('--steps',nargs='+',type=int,default=list(range(0,100,5))); a=p.parse_args(); folder=OUT/a.panel
    model,ck=load_arm(a.ckpt,a.device); digest=checkpoint_digest(a.ckpt); masks=read(paths.MASKS if a.panel=='final' else paths.PILOT_MASKS); check_family_table(ck,masks); rd={r['reference_id']:r for r in refs(a.panel=='pilot')}
    files=[('original_confidence',ROOT/'results'/'generated'/f'{"experiment1" if a.panel=="final" else "pilot"}_{MASK25}_confidence.json')]
    for f in sorted((folder/'generated').glob('mdm_f25_*.json')):
        g=read(f)
        if g['config']['arm'] in ('true','coverage','shuffled','family_hidden','confidence'): files.append((f.stem,f))
    for name,file in files:
        g=read(file)
        if 'config' in g and g['config']['model_id']!=digest: raise ValueError('checkpoint mismatch '+name)
        if not g.get('complete'): continue
        dest=folder/'trajectory'/(name+'.json'); conf=dict(source_sha=hashlib.sha256(file.read_bytes()).hexdigest(),checkpoint_sha=digest,seeds=a.seeds,steps=a.steps); old=read(dest) if dest.exists() else dict(config=conf,cells=[],complete=False)
        if old['config']!=conf: raise ValueError('trajectory inputs changed; archive '+str(dest))
        done={(r['reference_id'],r['seed']) for r in old['cells']}
        for c in g['cells']:
            rid=c['reference_id']; key=(rid,c['seed'])
            if c['seed'] not in a.seeds or key in done: continue
            fam=np.asarray(rd[rid]['family']); given=np.zeros(len(fam),bool)
            if 'conditioned_positions' in c: pos=c['conditioned_positions']; labels=c['supplied_family_labels']
            else: rec=masks['masks'][MASK25][rid]; pos=rec['selected_positions']; labels=rec['supplied_family_labels']
            given[pos]=True; fam[pos]=labels
            # Ensure the recorded trajectory actually reconstructs the final sequence.
            from protein_conditioning.alphabet import AA20
            state=['?']*len(fam)
            for row in c['log']:
                for i,t in zip(row['selected'],row['tokens']):
                    if state[i]!='?': raise ValueError('nonabsorbing trajectory')
                    state[i]=AA20[t]
            if ''.join(state)!=c['sequence']: raise ValueError('incomplete trajectory')
            v=trajectory_error(model,fam,given,c['log'],a.device,selected_steps=set(a.steps))
            old['cells'].append(dict(reference_id=rid,seed=c['seed'],**v)); write(dest,old)
        old['complete']=True; write(dest,old); print(name,len(old['cells']),flush=True)
if __name__=='__main__': main()
