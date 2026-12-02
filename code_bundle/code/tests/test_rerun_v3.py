"""Regression tests for v3 additions. No real pretrained models required."""
import argparse
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from protein_conditioning.rerun import common, generate, native_fold, compare, information
from protein_conditioning.rerun.attention_audit import metric
from protein_conditioning.sampling.conditioned_sampler import sample_conditioned
from protein_conditioning.model import MDM
from test_rerun_v2 import FakeDPLM

class FakeNative(FakeDPLM):
    def generate(self,input_tokens,tokenizer,max_iter,sampling_strategy,partial_masks):
        assert partial_masks[0,0] and partial_masks[0,-1] and not partial_masks[0,1:-1].any()
        return torch.where(partial_masks,input_tokens,torch.zeros_like(input_tokens))

class FakeFold:
    def fold(self,seqs,batch_size):
        coords=[np.stack([np.arange(len(s)),np.zeros(len(s)),np.zeros(len(s))],1) for s in seqs]
        return dict(ca=coords,cb=coords,o_atom=coords,plddt=[80.]*len(seqs),ptm=[.8]*len(seqs),pae=[5.]*len(seqs),foldable=[0.]*len(seqs),plddt_res=[np.full(len(s),80.) for s in seqs],atom14=[np.zeros((len(s),14,3)) for s in seqs],atom14_exists=[np.ones((len(s),14),bool) for s in seqs])

def main():
    torch.set_num_threads(1)
    for pilot in [False,True]:
        masks=common.read(common.paths.PILOT_MASKS if pilot else common.paths.MASKS)
        for ref in common.refs(pilot):
            previous=None
            for f in (0,5,10,20,25,30,40,50,60,70,80,90,100):
                _,g,_=common.pattern(ref,masks,f); assert int(g.sum())==round(ref['length']*f/100)
                if previous is not None: assert np.all(~previous|g)
                previous=g
    assert metric(np.arange(20),np.arange(20))['spearman']>.999
    assert metric(np.arange(20),np.arange(20))['auc_top_decile']==1
    assert metric(np.ones(20),np.arange(20))['spearman'] is None
    lut=np.arange(20)%6; model=MDM(16,1,2,256,n_fam=6,fam_lut=lut).eval()
    fam=np.arange(12)%6; giv=np.arange(12)%2==0; trace=[]
    kw=dict(steps=6,seed=0,device='cpu',rule='low_dep',probes=3,tau=.01)
    a=sample_conditioned(model,fam,giv,**kw); b=sample_conditioned(model,fam,giv,trace=trace.append,**kw)
    assert a['sequence']==b['sequence'] and a['budget']['total_nfe']==b['budget']['total_nfe']
    assert len([r for r in trace if r['kind']=='step'])==6 and any(r['kind']=='refresh' for r in trace)
    assert all(np.isfinite(r['probs']).all() for r in trace if r['kind']=='step')
    ref=dict(reference_id='r',length=20,sequence='ACDEFGHIKLMNPQRSTVWY',family=lut.tolist())
    rows=information.evaluate(model,ref,7,[0,25,90],'cpu')
    assert len(rows)==6 and rows[0]['nll_bits']==rows[1]['nll_bits']
    for r in rows: assert r['holdout']==rows[0]['holdout'] and not set(r['holdout'])&set(r['supplied']) and len(r['supplied'])==round(20*r['fraction']/100)
    r=generate.native_dplm(generate.DPLMAdapter(FakeNative(),lut),12,0,4,'cpu'); assert len(r['sequence'])==12 and r['budget']['total_nfe'] is None
    ra=[dict(reference_id='r',seed=0,plddt=5),dict(reference_id='r',seed=1,plddt=100)]
    rb=[dict(reference_id='r',seed=0,plddt=3),dict(reference_id='q',seed=1,plddt=1)]
    v=compare.paired(ra,rb,'plddt'); assert v['delta_a_minus_b']==2 and v['n_pairs']==1 and v['only_a']==1 and v['only_b']==1
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp); generate.save_trace(root/'trace.npz',trace)
        with np.load(root/'trace.npz') as npz: assert 'step_000_probs' in npz and 'refresh_000_probe_tokens' in npz
        meta=dict(checkpoint_sha='ck',probes=10,refresh='fixed10')
        common.write(root/'pilot'/'frozen_tau.json',dict(status='accepted',capture=meta,selected={'tau':.01}))
        opt=argparse.Namespace(arms=['true'],exploratory=False,tau=None,model='mdm',probes=10,refresh='fixed10',steps=100,fractions=[25])
        with patch.object(generate,'OUT',root):
            generate.resolve_tau(opt,'ck'); assert opt.tau==.01
            try: generate.resolve_tau(opt,'wrong')
            except ValueError: pass
            else: raise AssertionError('wrong checkpoint accepted')
        ref.update(domain_id='mock',truncated=False)
        coords=np.zeros((20,3)); args=argparse.Namespace(structures=tmp,native=True,generated=True,rescore_original=False,batch=2,conditions=None,seeds=None)
        common.write(root/'final'/'generated'/'mock.json',{'complete':False,'cells':[dict(reference_id='r',seed=0,sequence=ref['sequence'])]})
        with patch.object(native_fold,'OUT',root),patch.object(native_fold,'refs',return_value=[ref]),patch.object(native_fold,'validated_ref',return_value=(coords,ref['sequence'])),patch.object(native_fold,'domain_ids',return_value=([],{'seqs':[]})),patch.object(native_fold,'align',return_value=.8):
            native_fold.run_panel(args,FakeFold(),'final')
            native_fold.run_panel(args,FakeFold(),'final')
        for p in [root/'final'/'native.json',root/'final'/'folded'/'mock.json']:
            out=common.read(p); assert len(out)==1 and len(out[0]['plddt_res'])==20 and len(out[0]['atom14'])==20
    print('v3: nested masks, rank statistics, trace invariance, NLL holdout, native API mock, paired analysis, freeze guard, fold/resume mock PASS')
if __name__=='__main__': main()
