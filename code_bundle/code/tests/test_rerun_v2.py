import numpy as np
import torch
from protein_conditioning.alphabet import AA20
from protein_conditioning.rerun.selector_replay import control_matrix, choose
from protein_conditioning.rerun.generate import DPLMAdapter
from protein_conditioning.sampling.conditioned_sampler import sample_conditioned, family_compliance, exact_compliance

class Tokenizer:
    # Deliberately reverse AA ordering to test mapping, not identity mapping.
    tokens=list(AA20[::-1])+['<mask>','<bos>','<eos>']
    def convert_tokens_to_ids(self,x): return self.tokens.index(x)
    def convert_ids_to_tokens(self,i): return self.tokens[i]
class FakeDPLM(torch.nn.Module):
    tokenizer=Tokenizer(); mask_id=20; bos_id=21; eos_id=22
    def forward(self,input_ids):
        return torch.arange(23,dtype=torch.float32,device=input_ids.device).expand(*input_ids.shape,23)

def main():
    d=np.zeros((5,5)); k=np.zeros_like(d,dtype=bool); k[0,1:4]=True; d[0,1:4]=[.2,.01,.04]; c=np.array([5.,4.,3.,2.,1.]); a=np.ones(5,bool)
    x=control_matrix(d,k,'coverage'); sh=control_matrix(d,k,'shuffled',1)
    assert np.all(x[k]==0) and np.array_equal(np.sort(sh[k]),np.sort(d[k])) and np.all(sh[~k]==d[~k])
    sel,info=choose(c,d,k,a,2,.05); assert sel.tolist()==[0,2] and info['numeric_veto']==1
    sel,info=choose(c,x,k,a,2,.05); assert sel.tolist()==[0,1] and info['numeric_veto']==0
    lut=np.array([i%6 for i in range(20)]); m=DPLMAdapter(FakeDPLM(),lut); ids=torch.full((1,8),20); fam=torch.tensor([[0,1,2,3,4,5,6,6]]); lg,_=m(ids,fam)
    assert lg[0,6].argmax().item()==0 and torch.isfinite(lg[0,0]).sum().item()==4
    pat=np.arange(8)%6; given=np.ones(8,bool); r=sample_conditioned(m,pat,given,steps=4,device='cpu',seed=1); assert family_compliance(r['sequence'],pat,given,lut)==1
    aa=np.arange(8); r=sample_conditioned(m,lut[aa],given,steps=4,device='cpu',seed=1,aa_pattern=aa,exact_given=given); assert exact_compliance(r['sequence'],aa,given)==1
    print('rerun controls, reversed tokenizer mapping, family and exact constraints PASS')
if __name__=='__main__': main()
