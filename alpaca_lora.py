"""Sequential factor LoRA adaptation; small-budget protocol, not paper-scale reproduction."""
import math
import time
import random
from pathlib import Path
import torch
from torch import nn
class Adapter(nn.Module):
 def __init__(self, base, rank=8):
  super().__init__();self.base=base
  self.a=nn.Parameter(torch.empty(rank,base.in_features,device=base.weight.device))
  self.b=nn.Parameter(torch.zeros(base.out_features,rank,device=base.weight.device))
  nn.init.kaiming_uniform_(self.a,a=math.sqrt(5));self.scale=2.
 def forward(self,x):return self.base(x)+(x@self.a.T@self.b.T)*self.scale
 def merge(self):
  with torch.no_grad():self.base.weight.add_((self.b@self.a)*self.scale)
  return self.base

def update(model, owners, blocks, seed, epochs=1, accumulation=64, checkpoint_prefix=None):
 history=[]
 for stage,index in [('U',1),('V',0)]:
  torch.manual_seed(1000+seed)
  for p in model.parameters():p.requires_grad_(False)
  modules=[]
  for owner,name in owners:
   pair=getattr(owner,name);a=Adapter(pair[index]);pair[index]=a;modules.append((pair,index,a))
  params=[p for p in model.parameters() if p.requires_grad]
  optimizer=torch.optim.AdamW(params,lr=1e-4,weight_decay=0.)
  model.eval();losses=[];optimizer.zero_grad(set_to_none=True)
  started=time.perf_counter()
  with torch.enable_grad():
   for epoch in range(epochs):
    order=list(range(len(blocks)))
    random.Random(9000+seed+epoch).shuffle(order)
    for i,ix in enumerate(order):
     x=blocks[ix]
     loss=model(**{k:v.cuda() for k,v in x.items()},use_cache=False).loss
     assert torch.isfinite(loss)
     (loss/min(accumulation,len(blocks)-(i//accumulation)*accumulation)).backward();losses.append(float(loss.detach()))
     if (i+1)%accumulation==0 or i+1==len(blocks):
      torch.nn.utils.clip_grad_norm_(params,1.);optimizer.step();optimizer.zero_grad(set_to_none=True)
      print(f"TRAIN {stage} epoch={epoch+1} samples={i+1}/{len(blocks)} loss={loss.item():.5f} elapsed={time.perf_counter()-started:.1f}s",flush=True)
  del optimizer
  for pair,index,a in modules:
   probe=torch.randn(1,2,a.base.in_features,device=a.a.device)
   with torch.no_grad():before=a(probe);base=a.merge();after=base(probe)
   torch.testing.assert_close(before,after,rtol=1e-4,atol=1e-4)
   pair[index]=base
  history.append(dict(stage=stage,train_losses=losses,steps=math.ceil(len(blocks)/accumulation)*epochs,trainable_parameters=sum(p.numel() for p in params)))
  if checkpoint_prefix:
   torch.save({"stage":stage,"history":history,"factors":[getattr(o,n).state_dict() for o,n in owners]},str(checkpoint_prefix)+"_"+stage+".pt")
 return history
