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

def update(model, owners, blocks, seed, epochs=1, accumulation=64, checkpoint_prefix=None, checkpoint_steps=25, stop_after_steps=None):
 history=[]
 def atomic_save(obj,path):
  path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');torch.save(obj,tmp);tmp.replace(path)
 steps_run=0
 for stage,index in [('U',1),('V',0)]:
  done=Path(str(checkpoint_prefix)+'_'+stage+'.pt') if checkpoint_prefix else None
  progress=Path(str(checkpoint_prefix)+'_'+stage+'_progress.pt') if checkpoint_prefix else None
  if done and done.exists():
   saved=torch.load(done,map_location='cpu',weights_only=True)
   assert saved['stage']==stage and len(saved['factors'])==len(owners)
   for (o,n),state in zip(owners,saved['factors']):getattr(o,n).load_state_dict(state,strict=True)
   history=saved['history'];print('RESUME completed stage',stage,flush=True);continue
  torch.manual_seed(1000+seed)
  for p in model.parameters():p.requires_grad_(False)
  modules=[]
  for owner,name in owners:
   pair=getattr(owner,name);a=Adapter(pair[index]);pair[index]=a;modules.append((pair,index,a))
  params=[p for p in model.parameters() if p.requires_grad]
  optimizer=torch.optim.AdamW(params,lr=1e-4,weight_decay=0.)
  model.eval();losses=[];optimizer.zero_grad(set_to_none=True)
  begin_epoch=0;begin_index=0
  if progress and progress.exists():
   saved=torch.load(progress,map_location='cpu',weights_only=True)
   assert saved['config']==[seed,epochs,accumulation,len(blocks)] and saved['stage']==stage
   for (o,n),state in zip(owners,saved['factors']):getattr(o,n).load_state_dict(state,strict=True)
   optimizer.load_state_dict(saved['optimizer']);losses=saved['losses'];begin_epoch=saved['epoch'];begin_index=saved['next_index']
   torch.set_rng_state(saved['cpu_rng']);torch.cuda.set_rng_state_all(saved['cuda_rng'])
   print('RESUME',stage,begin_epoch,begin_index,flush=True)
  started=time.perf_counter()
  with torch.enable_grad():
   for epoch in range(begin_epoch,epochs):
    order=list(range(len(blocks)))
    random.Random(9000+seed+epoch).shuffle(order)
    for i,ix in enumerate(order):
     if epoch==begin_epoch and i<begin_index:continue
     x=blocks[ix]
     loss=model(**{k:v.cuda() for k,v in x.items()},use_cache=False).loss
     assert torch.isfinite(loss)
     (loss/min(accumulation,len(blocks)-(i//accumulation)*accumulation)).backward();losses.append(float(loss.detach()))
     if (i+1)%accumulation==0 or i+1==len(blocks):
      torch.nn.utils.clip_grad_norm_(params,1.);optimizer.step();optimizer.zero_grad(set_to_none=True)
      steps_run+=1
      stage_steps=epoch*math.ceil(len(blocks)/accumulation)+math.ceil((i+1)/accumulation)
      if progress and (stage_steps%checkpoint_steps==0 or i+1==len(blocks) or (stop_after_steps and steps_run==stop_after_steps)):
       atomic_save({'stage':stage,'config':[seed,epochs,accumulation,len(blocks)],'epoch':epoch,'next_index':i+1,'losses':losses,'optimizer':optimizer.state_dict(),'factors':[getattr(o,n).state_dict() for o,n in owners],'cpu_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()},progress)
      if stop_after_steps and steps_run==stop_after_steps:raise RuntimeError('TEST_INTERRUPTION')
      print(f"TRAIN {stage} epoch={epoch+1} samples={i+1}/{len(blocks)} loss={loss.item():.5f} elapsed={time.perf_counter()-started:.1f}s",flush=True)
  del optimizer
  for pair,index,a in modules:
   probe=torch.randn(1,2,a.base.in_features,device=a.a.device)
   with torch.no_grad():before=a(probe);base=a.merge();after=base(probe)
   torch.testing.assert_close(before,after,rtol=1e-4,atol=1e-4)
   pair[index]=base
  history.append(dict(stage=stage,train_losses=losses,steps=math.ceil(len(blocks)/accumulation)*epochs,trainable_parameters=sum(p.numel() for p in params)))
  if checkpoint_prefix:
   atomic_save({"stage":stage,"history":history,"factors":[getattr(o,n).state_dict() for o,n in owners]},str(checkpoint_prefix)+"_"+stage+".pt")
 return history
