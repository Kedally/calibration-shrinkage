"""Frozen 90%-parameter attention compression comparison; select on validation only."""
from project_config import ROOT, OFFLINE, ALPACA_PATH, PTB_PATH, WIKITEXT_REVISION, checkpoint_path
import argparse
import os
from pathlib import Path
parser = argparse.ArgumentParser(description='OPT-125M covariance regularization experiment')
parser.add_argument('--output', type=Path, default=Path('results/followup.json'))
parser.add_argument('--prepare-only', action='store_true', help='Load/download assets without GPU experiments')
parser.epilog = "Shared options: --cache-dir DIR --dataset-cache DIR --data-dir DIR --alpaca-path FILE --ptb-path FILE --offline (default: online, or HF_HUB_OFFLINE)."
args = parser.parse_args()
import torch,json,time,random,copy,math
from transformers import AutoTokenizer,AutoModelForCausalLM
from datasets import load_dataset
GRID=[('shrink',.3,1e-4)]
@torch.inference_mode()
def main():
 torch.set_num_threads(4);torch.manual_seed(0);start=time.perf_counter()
 model=AutoModelForCausalLM.from_pretrained('facebook/opt-125m',revision='27dcfa74d334bc871f3234de431e71c6eeba5dd6',local_files_only=OFFLINE,torch_dtype=torch.float32,attn_implementation='eager').eval()
 tok=AutoTokenizer.from_pretrained('facebook/opt-125m',revision=model.config._commit_hash,local_files_only=OFFLINE)
 ds=load_dataset('Salesforce/wikitext','wikitext-2-raw-v1', revision=WIKITEXT_REVISION)
 if args.prepare_only:
  print('Model, tokenizer and dataset loaded successfully.');return
 if not torch.cuda.is_available():raise RuntimeError('CUDA GPU required for the frozen experiment')
 if args.output.exists():raise FileExistsError('Choose a new --output; existing results are protected')
 model=model.cuda()
 ids={s:tok('\n\n'.join(ds[s]['text']),return_tensors='pt').input_ids[0] for s in ['train','validation','test']}
 val=[ids['validation'][i*256:(i+1)*256][None].cuda() for i in range(80,144)]
 test=[ids['test'][i*256:(i+1)*256][None].cuda() for i in range(128,256)]
 assert len(ids['test']) >= 256*256
 names=['q_proj','k_proj','v_proj','out_proj']
 owners=[(block.self_attn,name) for block in model.model.decoder.layers for name in names]
 orig=[getattr(owner,name) for owner,name in owners]
 total=sum(p.numel() for p in model.parameters());fixed=total-48*768*768
 rank=math.floor((.90*total-fixed)/(48*1536))
 def restore():
  for (owner,name),m in zip(owners,orig):setattr(owner,name,m)
 def install(factors):
  for (owner,name),m,(left,right) in zip(owners,orig,factors):
   a=torch.nn.Linear(768,rank,bias=False).cuda();b=torch.nn.Linear(rank,768).cuda()
   a.weight.copy_(right);b.weight.copy_(left);b.bias.copy_(m.bias)
   setattr(owner,name,torch.nn.Sequential(a,b).eval())
 def evaluate(blocks):
  torch.cuda.synchronize();t=time.perf_counter()
  losses=[model(x,labels=x,use_cache=False).loss.item() for x in blocks]
  torch.cuda.synchronize();return dict(nll=sum(losses)/len(losses),block_nll=losses,seconds=time.perf_counter()-t,tokens=len(losses)*255)
 def benchmark():
  import statistics
  results={}
  for batch in [1,4]:
   x=test[0][:,:128].repeat(batch,1)
   for mode in ['prefill','decode32']:
    def call():
     if mode=='prefill':return model(x,use_cache=True)
     o=model(x,use_cache=True);past=o.past_key_values
     for _ in range(32):
      token=o.logits[:,-1:].argmax(-1)
      o=model(token,past_key_values=past,use_cache=True);past=o.past_key_values
    for _ in range(3):call()
    samples=[]
    for _ in range(5):
     torch.cuda.synchronize();t=time.perf_counter();call();torch.cuda.synchronize()
     samples.append((time.perf_counter()-t)*1000)
    results[f'batch{batch}_{mode}']={'median_ms':statistics.median(samples),'samples_ms':samples}
  return results
 dense_latency={}
 report={'status':'running','protocol':{'grid':GRID,'targets':'all 48 q/k/v/out attention projections','rank':rank,'seeds':[0],'calibration_sequences':16,'sequence_length':256,'selection_validation_blocks':[80,144],'final_test_blocks':[128,256],'selection_rule':'lowest validation NLL per family per seed, test never used for selection','model_revision':model.config._commit_hash,'note':'follow-up after prior test inspection; new held-out segment, same corpus/model; no sequential correction; not independent corpus confirmation'},'dense_latency':dense_latency,'dense_params':total,'dense_validation':evaluate(val),'dense_test':evaluate(test),'rows':[],'final':[]}
 out=args.output
 out.parent.mkdir(parents=True,exist_ok=True)
 def save():
  report['elapsed_seconds']=time.perf_counter()-start;report['peak_gpu_mib']=torch.cuda.max_memory_allocated()/2**20
  out.write_text(json.dumps(report,indent=2),encoding='utf-8')
 save();print('START rank',rank,'ratio',(fixed+48*rank*1536)/total,flush=True)
 for seed in [0]:
  restore();indices=random.Random(seed).sample(range(len(ids['train'])//256),16)
  sums=[torch.zeros(768,device='cuda') for _ in orig];moments=[torch.zeros(768,768,device='cuda') for _ in orig];counts=[0]*48;hooks=[]
  def hook(j):
   def collect(m,a):
    x=a[0].detach().reshape(-1,768);sums[j].add_(x.abs().sum(0));moments[j].add_(x.T@x);counts[j]+=len(x)
   return collect
  for j,m in enumerate(orig):hooks.append(m.register_forward_pre_hook(hook(j)))
  t=time.perf_counter()
  for ix in indices:model(ids['train'][ix*256:(ix+1)*256][None].cuda(),use_cache=False)
  for h in hooks:h.remove()
  for j in range(48):sums[j]/=counts[j];moments[j]/=counts[j]
  torch.cuda.synchronize();stats_time=time.perf_counter()-t;best={}
  for family,param,damp in GRID:
   restore();t=time.perf_counter();factors=[]
   for m,s,c in zip(orig,sums,moments):
    w=m.weight.detach()
    if family=='asvd':
     scale=s.pow(param)+1e-6;u,d,v=torch.linalg.svd(w*scale,full_matrices=False)
     left=u[:,:rank]*d[:rank];right=v[:rank]/scale
    else:
     lam=param if family=='shrink' else 0
     cc=(1-lam)*c+lam*torch.diag(c.diag())+damp*c.diag().mean()*torch.eye(768,device='cuda')
     ll=torch.linalg.cholesky(cc);u,d,v=torch.linalg.svd(w@ll,full_matrices=False)
     left=u[:,:rank]*d[:rank];right=torch.linalg.solve_triangular(ll.T,v[:rank].T,upper=True).T
    factors.append((left.contiguous(),right.contiguous()))
   torch.cuda.synchronize();factor_time=time.perf_counter()-t
   install(factors);actual=sum(p.numel() for p in model.parameters());assert actual==fixed+48*rank*1536
   result=evaluate(val)
   row=dict(seed=seed,family=family,param=param,damping=damp,parameters=actual,parameter_ratio=actual/total,stats_seconds=stats_time,factor_seconds=factor_time,calibration_blocks=indices,validation=result)
   report['rows'].append(row)
   if family not in best or result['nll']<best[family]['row']['validation']['nll']:
    best[family]={'row':row,'factors':[(l.cpu(),r.cpu()) for l,r in factors]}
   save();print(seed,family,param,damp,result['nll'],flush=True)
   del factors
  # All hyperparameters for this seed are locked before evaluating test.
  for family in ['shrink']:
   install(best[family]['factors']);final=dict(seed=seed,family=family,selected_param=best[family]['row']['param'],selected_damping=best[family]['row']['damping'],test=evaluate(test))
   compressed_modules=[getattr(o,n) for o,n in owners];report['final'].append(final);save();print('FINAL',seed,family,final['test']['nll'],flush=True)
  del best,sums,moments
 restore();check=evaluate(val);assert abs(check['nll']-report['dense_validation']['nll'])<1e-6
 report['interleaved']=[]
 for cycle in range(6):
  order=['dense','compressed'] if cycle%2==0 else ['compressed','dense']
  for variant in order:
   if variant=='dense':restore()
   else:
    for (o,n),m in zip(owners,compressed_modules):setattr(o,n,m)
   report['interleaved'].append({'cycle':cycle,'variant':variant,'measurements':benchmark()});save()
 restore()
 report['restored_validation']=check;report['status']='completed';save()

if __name__=='__main__':main()
