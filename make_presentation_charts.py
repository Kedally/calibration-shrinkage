from project_config import ROOT, OFFLINE, ALPACA_PATH, PTB_PATH, WIKITEXT_REVISION, checkpoint_path
import json, math, statistics as st
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
P=ROOT / 'results'
OUT=ROOT / 'figures/presentation';OUT.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#CDD5DF','text.color':'#182A40','axes.labelcolor':'#182A40','xtick.color':'#607086','ytick.color':'#182A40','savefig.facecolor':'white'})
blue='#2878B5';orange='#E77938';gray='#8D9BAB'
files=['alpaca_50k_seed0.json','alpaca_50k_seed1.json','alpaca_50k_seed2_retry_20261121_135148.json']
data=[json.loads((P/f).read_text()) for f in files]
assert all(d['status']=='completed' for d in data)
def ppl(d,f,k):return math.exp(st.mean(next(x for x in d['final'] if x['family']==f)[k]['block_nll']))
def save(fig,name):
 for ext in ['png','svg','pdf']:fig.savefig(OUT/(name+'.'+ext),dpi=240)
 plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(13.33,7.5));fig.subplots_adjust(left=.1,right=.96,top=.73,bottom=.22,wspace=.28)
fig.text(.065,.91,'The advantage reverses after recovery',fontsize=25,weight='bold')
fig.text(.065,.85,'WikiText-2 perplexity (lower is better) | Three calibration seeds',fontsize=14,color='#607086')
for ax,k,title in zip(axs,['test','updated_test'],['Before recovery','After 50K recovery']):
 for seed,d in enumerate(data):
  a,b=[ppl(d,f,k) for f in ['ridge','shrink']]
  ax.plot([a,b],[2-seed]*2,color='#CCD5DF',lw=3,zorder=1)
  for v,c,dy in [(a,blue,.13),(b,orange,-.22)]:
   ax.scatter(v,2-seed,s=95,color=c,zorder=3)
   ax.text(v,2-seed+dy,f'{v:.3f}',ha='center',fontsize=11,color=c)
 ax.set_yticks([2,1,0],['Seed 0','Seed 1','Seed 2']);ax.set_ylim(-.55,2.55);ax.set_xlim(60,71);ax.set_xticks([60,62,64,66,68,70]);ax.grid(axis='x',alpha=.15);ax.set_title(title,fontsize=18,pad=22,weight='bold');ax.set_xlabel('Perplexity');ax.tick_params(axis='y',length=0)
fig.legend(handles=[Line2D([],[],marker='o',color=blue,lw=0,label='Ridge baseline'),Line2D([],[],marker='o',color=orange,lw=0,label='Shrinkage')],loc='lower center',bbox_to_anchor=(.5,.105),ncol=2,frameon=False)
fig.text(.065,.045,'Same rank, training data and training seed. Calibration seeds vary; no significance claim.',fontsize=11,color='#607086')
save(fig,'01_ppl_reversal')
bench=json.loads((P/'final_weight_verification_latency.json').read_text())
fig,axs=plt.subplots(1,2,figsize=(13.33,7.5));fig.subplots_adjust(left=.13,right=.94,top=.72,bottom=.25,wspace=.38)
fig.text(.065,.91,'Fewer parameters do not guarantee faster inference',fontsize=23,weight='bold')
fig.text(.065,.85,'End-to-end latency | Input: 128 tokens | Generate: 32 tokens | Lower is better',fontsize=13,color='#607086')
for ax,batch in zip(axs,[1,4]):
 vals=[]
 for v in ['dense','ridge','shrink']:
  samples=[s for r in bench['timing'] if r['variant']==v and r['batch']==batch and r['mode']=='end_to_end' for s in r['samples_ms']]
  if not samples:
   samples=[s for r in bench['timing'] if r['variant']==v and r['batch']==batch and r['mode'] in ['e2e','end2end'] for s in r['samples_ms']]
  assert len(samples)==21,(v,batch,{r['mode'] for r in bench['timing']})
  vals.append(st.median(samples))
 ax.barh([2,1,0],vals,color=[gray,blue,orange],height=.5)
 for y,v in zip([2,1,0],vals):ax.text(v+7,y,f'{v:.2f}',va='center',fontsize=12)
 ax.set_yticks([2,1,0],['Dense','Ridge','Shrink']);ax.set_xlim(0,470);ax.set_xlabel('Milliseconds');ax.set_title(f'Batch size {batch}',fontsize=18,weight='bold',pad=20);ax.tick_params(axis='y',length=0)
fig.text(.065,.12,'RTX 3050 Laptop GPU | FP32 | Seed-0 trained models',fontsize=12,color='#607086')
fig.text(.065,.065,'Median of 21 measurements per condition; rotated model order. Hardware-specific results.',fontsize=11,color='#607086')
save(fig,'02_inference_latency')
fig,ax=plt.subplots(figsize=(13.33,7.5));fig.subplots_adjust(left=.2,right=.87,top=.67,bottom=.25)
fig.text(.065,.91,'Same parameter budget for both methods',fontsize=25,weight='bold')
fig.text(.065,.82,'10.01% fewer total parameters',fontsize=23,color=blue,weight='bold')
vals=[bench['checks'][v]['parameters']/1e6 for v in ['dense','ridge','shrink']]
ax.barh([2,1,0],vals,color=[gray,blue,orange],height=.5)
for y,v in zip([2,1,0],vals):ax.text(v+1.5,y,f'{v:.2f}M',va='center',fontsize=16)
ax.set_yticks([2,1,0],['Dense','Ridge','Shrink']);ax.set_xlim(0,145);ax.set_xlabel('Total model parameters (millions)');ax.tick_params(axis='y',length=0)
fig.text(.065,.105,'OPT-125M | 48 attention projections replaced by low-rank factors | Rank 214',fontsize=12,color='#607086')
fig.text(.065,.055,'Parameter count is not a measurement of inference latency or peak memory.',fontsize=11,color='#607086')
save(fig,'03_parameter_budget')
print(OUT)
