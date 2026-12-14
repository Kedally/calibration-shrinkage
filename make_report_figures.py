from pathlib import Path
import csv,json,statistics,math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
root=Path(__file__).resolve().parent
out=root/"figures"
out.mkdir(exist_ok=True)
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False,"savefig.dpi":220})
with (root/"results/factorial_ppl_both_corpora.csv").open() as f:rows=list(csv.DictReader(f))
fig,axes=plt.subplots(2,2,figsize=(11,7),sharex=True,layout="constrained")
stages=["before","after_U","after_V"]
for i,corpus in enumerate(["WikiText-2","PTB"]):
 for j,(key,eps) in enumerate([("ln_B_over_C","0.0001"),("ln_D_over_A","0.3")]):
  ax=axes[i,j]
  for seed,color in enumerate(["#147D92","#D87632","#7055A1"]):
   vals=[float(next(r for r in rows if r["corpus"]==corpus and r["stage"]==s and int(r["seed"])==seed)[key]) for s in stages]
   ax.plot(range(3),vals,"o-",color=color,label=f"Seed {seed}",lw=2,markersize=6)
  ax.axhline(0,color="#747B84",lw=1,ls="--")
  ax.set_title(f"{corpus} | damping = {eps}")
  ax.set_xticks(range(3),["Before recovery","After U","After V"])
  ax.set_ylabel("ln(PPL shrinkage / PPL reference)")
  ax.grid(axis="y",alpha=.16)
axes[0,0].legend(frameon=False)
fig.savefig(out/"recovery_trajectories.png")
plt.close(fig)
pairs=json.loads((root/"results/estimation_error_pairs.json").read_text())
fig,axes=plt.subplots(1,2,figsize=(11,4.6),layout="constrained")
for ax,eps in zip(axes,[.0001,.3]):
 group=[r for r in pairs if r["eps"]==eps]
 for budget,color,marker in [(4,"#147D92","o"),(16,"#D87632","s"),(64,"#7055A1","^")]:
  g=[r for r in group if r["budget"]==budget]
  ax.scatter([r["reconstruction_change"] for r in g],[r["log_ppl_change"] for r in g],s=65,color=color,marker=marker,label=f"{budget} blocks")
 corr=statistics.correlation([r["reconstruction_change"] for r in group],[r["log_ppl_change"] for r in group])
 ax.set_title(f"Damping = {eps:g} | Pearson r = {corr:.3f}")
 ax.axhline(0,color="gray",ls="--",lw=.8);ax.axvline(0,color="gray",ls="--",lw=.8)
 ax.xaxis.set_major_locator(MaxNLocator(4))
 ax.set_xlabel("Change in reference-weighted reconstruction error")
 ax.set_ylabel("ln(validation PPL shrinkage / reference)")
 ax.grid(alpha=.12)
axes[0].legend(frameon=False)
fig.savefig(out/"reconstruction_ppl_association.png")
plt.close(fig)
pairs=json.loads((root/'results/estimation_error_pairs.json').read_bytes())
fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
for eps,color in [(0.0001,'#147D92'),(.3,'#D87632')]:
 means=[]
 for x,b in enumerate([4,16,64]):
  g=[r for r in pairs if r['budget']==b and r['eps']==eps]
  ax.scatter([x-.045,x,x+.045],[100*math.expm1(r['log_ppl_change']) for r in g],color=color,alpha=.45,s=35)
  means.append(100*math.expm1(statistics.mean(r['log_ppl_change'] for r in g)))
 ax.plot(range(3),means,'o-',color=color,label=f'Damping = {eps:g}',lw=2)
ax.axhline(0,color='gray',ls='--',lw=1)
ax.set_xticks(range(3),['4 blocks\n1,024 tokens','16 blocks\n4,096 tokens','64 blocks\n16,384 tokens'])
ax.set_ylabel('Validation PPL change from shrinkage (%)')
ax.set_xlabel('Calibration budget')
ax.spines[['top','right']].set_visible(False)
ax.legend(frameon=False)
fig.savefig(root/'figures/calibration_budget.png',dpi=220)
plt.close(fig)
