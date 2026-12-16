import numpy as np,pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
from decimal import Decimal, ROUND_HALF_UP
from zipfile import ZipFile
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
root=Path(__file__).resolve().parents[1]
(Path(__file__).resolve().parents[1]/'generated_figures').mkdir(exist_ok=True)
d=pd.read_csv(root/'results/classification.csv')
d=d[(d.dataset=='adolescent')&(d.model=='LR')].sort_values('set')
null=[np.load(root/f'permutation_results/adolescent_LR_{i}_null.npy') for i in range(1,5)]
x=np.arange(1,5)
fig,ax=plt.subplots(figsize=(8.4,4.7))
v=ax.violinplot(null,positions=x,widths=.70,showextrema=False,points=200)
for b in v['bodies']: b.set_facecolor('#c9c9c1');b.set_edgecolor('none');b.set_alpha(.72)
for j,(_,r) in enumerate(d.iterrows()):
 t=x[j]; a=r.AUC; b=int(np.sum(np.rint(null[j]*800)>=np.rint(a*800))); p=(b+1)/1001
 print(j+1,a,r.CI_low,r.CI_high,r.minimum,r.maximum,b,p)
 ax.vlines(t-.20,r.minimum,r.maximum,color='#3285c6',lw=3.5,zorder=4)
 ax.errorbar(t,a,yerr=[[a-r.CI_low],[r.CI_high-a]],fmt='o',color='black',capsize=4,elinewidth=1.4,markersize=7,zorder=5)
 label = Decimal(int(np.rint(a*800))) / Decimal(800)
 label = label.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
 ax.text(t+.10,a+.055,f'{label}\np={p:.3f}',fontsize=9,color='#454545',va='center')
ax.axhline(.5,color='#666',ls='--',lw=1.2);ax.text(4.48,.51,'chance',ha='right',va='bottom',fontsize=9,color='#555')
ax.set(xlim=(.5,4.65),ylim=(0,1.05),ylabel='Cross-validated AUC\n(HIIT vs MICT)',xticks=x,xticklabels=['Adiposity only\n(ΔBW, ΔBF%, ΔSKF)','+ ΔSMM','+ ΔSMM + ΔRHR','ΔRHR only'],yticks=np.arange(0,1.01,.2))
ax.grid(axis='y',color='#ddd',lw=.8);ax.set_axisbelow(True)
for s in ['top','right']:ax.spines[s].set_visible(False)
for s in ['left','bottom']:ax.spines[s].set_color('#aaa')
ax.legend(handles=[Line2D([0],[0],color='#3285c6',lw=3.5,label='Range across 50 repeats'),Patch(facecolor='#d8d8d2',label='Permutation null'),Line2D([0],[0],marker='o',color='black',linestyle='none',label='AUC with 95% bootstrap CI')],loc='lower right',frameon=True,facecolor='white',edgecolor='none',fontsize=9)
fig.tight_layout();fig.savefig(root/'generated_figures'/'Figure6_revised.png',dpi=600,bbox_inches='tight');fig.savefig(root/'generated_figures'/'Figure6_revised.svg',bbox_inches='tight')
