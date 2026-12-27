from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from sklearn.metrics import r2_score
root=Path(__file__).resolve().parents[1]
(Path(__file__).resolve().parents[1]/'generated_figures').mkdir(exist_ok=True)
if True:
    reg=pd.read_csv(root/'results/regression.csv',keep_default_na=False)
    data={m:pd.read_csv(root/f'oof_predictions/BF_relative_{m}_oof.csv').set_index('participant') for m in ['ratio','ridge','RF']}
    for row in reg.itertuples():
        t=pd.read_csv(root/f'oof_predictions/{row.outcome}_{row.model}_oof.csv')
        p=t[[str(i) for i in range(10)]].to_numpy(); y=t.observed.to_numpy()
        r=np.array([r2_score(y,v) for v in p.T]); a=np.abs(p-y[:,None]).mean(0)
        np.testing.assert_allclose([r.mean(),*np.quantile(r,[.025,.975]),a.mean(),*np.quantile(a,[.025,.975])],[row.R2,row.R2_low,row.R2_high,row.MAE,row.MAE_low,row.MAE_high])
base=data['ratio']; cols=[str(i) for i in range(10)]
mae=lambda t: np.abs(t[cols].to_numpy()-t.observed.to_numpy()[:,None]).mean(0)
for m in ['ridge','RF']:
    t=data[m].loc[base.index]; np.testing.assert_allclose(t.observed,base.observed)
    delta=mae(t)-mae(base); print(m,delta.mean(),np.quantile(delta,[.025,.975]))
d=pd.read_excel(root/'data/original_dataset.xlsx',header=None); d=d[d[0].astype(str).str.contains('HIIT|MICT')]; x=d[9].astype(float).to_numpy(); reduction=x-d[10].astype(float).to_numpy(); y=100*reduction/x; fixed=reduction.mean(); print('fixed',fixed,'correlation',pearsonr(y,100*fixed/x),'baseline correlation',pearsonr(x,y))
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#b0b0a8','grid.color':'#ddddda'})
fig,(a,b)=plt.subplots(1,2,figsize=(10,4.2),gridspec_kw={'width_ratios':[1.12,1]}); fig.subplots_adjust(left=.19,right=.98,bottom=.16,top=.9,wspace=.34)
for i,o in enumerate(['BF_absolute','BW_absolute','BF_relative']):
    for m,offset,marker,color,face,label in [('ridge',.13,'o','black','black','Ridge'),('RF',-.13,'D','#555555','white','Random forest'),('ratio',.39,'^','#237da1','#237da1','Ratio benchmark')]:
        q=reg[(reg.outcome==o)&(reg.model==m)]
        if q.empty: continue
        q=q.iloc[0]; a.errorbar(q.R2,2-i+offset,xerr=[[q.R2-q.R2_low],[q.R2_high-q.R2]],fmt=marker,color=color,mfc=face,capsize=3,label=label if (i==0 or m=='ratio') else None)
a.axvline(0,color='#666666',ls='--',lw=1); a.set_yticks([2,1,0],['ΔBF% (absolute)','ΔBody weight','BF% reduction\n(relative, %)']); a.set(xlabel='Out-of-sample R² (nested CV)',ylim=(-.4,2.5),xlim=(-.32,.68)); a.grid(axis='x'); a.legend(loc='upper right',fontsize=8,frameon=False); a.set_title('A',loc='left',fontweight='bold')
for name,c,m in [('HIIT','#2878d0','o'),('MICT','#e66b32','s')]:
    ix=d[0].astype(str).str.contains(name).to_numpy(); b.scatter(x[ix],y[ix],c=c,marker=m,s=25,label=name)
xx=np.linspace(x.min(),x.max(),200); b.plot(xx,100*fixed/xx,'k--',lw=1.5); b.set(xlabel='Baseline body fat (%)',ylabel='Relative BF% reduction (%)'); b.grid(); b.set_axisbelow(True); b.legend(loc='upper right',frameon=False,fontsize=9); b.set_title('B',loc='left',fontweight='bold'); b.text(.03,.03,f'Dashed: expected if everyone lost\nthe mean {fixed:.2f} BF percentage points',transform=b.transAxes,fontsize=8,bbox=dict(facecolor='white',alpha=.8,edgecolor='none'))
fig.savefig(root/'generated_figures'/'FigureS5_regression.png',dpi=600,bbox_inches='tight'); fig.savefig(root/'generated_figures'/'FigureS5_regression.svg',bbox_inches='tight')
