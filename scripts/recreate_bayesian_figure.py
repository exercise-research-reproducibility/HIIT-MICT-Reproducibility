from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
P=Path(__file__).resolve().parents[1]
(Path(__file__).resolve().parents[1]/'generated_figures').mkdir(exist_ok=True)
x=pd.read_excel(P/'data/original_dataset.xlsx',header=None)
x=x[x[0].astype(str).str.match('HIIT|MICT|Control')]
g=x[0].str.split().str[0].to_numpy()
rng=np.random.default_rng(42)
audit=pd.read_csv(P/'results/audit_bayes.csv').set_index('outcome')
fig,axes=plt.subplots(1,5,figsize=(12.5,3.6))
for ax,(key,a,b,title) in zip(axes,[('BW',5,6,'Body weight (kg)'),('BF',9,10,'Body fat (pp)'),('SKF',11,12,'Skinfold measure (mm)'),('SMM',7,8,'Skeletal muscle mass (kg)'),('RHR',13,15,'Resting HR (beats/min)')]):
 pre=x[a].astype(float).to_numpy(); d=x[b].astype(float).to_numpy()-pre
 draws=[]
 for z in [d[g=='HIIT'],d[g=='MICT']]:
  var=19*z.var(ddof=1)/rng.chisquare(19,200000)
  draws.append(rng.normal(z.mean(),np.sqrt(var/20)))
 q=draws[0]-draws[1]; s=np.sqrt((pre[g=='HIIT'].var(ddof=1)+pre[g=='MICT'].var(ddof=1))/2); rope=.2*s
 qs=np.sort(q); n=int(.95*len(q)); i=np.argmin(qs[n:]-qs[:-n]); lo,hi=qs[i],qs[i+n]; prob=np.mean(abs(q)<=rope); row=audit.loc[key]
 assert np.allclose([q.mean(),lo,hi,s,prob],row[['mean','HDI_lo','HDI_hi','baseline_SD','ROPE_02']].to_numpy(float))
 left=min(np.quantile(q,.0005),-rope,0); right=max(np.quantile(q,.9995),rope,0); pad=.12*(right-left); grid=np.linspace(left-pad,right+pad,500); density=gaussian_kde(q)(grid); peak=density.max()
 ax.axvspan(-rope,rope,color='#deded7',zorder=0); ax.axvline(0,color='#777777',ls='--',lw=.9); ax.fill_between(grid,density,color='#87baf2',alpha=.35); ax.plot(grid,density,color='#287ee1',lw=1.6); ax.plot([lo,hi],[peak*.035]*2,color='black',lw=3,solid_capstyle='butt'); ax.set_ylim(0,peak*1.30); ax.set_xlim(grid[0],grid[-1]); ax.set_title(title,fontsize=10,pad=25); ax.text(.5,1.015,f'P(within ROPE) = {prob:.2f}\nBF$_{{01}}$ = {row.BF01:.2g}',transform=ax.transAxes,ha='center',va='bottom',fontsize=9); ax.set_xlabel('HIIT − MICT difference',fontsize=9); ax.set_yticks([]); ax.tick_params(axis='x',labelsize=9); ax.spines[['top','right','left']].set_visible(False); ax.spines['bottom'].set_color('#aaaaaa'); print(key,lo,hi,prob)
fig.subplots_adjust(left=.025,right=.99,bottom=.19,top=.76,wspace=.28)
fig.savefig(P/'generated_figures'/'Figure4_Bayesian.png',dpi=600,bbox_inches='tight'); fig.savefig(P/'generated_figures'/'Figure4_Bayesian.svg',bbox_inches='tight')
