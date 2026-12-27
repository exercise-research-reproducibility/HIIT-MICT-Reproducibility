"""Numerical reconstructions of the manuscript's descriptive figures."""
import os
os.environ['MPLBACKEND']='Agg'
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'generated_figures'; OUT.mkdir(exist_ok=True)
x=pd.read_excel(ROOT/'data/original_dataset.xlsx',header=None)
x=x[x[0].astype(str).str.match(r'HIIT|MICT|Control')]
g=x[0].str.split().str[0].to_numpy()
groups=['HIIT','MICT','Control']; colors=['#377eb8','#e67e58','#4a9855']
base=lambda j: pd.to_numeric(x[j]).to_numpy(float)
changes=np.column_stack([base(b)-base(a) for a,b in [(5,6),(9,10),(11,12),(7,8),(13,15)]])
labels=['Body weight (kg)','Body fat (pp)','Sum of skinfolds (mm)','Skeletal muscle mass (kg)','Resting heart rate (bpm)']
def save(fig,name):
    fig.tight_layout()
    for ext in ['png','svg']:
        fig.savefig(OUT/f'{name}.{ext}',dpi=400,bbox_inches='tight')
    plt.close(fig)
def summary(a):
    return a.mean(0),stats.t.ppf(.975,len(a)-1)*a.std(axis=0,ddof=1)/np.sqrt(len(a))
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
# Main Figure 2: resting heart rate by time.
fig,ax=plt.subplots(figsize=(7.0,4.0))
Y=np.column_stack([base(j) for j in [13,14,15]])
for i,k in enumerate(groups):
    mu,ci=summary(Y[g==k])
    ax.errorbar(np.arange(3)+(i-1)*.025,mu,yerr=ci,marker=['o','s','^'][i],capsize=4,color=colors[i],label=k)
ax.set_xticks(range(3),['Baseline','Week 4','Week 8'])
ax.set_ylabel('Resting heart rate (bpm)');ax.legend(frameon=False);ax.grid(axis='y',alpha=.25)
save(fig,'Figure2_RHR')
# Supplementary Figure S1: absolute adiposity-related changes.
fig,ax=plt.subplots(figsize=(8,4))
for i,k in enumerate(groups):
    mu,ci=summary(changes[g==k,:3])
    ax.bar(np.arange(3)+(i-1)*.25,mu,.25,yerr=ci,capsize=3,color=colors[i],alpha=.75,label=k)
ax.set_xticks(range(3),labels[:3]);ax.set_ylabel('Mean pre-to-post change');ax.axhline(0,color='.45',lw=.8);ax.legend(frameon=False)
save(fig,'FigureS1_adiposity')
# Supplementary Figure S2: min-max whiskers; individual relative reductions.
fig,ax=plt.subplots(figsize=(7,4.0))
r=-100*changes[:,1]/base(9)
ax.boxplot([r[g==k] for k in groups],whis=(0,100),tick_labels=[f'{k}\n(n = 20)' for k in groups])
ax.axhline(0,ls='--',color='.45',lw=.8);ax.set_ylabel('Relative reduction in body fat (%)')
save(fig,'FigureS2_relative_BF')
# Supplementary Figure S3: individual changes, deterministic horizontal displacement for ties.
fig,axes=plt.subplots(2,3,figsize=(11,6.2))
for j,ax in enumerate(axes.flat[:5]):
    for i,k in enumerate(groups):
        v=changes[g==k,j]
        for val in np.unique(v):
            n=int((v==val).sum())
            offset=np.linspace(-.19,.13,n) if n>1 else np.array([-.03])
            ax.scatter(i+offset,np.repeat(val,n),s=16,color=colors[i],alpha=.9)
        mu,ci=summary(v)
        ax.errorbar(i+.25,mu,yerr=ci,fmt='D',ms=4,capsize=3,color='black')
    ax.axhline(0,color='.55',lw=.8,ls='--')
    ax.set_xticks(range(3),groups);ax.set_ylabel('Post − pre');ax.set_title(f'({chr(65+j)}) {labels[j]}',fontsize=10)
axes.flat[5].set_visible(False)
save(fig,'FigureS3_individual_changes')
