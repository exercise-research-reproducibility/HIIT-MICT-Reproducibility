from pathlib import Path
import numpy as np,pandas as pd,matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score,adjusted_rand_score
from scipy.stats import chi2
root=Path(__file__).resolve().parents[1]
(Path(__file__).resolve().parents[1]/'generated_figures').mkdir(exist_ok=True)
d=pd.read_excel(root/'data/original_dataset.xlsx',header=None); d=d[d[0].astype(str).str.contains('HIIT|MICT|Control',case=False)].copy(); g=np.select([d[0].str.contains('HIIT'),d[0].str.contains('MICT')],['HIIT','MICT'],default='Control'); print(pd.Series(g).value_counts()); assert len(d)==60
X=np.column_stack([d[b].astype(float)-d[a].astype(float) for a,b in [(5,6),(9,10),(11,12),(7,8),(13,15)]]); Z=StandardScaler().fit_transform(X); p=PCA().fit(Z); S=p.transform(Z); L=p.components_.T.copy(); signs=np.array([np.sign(L[:,0].sum()),np.sign(L[3,1])]); S=S[:,:2]*signs; L=L[:,:2]*signs; v=p.explained_variance_ratio_*100; print('variance',v,'loadings',L)
a=g!='Control'; print('silhouettes',[(k,silhouette_score(Z,KMeans(n_clusters=k,n_init=10,random_state=42).fit_predict(Z))) for k in range(2,6)]); c=KMeans(n_clusters=2,n_init=10,random_state=42).fit_predict(Z); print('ARI',adjusted_rand_score(a,c)); za=StandardScaler().fit_transform(X[a]); c=KMeans(n_clusters=2,n_init=10,random_state=42).fit_predict(za); print('active',silhouette_score(za,c),adjusted_rand_score(g[a],c)); t=S[a]; y=g[a]=='HIIT'; dist=lambda m:np.linalg.norm(t[m].mean(0)-t[~m].mean(0)); obs=dist(y); rng=np.random.default_rng(42); null=np.array([dist(rng.permutation(y)) for _ in range(5000)]); b=int(np.sum(null>=obs)); pd.DataFrame({'distance':null}).to_csv(root/'generated_figures'/'centroid_null.csv',index=False); pd.DataFrame([dict(distance=obs,b=b,p=(b+1)/5001)]).to_csv(root/'generated_figures'/'centroid_summary.csv',index=False); print('centroid',obs,b,(b+1)/5001)
fig,(ax,bx)=plt.subplots(1,2,figsize=(9,4),gridspec_kw={'width_ratios':[1.45,1]});
for name,color,marker in [('HIIT','#2879d5','o'),('MICT','#ed682c','s'),('Control','#858580','^')]:
 q=S[g==name]; cov=np.cov(q.T); vals,vec=np.linalg.eigh(cov); order=vals.argsort()[::-1]; vals=vals[order]; vec=vec[:,order]; angle=np.degrees(np.arctan2(vec[1,0],vec[0,0])); w,h=2*np.sqrt(vals*chi2.ppf(.95,2)); ax.add_patch(Ellipse(q.mean(0),w,h,angle=angle,facecolor=color,edgecolor=color,alpha=.10)); ax.add_patch(Ellipse(q.mean(0),w,h,angle=angle,fill=False,edgecolor=color,lw=1.2)); ax.scatter(*q.T,c=color,marker=marker,s=30,edgecolors='white',linewidths=.5,label=name,zorder=3)
ax.autoscale_view(); ax.axhline(0,color='.7',lw=.7);ax.axvline(0,color='.7',lw=.7);ax.set_xlabel(f'PC1 ({v[0]:.1f}%): overall change magnitude');ax.set_ylabel(f'PC2 ({v[1]:.1f}%): muscle-mass contrast');ax.legend(frameon=False,loc='upper right'); ax.text(.98,.02,'← larger reductions',transform=ax.transAxes,ha='right',fontsize=8,color='.3'); yy=np.arange(5); bx.barh(yy-.18,L[:,0],.36,color='#111111',label='PC1');bx.barh(yy+.18,L[:,1],.36,color='#bdbdb2',label='PC2');bx.set_yticks(yy,['ΔBW','ΔBF%','ΔSKF','ΔSMM','ΔRHR']);bx.invert_yaxis();bx.axvline(0,color='.7',lw=.7);bx.set_xlabel('Loading');bx.legend(frameon=False,loc='lower right');
for a,label in [(ax,'A'),(bx,'B')]:
 a.set_axisbelow(True);a.grid(alpha=.25);a.spines[['top','right']].set_visible(False);a.set_title(label,loc='left',fontweight='bold')
fig.tight_layout();fig.savefig(root/'generated_figures'/'Figure7_revised.png',dpi=600,bbox_inches='tight');fig.savefig(root/'generated_figures'/'Figure7_revised.svg',bbox_inches='tight')
