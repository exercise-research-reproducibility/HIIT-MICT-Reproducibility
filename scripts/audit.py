import numpy as np,pandas as pd
from scipy import stats,integrate
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score,adjusted_rand_score
from pathlib import Path
P=Path(__file__).resolve().parents[1]
OUT=P/'generated_statistics'
OUT.mkdir(exist_ok=True)
x=pd.read_excel(P/'data/original_dataset.xlsx',header=None); x=x[x[0].astype(str).str.match('HIIT|MICT|Control')]; g=x[0].str.split().str[0].to_numpy(); groups=['HIIT','MICT','Control']; rng=np.random.default_rng(42)
rows=[]; changes=[]; anc=[]; pairs=[]; assumptions=[]; bay=[]
for name,a,b in [('BW',5,6),('BF',9,10),('SKF',11,12),('SMM',7,8),('RHR',13,15)]:
 pre=x[a].astype(float).to_numpy();post=x[b].astype(float).to_numpy(); d=post-pre; changes.append(d); f,p=stats.f_oneway(*[d[g==k] for k in groups]); print(name,'change ANOVA',f,p)
 for k in groups:
  ix=g==k; rel=-100*d[ix]/pre[ix]; rows.append([name,k,*[v for z in [pre[ix],post[ix],d[ix],rel] for v in [z.mean(),z.std(ddof=1)]]])
 df=pd.DataFrame({'post':post,'pre':pre-pre.mean(),'g':g});m=smf.ols('post~pre+C(g)',df).fit(); m0=smf.ols('post~pre',df).fit(); f,p,_=m.compare_f_test(m0); inter=smf.ols('post~pre*C(g)',df).fit(); fi,pi,_=inter.compare_f_test(m); assumptions.append([name,pi,stats.shapiro(m.resid).pvalue,stats.levene(*[m.resid[g==k] for k in groups]).pvalue]); design=np.array([[1,1,0,0],[1,0,1,0],[1,0,0,0]]) # actual order Control reference, HIIT, MICT, pre
 for k,v in zip(groups,design):
  t=m.t_test(v);anc.append([name,k,float(t.effect[0]),*t.conf_int()[0],f,p,2*f/(2*f+56)])
 for i,j in [(0,2),(1,2),(0,1)]:
  t=m.t_test(design[i]-design[j]); u=d[g==groups[i]];v=d[g==groups[j]]; diff=u.mean()-v.mean(); se=np.sqrt(u.var(ddof=1)/20+v.var(ddof=1)/20); dfw=(u.var(ddof=1)/20+v.var(ddof=1)/20)**2/((u.var(ddof=1)/20)**2/19+(v.var(ddof=1)/20)**2/19); ci=stats.t.ppf(.975,dfw)*se; pooled=np.sqrt((u.var(ddof=1)+v.var(ddof=1))/2); hg=diff/pooled*(1-3/151); pairs.append([name,groups[i]+'-'+groups[j],float(t.effect[0]),*t.conf_int()[0],float(t.pvalue),diff,diff-ci,diff+ci,hg])
 u=d[g=='HIIT'];v=d[g=='MICT']; draws=[]
 for z in [u,v]:
  var=19*z.var(ddof=1)/rng.chisquare(19,200000);draws.append(rng.normal(z.mean(),np.sqrt(var/20)))
 q=draws[0]-draws[1]; s=np.sqrt((pre[g=='HIIT'].var(ddof=1)+pre[g=='MICT'].var(ddof=1))/2); qs=np.sort(q); n=int(.95*len(q)); i=np.argmin(qs[n:]-qs[:-n]); t=stats.ttest_ind(u,v).statistic; r=2**-.5; bf10=integrate.quad(lambda delta: stats.nct.pdf(t,38,delta*np.sqrt(10))*stats.cauchy.pdf(delta,scale=r),-30,30)[0]/stats.t.pdf(t,38); bay.append([name,q.mean(),qs[i],qs[i+n],s,*[np.mean(abs(q)<=z*s) for z in [.1,.2,.3]],1/bf10])
for data,cols,name in [(rows,['outcome','group','pre_mean','pre_sd','post_mean','post_sd','change_mean','change_sd','relative_mean','relative_sd'],'descriptive'),(anc,['outcome','group','adjusted','lo','hi','F','p','eta'],'ancova'),(pairs,['outcome','comparison','adjusted_diff','lo','hi','p','change_diff','change_lo','change_hi','hedges_g'],'pairs'),(assumptions,['outcome','interaction_p','shapiro_p','levene_p'],'assumptions'),(bay,['outcome','mean','HDI_lo','HDI_hi','baseline_SD','ROPE_01','ROPE_02','ROPE_03','BF01'],'bayes')]:
 df=pd.DataFrame(data,columns=cols);df.to_csv(OUT/f'audit_{name}.csv',index=False);print(name,df.to_string(index=False))
Y=x[[13,14,15]].astype(float).to_numpy(); Z=Y-Y.mean(1,keepdims=True); grand=Z.mean(0); ssb=sum(20*np.sum((Z[g==k].mean(0)-grand)**2) for k in groups); sse=sum(np.sum((Z[g==k]-Z[g==k].mean(0))**2) for k in groups); f=ssb/4/(sse/114); print('RHR interaction',f,stats.f.sf(f,4,114),ssb/(ssb+sse));
X=StandardScaler().fit_transform(np.array(changes).T); pca=PCA().fit(X); S=pca.transform(X); print('PCA',pca.explained_variance_ratio_,pca.components_); 
for k in range(2,6):
 lab=KMeans(n_clusters=k,n_init=10,random_state=42).fit_predict(X);print('cluster',k,silhouette_score(X,lab),adjusted_rand_score(g!='Control',lab))
ix=g!='Control'; A=StandardScaler().fit_transform(np.array(changes).T[ix]);lab=KMeans(n_clusters=2,n_init=10,random_state=42).fit_predict(A);print('active',silhouette_score(A,lab),adjusted_rand_score(g[ix],lab)); V=S[ix,:2]; yy=g[ix]=='HIIT';dist=lambda y:np.linalg.norm(V[y].mean(0)-V[~y].mean(0)); obs=dist(yy); rng=np.random.default_rng(42); print('centroid',obs,(1+sum(dist(rng.permutation(yy))>=obs for _ in range(5000)))/5001)
