"""Reproduce RHR interaction, sphericity and ANCOVA diagnostics."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
P=Path(__file__).resolve().parents[1]
O=P/'generated_statistics'; O.mkdir(exist_ok=True)
x=pd.read_excel(P/'data/original_dataset.xlsx',header=None)
x=x[x[0].astype(str).str.match('HIIT|MICT|Control')]
g=x[0].str.split().str[0].to_numpy(); groups=['HIIT','MICT','Control']
Y=x[[13,14,15]].astype(float).to_numpy(); Z=Y-Y.mean(1,keepdims=True)
ssb=sum(sum(g==k)*np.sum((Z[g==k].mean(0)-Z.mean(0))**2) for k in groups)
sse=sum(np.sum((Z[g==k]-Z[g==k].mean(0))**2) for k in groups)
f=ssb/4/(sse/114)
pd.DataFrame([dict(F=f,df1=4,df2=114,p=stats.f.sf(f,4,114),partial_eta2=ssb/(ssb+sse))]).to_csv(O/'rhr_interaction.csv',index=False)
Q=np.array([[1,-1,0],[1,1,-2]])/np.sqrt([[2],[6]])
rows=[]
for name,cov,n in [('pooled',sum(np.cov(Y[g==k].T)*19 for k in groups)/57,58)]+[(k,np.cov(Y[g==k].T),20) for k in groups]:
 e=np.linalg.eigvalsh(Q@cov@Q.T); w=np.prod(e)/e.mean()**2; z=-(n-2)*np.log(w); gg=e.sum()**2/(2*(e**2).sum()); hf=min(1,(n*2*gg-2)/(2*(n-1-2*gg)))
 rows.append(dict(group=name,W=w,chi2=z,df=2,p=stats.chi2.sf(z,2),GG=gg,HF=hf))
pd.DataFrame(rows).to_csv(O/'rhr_sphericity.csv',index=False)
df=pd.DataFrame(dict(g=g,pre=Y[:,0]-Y[:,0].mean(),post=Y[:,2])); m=smf.ols('post~pre+C(g)',df).fit(); i=smf.ols('post~pre*C(g)',df).fit(); f,p,_=m.compare_f_test(smf.ols('post~pre',df).fit()); fi,pi,_=i.compare_f_test(m); sw=stats.shapiro(m.resid); lv=stats.levene(*[m.resid[g==k] for k in groups]);
pd.DataFrame([dict(F=f,p=p,partial_eta2=2*f/(2*f+56),slope=m.params['pre'],slope_SE=m.bse['pre'],interaction_F=fi,interaction_p=pi,HIIT_slope=i.params['pre']+i.params['pre:C(g)[T.HIIT]'],MICT_slope=i.params['pre']+i.params['pre:C(g)[T.MICT]'],Control_slope=i.params['pre'],Shapiro_W=sw.statistic,Shapiro_p=sw.pvalue,Levene_F=lv.statistic,Levene_p=lv.pvalue)]).to_csv(O/'rhr_ancova_diagnostics.csv',index=False)
rows=[]
for name,model,c in [('common',m,[0,1,-1,0]),('HC3',m.get_robustcov_results(cov_type='HC3'),[0,1,-1,0]),('separate',i,[0,1,-1,0,0,0])]:
 t=model.t_test(c); rows.append(dict(model=name,difference=float(t.effect[0]),low=t.conf_int()[0,0],high=t.conf_int()[0,1]))
pd.DataFrame(rows).to_csv(O/'rhr_sensitivity.csv',index=False)
