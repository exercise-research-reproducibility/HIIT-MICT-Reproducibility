import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[k]='1'
from pathlib import Path
from auc_grid import auc_exceedances
import numpy as np, pandas as pd, sklearn, scipy, sys, hashlib
from joblib import Parallel, delayed
from sklearn.model_selection import RepeatedStratifiedKFold, KFold, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, roc_curve, r2_score, mean_absolute_error
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'ML_Audit_Results'
SEED=42; JOBS=min(12,os.cpu_count() or 1); B=1000; R=50; RR=10
SETS={1:[0,1,2],2:[0,1,2,3],3:[0,1,2,3,4],4:[4]}
NAMES=['dBW','dBF','dSKF','dSMM','dRHR']
def load(file,gcol):
 d=pd.read_excel(file,header=None); g=d[gcol].astype(str); d=d[g.str.contains('HIIT|MICT|Control',regex=True,case=False)].copy(); g=d[gcol].astype(str); group=np.where(g.str.contains('HIIT'), 'HIIT',np.where(g.str.contains('MICT'),'MICT','Control')); x=np.column_stack([(pd.to_numeric(d[b])-pd.to_numeric(d[a])).to_numpy() for a,b in [(5,6),(9,10),(11,12),(7,8),(13,15)]]); assert np.isfinite(x).all(); return d,group,x

def folds(x,y,r): return list(RepeatedStratifiedKFold(n_splits=5,n_repeats=r,random_state=SEED).split(x,y))
def classify(x,y,split,kind,param):
 p=np.full((len(split)//5,len(y)),np.nan)
 for i,(tr,te) in enumerate(split):
  m=make_pipeline(StandardScaler(),LogisticRegression(C=param,solver='lbfgs',max_iter=1000)) if kind=='LR' else RandomForestClassifier(n_estimators=200,min_samples_leaf=param,max_features='sqrt',random_state=SEED,n_jobs=1)
  m.fit(x[tr],y[tr]); p[i//5,te]=m.predict_proba(x[te])[:,1]
 assert np.isfinite(p).all(); return p

def perm_class(x,y,i):
 yp=np.random.default_rng(SEED+10000+i).permutation(y); p=classify(x,yp,folds(x,yp,R),'LR',1); return roc_auc_score(yp,p.mean(0))
def summary(p,y):
 a=p.mean(0); reps=np.array([roc_auc_score(y,z) for z in p]); rng=np.random.default_rng(SEED); u=rng.choice(a[y==1],(2000,sum(y==1))); v=rng.choice(a[y==0],(2000,sum(y==0))); boot=((u[:,:,None]>v[:,None,:])+.5*(u[:,:,None]==v[:,None,:])).mean((1,2)); return dict(AUC=roc_auc_score(y,a),mean=reps.mean(),SD=reps.std(ddof=1),minimum=reps.min(),maximum=reps.max(),CI_low=np.quantile(boot,.025),CI_high=np.quantile(boot,.975))
def save_oof(path,p,ids,y):
 df=pd.DataFrame(p.T,columns=[f'repeat_{i+1}' for i in range(len(p))]); df.insert(0,'participant',ids); df.insert(1,'HIIT',y); df['average']=p.mean(0); df.to_csv(path,index=False)
def regression(x,y,split,kind,ratio_base=None):
 p=np.full((len(split)//5,len(y)),np.nan)
 for i,(tr,te) in enumerate(split):
  if kind=='null': pred=np.repeat(y[tr].mean(),len(te))
  elif kind=='ratio': pred=np.mean(y[tr]*ratio_base[tr]/100)*100/ratio_base[te]
  elif kind=='ridge':
   sc=StandardScaler().fit(x[tr]); m=RidgeCV(alphas=np.logspace(-3,3,40),scoring='neg_mean_squared_error').fit(sc.transform(x[tr]),y[tr]); pred=m.predict(sc.transform(x[te]))
  else:
   m=GridSearchCV(RandomForestRegressor(n_estimators=100,random_state=SEED,n_jobs=1),{'min_samples_leaf':[3,8],'max_features':[.5,1.]},cv=KFold(4,shuffle=True,random_state=SEED),scoring='neg_mean_squared_error',n_jobs=1).fit(x[tr],y[tr]); pred=m.predict(x[te])
  p[i//5,te]=pred
 assert np.isfinite(p).all(); return p

def perm_reg(x,y,split,i):
 yp=np.random.default_rng(SEED+20000+i).permutation(y); p=regression(x,yp,split,'ridge'); return np.mean([r2_score(yp,z) for z in p])
def main():
 OUT.mkdir(exist_ok=True); rows=[]; sens=[]; reg=[]
 for name,file,gcol in [('adolescent','data/original_dataset.xlsx',0)]:
  path=ROOT/file; d,g,x=load(path,gcol); print(name,hashlib.sha256(path.read_bytes()).hexdigest(),flush=True); ix=g!='Control'; d=d.loc[ix]; x=x[ix]; y=(g[ix]=='HIIT').astype(int); assert np.array_equal(np.bincount(y),[20,20]); ids=d[1].to_numpy(); split=folds(x,y,R); pd.DataFrame(x,columns=NAMES).assign(participant=ids,HIIT=y).to_csv(OUT/f'{name}_inputs.csv',index=False); pd.DataFrame([(i//5+1,i%5+1,ids[j],int(y[j])) for i,(_,te) in enumerate(split) for j in te],columns=['repeat','fold','participant','HIIT']).to_csv(OUT/f'{name}_folds.csv',index=False)
  print('Empirical AUC',roc_auc_score(y,-x[:,4]),flush=True)
  fig,ax=plt.subplots()
  for s,cols in SETS.items():
   z=x[:,cols]
   for kind,params in [('LR',[.01,.1,1,10,100]),('RF',[1,3,5,10])]:
    for param in params:
     p=classify(z,y,split,kind,param); result=dict(dataset=name,set=s,model=kind,param=param,**summary(p,y)); sens.append(result.copy()); pd.DataFrame(sens).to_csv(OUT/'sensitivity.csv',index=False)
     if param==(1 if kind=='LR' else 3):
      save_oof(OUT/f'{name}_{kind}_{s}_oof.csv',p,ids,y); result['permutation_p']=np.nan
      if kind=='LR':
       null=Parallel(n_jobs=JOBS,verbose=5)(delayed(perm_class)(z,y,i) for i in range(B)); np.save(OUT/f'{name}_LR_{s}_null.npy',null); result['permutation_b']=auc_exceedances(null,result['AUC'],int(y.sum()),int((y==0).sum())); result['permutation_p']=(1+result['permutation_b'])/(B+1); pd.DataFrame({'permutation':np.arange(1,B+1),'AUC':null}).to_csv(OUT/f'{name}_LR_{s}_null.csv',index=False)
      rows.append(result); pd.DataFrame(rows).to_csv(OUT/'classification.csv',index=False); fpr,tpr,_=roc_curve(y,p.mean(0)); ax.plot(fpr,tpr,label=f'{kind} S{s}: {result["AUC"]:.3f}'); print(result,flush=True)
  ax.plot([0,1],[0,1],'--'); ax.set(xlabel='False positive rate',ylabel='True positive rate'); ax.legend(); fig.savefig(OUT/f'{name}_ROC.png',dpi=300); plt.close(fig)
  if name!='adolescent': continue
  base=lambda j: pd.to_numeric(d[j]).to_numpy(float)
  X=np.column_stack([y,base(3),base(5)/(base(4)/100)**2,base(9),base(7),base(13)]); split=folds(X,y,RR)
  for outcome,target in [('BF_absolute',x[:,1]),('BW_absolute',x[:,0]),('BF_relative',-100*x[:,1]/base(9))]:
   for kind in ['null','ridge','RF']+(['ratio'] if outcome=='BF_relative' else []):
    p=regression(X,target,split,kind,base(9)); r=np.array([r2_score(target,z) for z in p]); a=np.array([mean_absolute_error(target,z) for z in p]); row=dict(outcome=outcome,model=kind,R2=r.mean(),R2_low=np.quantile(r,.025),R2_high=np.quantile(r,.975),MAE=a.mean(),MAE_low=np.quantile(a,.025),MAE_high=np.quantile(a,.975)); df=pd.DataFrame(p.T); df.insert(0,'participant',ids); df['observed']=target; df.to_csv(OUT/f'{outcome}_{kind}_oof.csv',index=False)
    if kind=='ridge':
     null=Parallel(n_jobs=JOBS,verbose=5)(delayed(perm_reg)(X,target,split,i) for i in range(B)); np.save(OUT/f'{outcome}_ridge_null.npy',null); row['b']=int(np.sum(np.array(null)>=r.mean())); row['p']=(1+row['b'])/(B+1); pd.DataFrame({'permutation':np.arange(1,B+1),'mean_R2':null}).to_csv(OUT/f'{outcome}_ridge_null.csv',index=False)
    reg.append(row); pd.DataFrame(reg).to_csv(OUT/'regression.csv',index=False); print(row,flush=True)
 print('Finished',flush=True)
if __name__=='__main__':
 from multiprocessing import freeze_support
 freeze_support(); main()
