"""Reproduce the three 1,000-permutation ridge tests efficiently.

The outer splits are stratified by assigned group; the same splits are used
for all outcome permutations. A scaler is fitted once per outer training
fold. The SVD-based PRESS formula is exact for leave-one-out MSE with an
unpenalized intercept and fixed outer-fold standardization.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'generated_permutations'
OUT.mkdir(exist_ok=True)
data=pd.read_excel(ROOT/'data/original_dataset.xlsx',header=None)
data=data[data[0].astype(str).str.match(r'HIIT|MICT')].copy()
g=data[0].astype(str).str.startswith('HIIT').astype(int).to_numpy()
assert len(g)==40 and np.array_equal(np.bincount(g),[20,20])
base=lambda j: pd.to_numeric(data[j]).to_numpy(float)
X=np.column_stack([g,base(3),base(5)/(base(4)/100)**2,base(9),base(7),base(13)])
Y=np.column_stack([base(10)-base(9),base(6)-base(5),-100*(base(10)-base(9))/base(9)])
B=1000
Yall=np.stack([Y]+[Y[np.random.default_rng(42+20000+i).permutation(len(Y))] for i in range(B)],axis=1).reshape(40,-1)
preds=np.empty((10,40,Yall.shape[1]))
alphas=np.logspace(-3,3,40)
for i,(tr,te) in enumerate(RepeatedStratifiedKFold(n_splits=5,n_repeats=10,random_state=42).split(X,g)):
    sc=StandardScaler().fit(X[tr]); x=sc.transform(X[tr]); xt=sc.transform(X[te])
    U,s,vt=np.linalg.svd(x,full_matrices=False)
    y=Yall[tr]; ym=y.mean(0); yc=y-ym; Uy=U.T@yc
    factors=s[None,:]**2/(s[None,:]**2+alphas[:,None])
    hat=1/len(tr)+factors@(U**2).T
    pred=np.einsum('nk,ak,kb->anb',U,factors,Uy,optimize=True)
    loo=((yc[None,:,:]-pred)/(1-hat[:,:,None]))**2
    best=loo.mean(1).argmin(0)
    weights=(s[None,:]/(s[None,:]**2+alphas[:,None]))[best].T
    preds[i//5,te]=xt@vt.T@(weights*Uy)+ym
    # Compare exact PRESS/SVD predictions for all observed outcomes with the
    # standard RidgeCV implementation at every outer fold.
    for j in range(3):
        model=RidgeCV(alphas=alphas,scoring='neg_mean_squared_error').fit(x,y[:,j])
        np.testing.assert_allclose(preds[i//5,te,j],model.predict(xt),rtol=1e-8,atol=1e-8)
    if i%10==9:
        print(f'Completed {i+1}/50 outer folds',flush=True)
r2=(1-((preds-Yall[None,:,:])**2).sum(1)/((Yall-Yall.mean(0))**2).sum(0)).mean(0).reshape(B+1,3)
result=[]
for j,name in enumerate(['BF_absolute','BW_absolute','BF_relative']):
    null=r2[1:,j]
    observed=r2[0,j]
    b=int(np.sum(null>=observed))
    np.save(OUT/f'{name}_ridge_null.npy',null)
    pd.DataFrame({'permutation':np.arange(1,B+1),'mean_R2':null}).to_csv(OUT/f'{name}_ridge_null.csv',index=False)
    result.append(dict(outcome=name,observed_mean_R2=observed,B=B,b=b,p=(b+1)/(B+1)))
pd.DataFrame(result).to_csv(OUT/'ridge_permutation_summary.csv',index=False)
print(pd.DataFrame(result).to_string(index=False))
