"""Recalculate reported ML metrics from archived OOF predictions and nulls."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score,r2_score,mean_absolute_error
from sklearn.model_selection import RepeatedStratifiedKFold
from auc_grid import auc_exceedances
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'generated_statistics'; OUT.mkdir(exist_ok=True)
data=pd.read_excel(ROOT/'data/original_dataset.xlsx',header=None)
data=data[data[0].astype(str).str.match(r'HIIT|MICT')].copy()
g=data[0].astype(str).str.startswith('HIIT').astype(int).to_numpy()
ids=data[1].astype(int).to_numpy()
base=lambda j: pd.to_numeric(data[j]).to_numpy(float)
X=np.column_stack([base(b)-base(a) for a,b in [(5,6),(9,10),(11,12),(7,8),(13,15)]])
inputs=pd.read_csv(ROOT/'data/adolescent_inputs.csv')
np.testing.assert_array_equal(inputs.participant,ids)
np.testing.assert_array_equal(inputs.HIIT,g)
np.testing.assert_allclose(inputs[['dBW','dBF','dSKF','dSMM','dRHR']],X)
folds=pd.read_csv(ROOT/'data/adolescent_folds.csv')
expected=pd.DataFrame([(i//5+1,i%5+1,ids[j],g[j])
                       for i,(_,te) in enumerate(RepeatedStratifiedKFold(n_splits=5,n_repeats=50,random_state=42).split(X,g))
                       for j in te],columns=['repeat','fold','participant','HIIT'])
pd.testing.assert_frame_equal(folds,expected,check_dtype=False)
class_df=pd.read_csv(ROOT/'results/classification.csv')
classification=[]
for row in class_df.itertuples():
    f=ROOT/f'oof_predictions/adolescent_{row.model}_{row.set}_oof.csv'
    o=pd.read_csv(f)
    np.testing.assert_array_equal(o.participant,ids)
    np.testing.assert_array_equal(o.HIIT,g)
    P=o[[f'repeat_{i}' for i in range(1,51)]].to_numpy().T
    assert np.isfinite(P).all()
    a=P.mean(0)
    np.testing.assert_allclose(a,o.average,atol=1e-12)
    auc=roc_auc_score(g,a)
    reps=np.array([roc_auc_score(g,z) for z in P])
    rng=np.random.default_rng(42)
    u=rng.choice(a[g==1],(2000,20)); v=rng.choice(a[g==0],(2000,20))
    boot=((u[:,:,None]>v[:,None,:])+.5*(u[:,:,None]==v[:,None,:])).mean((1,2))
    metrics=[auc,reps.mean(),reps.std(ddof=1),reps.min(),reps.max(),*np.quantile(boot,[.025,.975])]
    np.testing.assert_allclose(metrics,[row.AUC,row.mean,row.SD,row.minimum,row.maximum,row.CI_low,row.CI_high],atol=1e-10)
    p=b=np.nan
    if row.model=='LR':
        path=ROOT/f'permutation_results/adolescent_LR_{row.set}_null'
        null=np.load(str(path)+'.npy'); c=pd.read_csv(str(path)+'.csv')
        assert len(null)==1000
        np.testing.assert_allclose(null,c.AUC)
        b=auc_exceedances(null,auc)
        p=(b+1)/1001
        np.testing.assert_allclose(p,row.permutation_p)
    classification.append(dict(dataset='adolescent',set=row.set,model=row.model,param=row.param,
                               AUC=auc,mean=metrics[1],SD=metrics[2],minimum=metrics[3],
                               maximum=metrics[4],CI_low=metrics[5],CI_high=metrics[6],
                               permutation_b=b,permutation_p=p))
pd.DataFrame(classification).to_csv(OUT/'verified_classification.csv',index=False)
targets={'BF_absolute':X[:,1],'BW_absolute':X[:,0],'BF_relative':-100*X[:,1]/base(9)}
reg_df=pd.read_csv(ROOT/'results/regression.csv',keep_default_na=False,na_values=[''])
regression=[]; absolute_mae={}
for row in reg_df.itertuples():
    y=targets[row.outcome]
    p=pd.read_csv(ROOT/f'oof_predictions/{row.outcome}_{row.model}_oof.csv')
    np.testing.assert_array_equal(p.participant,ids)
    np.testing.assert_allclose(p.observed,y)
    P=p[[str(i) for i in range(10)]].to_numpy().T
    assert np.isfinite(P).all()
    r=np.array([r2_score(y,z) for z in P]);a=np.array([mean_absolute_error(y,z) for z in P])
    values=[r.mean(),*np.quantile(r,[.025,.975]),a.mean(),*np.quantile(a,[.025,.975])]
    np.testing.assert_allclose(values,[row.R2,row.R2_low,row.R2_high,row.MAE,row.MAE_low,row.MAE_high],atol=1e-10)
    pval=b=np.nan
    if row.model=='ridge':
        path=ROOT/f'permutation_results/{row.outcome}_ridge_null'
        null=np.load(str(path)+'.npy')
        csv=pd.read_csv(str(path)+'.csv')
        assert len(null)==1000
        np.testing.assert_allclose(null,csv.mean_R2)
        b=int(np.sum(null>=r.mean()))
        pval=(b+1)/1001
        np.testing.assert_allclose(pval,row.p)
    regression.append(dict(outcome=row.outcome,model=row.model,R2=values[0],R2_low=values[1],R2_high=values[2],
                           MAE=values[3],MAE_low=values[4],MAE_high=values[5],b=b,p=pval))
    absolute_mae[(row.outcome,row.model)]=a
pd.DataFrame(regression).to_csv(OUT/'verified_regression.csv',index=False)
paired=[]
ratio=absolute_mae[('BF_relative','ratio')]
for m in ('ridge','RF'):
    model=absolute_mae[('BF_relative',m)]
    difference=model-ratio
    lo,hi=np.quantile(difference,[.025,.975])
    paired.append(dict(model=m,mean_MAE_difference=difference.mean(),lo=lo,hi=hi,
                       relative_MAE_improvement_pct=100*(ratio.mean()-model.mean())/ratio.mean()))
pd.DataFrame(paired).to_csv(OUT/'verified_paired_MAE.csv',index=False)
fixed=-X[:,1].mean()
r=pearsonr(targets['BF_relative'],100*fixed/base(9)).statistic
pd.DataFrame([dict(fixed_absolute_reduction=fixed,correlation=r)]).to_csv(OUT/'verified_mathematical_coupling.csv',index=False)
print('Verified all archived OOF metrics, bootstrap intervals, empirical AUC null counts, ridge null counts and fold assignments.')
print(pd.DataFrame(classification)[['set','model','AUC','permutation_b','permutation_p']].to_string(index=False))
