"""Reproduce the conventional and Bayesian analyses in the revised manuscript.

OLS designs use Control as reference, outcome-specific grand-mean-centered
baseline, separate slopes for BF, and common slopes for other outcomes.
Sensitivity estimates and unadjusted 95% CIs are kept separate from Holm p values.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats, integrate
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'generated_statistics'
OUT.mkdir(exist_ok=True)
x=pd.read_excel(ROOT/'data/original_dataset.xlsx',header=None)
x=x[x[0].astype(str).str.match(r'HIIT|MICT|Control')].copy()
x.columns=['group','participant','rank','age','height','BW0','BW8','SMM0','SMM8',
           'BF0','BF8','SKF0','SKF8','RHR0','RHR4','RHR8','I65_1','I85_1',
           'I65_2','I85_2','I65_3','I85_3','M1','M2','M3']
x.group=x.group.str.split().str[0]
for col in x.columns[1:]:
    x[col]=pd.to_numeric(x[col],errors='coerce')
groups=['HIIT','MICT','Control']
g=x.group.to_numpy()
assert len(x)==60 and x.participant.nunique()==60
assert all(sum(g==k)==20 for k in groups)
assert x.iloc[:,3:16].notna().all().all()
x['BMI']=x.BW0/(x.height/100)**2
outcomes=['BW','BF','SKF','SMM','RHR']
for o in outcomes:
    x[o+'chg']=x[o+'8']-x[o+'0']
    x[o+'rel']=-100*x[o+'chg']/x[o+'0']

def save(rows,name):
    f=pd.DataFrame(rows)
    f.to_csv(OUT/f'audit_{name}.csv',index=False)
    return f

def holm(p):
    p=np.asarray(p,float)
    ix=np.argsort(p)
    q=np.empty_like(p)
    q[ix]=np.minimum(1,np.maximum.accumulate(p[ix]*(len(p)-np.arange(len(p)))))
    return q

def fit(X,y):
    # Small, full-rank OLS designs; covariance with n-p residual df.
    inv=np.linalg.inv(X.T@X)
    beta=inv@X.T@y
    residual=y-X@beta
    df=len(y)-X.shape[1]
    sse=residual@residual
    hat=np.sum((X@inv)*X,axis=1)
    hc3=inv@((X.T*(residual/(1-hat))**2)@X)@inv
    return dict(beta=beta,res=residual,df=df,sse=sse,V=inv*sse/df,HC3=hc3)

def contrast(model,c,robust=False):
    c=np.asarray(c,float)
    mu=c@model['beta']
    se=np.sqrt(c@(model['HC3'] if robust else model['V'])@c)
    t=mu/se
    z=stats.t.ppf(.975,model['df'])*se
    return dict(estimate=mu,lo=mu-z,hi=mu+z,t=t,df=model['df'],
                p=2*stats.t.sf(abs(t),model['df']))

def group_test(model,robust=False):
    # Joint H=0 and M=0 at mean baseline (and mean BMI, when included).
    C=np.zeros((2,len(model['beta'])))
    C[0,1]=C[1,2]=1
    mu=C@model['beta']
    V=C@(model['HC3'] if robust else model['V'])@C.T
    f=mu@np.linalg.solve(V,mu)/2
    return dict(F=f,df_num=2,df_den=model['df'],p=stats.f.sf(f,2,model['df']),
                eta=2*f/(2*f+model['df']))

def design_rows(dim,z=0):
    # Columns: intercept, HIIT, MICT, baseline, optional HIIT*baseline,
    # MICT*baseline, optional centered BMI.
    rows=np.zeros((3,dim))
    rows[:,0]=1; rows[0,1]=rows[1,2]=1
    rows[:,3]=z
    if dim>=6:
        rows[0,4]=z
        rows[1,5]=z
    return rows

pairs_idx=[(0,2),(1,2),(0,1)]
baseline=[]
for col in ['age','height','BW0','BMI','BF0','SKF0','SMM0','RHR0']:
    row={'variable':col}
    vv=[]
    for k in groups:
        a=x.loc[g==k,col].to_numpy()
        vv.append(a)
        row.update({k+'_mean':a.mean(),k+'_SD':a.std(ddof=1)})
    f,p=stats.f_oneway(*vv)
    baseline.append(dict(row,F=f,p=p))
save(baseline,'baseline')
descriptive=[]; assumptions=[]; ancova=[]; ancova_common=[]; allpairs=[]
sensitivity=[]; levels=[]; rm=[]; bayes=[]; relative=[]; training=[]; robust_primary=[]
rng=np.random.default_rng(42)  # preserves original Bayesian draw sequence
for o in outcomes:
    pre=x[o+'0'].to_numpy(); post=x[o+'8'].to_numpy()
    d=post-pre; rel=-100*d/pre
    z=pre-pre.mean()
    h=(g=='HIIT').astype(float); m=(g=='MICT').astype(float)
    X=np.column_stack([np.ones(len(z)),h,m,z])
    Xi=np.column_stack([X,z*h,z*m])
    bmi=x.BMI.to_numpy()-x.BMI.mean()
    a=fit(X,post); b=fit(Xi,post)
    primary=b if o=='BF' else a
    primX=Xi if o=='BF' else X
    adj=fit(np.column_stack([primX,bmi]),post)
    f_int=((a['sse']-b['sse'])/2)/(b['sse']/b['df'])
    # Assess residual assumptions for the primary model of each outcome.
    sh=stats.shapiro(primary['res'])
    lev=stats.levene(*[primary['res'][g==k] for k in groups],center='median')
    assumptions.append(dict(outcome=o,common_slope=a['beta'][3],slope_SE=np.sqrt(a['V'][3,3]),
                            interaction_F=f_int,interaction_df_num=2,interaction_df_den=b['df'],
                            interaction_p=stats.f.sf(f_int,2,b['df']),
                            HIIT_slope=b['beta'][3]+b['beta'][4],
                            MICT_slope=b['beta'][3]+b['beta'][5],Control_slope=b['beta'][3],
                            shapiro_W=sh.statistic,shapiro_p=sh.pvalue,
                            levene_F=lev.statistic,levene_p=lev.pvalue))
    for k in groups:
        mask=g==k
        row=dict(outcome=o,group=k)
        for label,arr in [('pre',pre),('post',post),('change',d),('relative',rel)]:
            row.update({label+'_mean':arr[mask].mean(),label+'_sd':arr[mask].std(ddof=1)})
        if o=='RHR':
            mid=x.loc[mask,'RHR4']
            row.update(mid_mean=mid.mean(),mid_sd=mid.std(ddof=1))
        descriptive.append(row)
        if o=='BF':
            q=np.quantile(rel[mask],[0,.25,.5,.75,1])
            relative.append(dict(group=k,mean=rel[mask].mean(),sd=rel[mask].std(ddof=1),
                                 min=q[0],Q1=q[1],median=q[2],Q3=q[3],max=q[4]))
    for model,dest,label in [(primary,ancova,'separate' if o=='BF' else 'common'),(a,ancova_common,'common')]:
        gt=group_test(model)
        rows=design_rows(len(model['beta']))
        for k,r in zip(groups,rows):
            t=contrast(model,r)
            dest.append(dict(outcome=o,group=k,model=label,adjusted=t['estimate'],lo=t['lo'],hi=t['hi'],**gt))
    design=design_rows(len(primary['beta']))
    for i,j in pairs_idx:
        name=groups[i]+'-'+groups[j]
        c=contrast(primary,design[i]-design[j])
        r=contrast(primary,design[i]-design[j],True)
        robust_primary.append(dict(outcome=o,comparison=name,**r))
        u,v=d[g==groups[i]],d[g==groups[j]]
        welch=stats.ttest_ind(u,v,equal_var=False)
        ci=welch.confidence_interval()
        diff=u.mean()-v.mean()
        n=len(u)+len(v); df=n-2
        pooled=np.sqrt(((len(u)-1)*u.var(ddof=1)+(len(v)-1)*v.var(ddof=1))/df)
        hg=(1-3/(4*df-1))*diff/pooled
        gse=np.sqrt(n/(len(u)*len(v))+hg*hg/(2*df))
        allpairs.append(dict(outcome=o,comparison=name,model='separate' if o=='BF' else 'common',
                             adjusted_diff=c['estimate'],lo=c['lo'],hi=c['hi'],t=c['t'],df=c['df'],p=c['p'],
                             change_diff=diff,change_lo=ci.low,change_hi=ci.high,change_p=welch.pvalue,
                             hedges_g=hg,g_lo=hg-1.96*gse,g_hi=hg+1.96*gse))
    for model,label,rob in [(a,'common',False),(a,'common_HC3',True),(b,'separate',False),
                            (adj,'BMI_adjusted_primary',False),(primary,'primary_HC3',True)]:
        rows=design_rows(len(model['beta']))
        sensitivity.append(dict(outcome=o,model=label,**contrast(model,rows[0]-rows[1],rob)))
    u,v=d[g=='HIIT'],d[g=='MICT']
    w=stats.ttest_ind(u,v,equal_var=False); ci=w.confidence_interval()
    sensitivity.append(dict(outcome=o,model='change_score',estimate=u.mean()-v.mean(),lo=ci.low,hi=ci.high,t=w.statistic,df=w.df,p=w.pvalue))
    if o in ('BF','SKF'):
        for multiplier in [-1,0,1]:
            z_level=multiplier*pre.std(ddof=1)
            rows=design_rows(len(b['beta']),z_level)
            for i,j in pairs_idx:
                levels.append(dict(outcome=o,baseline_SD_multiplier=multiplier,
                                   baseline_value=pre.mean()+z_level,comparison=groups[i]+'-'+groups[j],
                                   **contrast(b,rows[i]-rows[j])))
    if o!='RHR':
        f,p=stats.f_oneway(*[d[g==k] for k in groups])
        rm.append(dict(outcome=o,F=f,df_num=2,df_den=57,p=p,eta=2*f/(2*f+57)))
    draws=[]
    for v in [u,d[g=='MICT']]:
        var=(len(v)-1)*v.var(ddof=1)/rng.chisquare(len(v)-1,200000)
        draws.append(rng.normal(v.mean(),np.sqrt(var/len(v))))
    q=draws[0]-draws[1]
    s=np.sqrt((pre[g=='HIIT'].var(ddof=1)+pre[g=='MICT'].var(ddof=1))/2)
    qs=np.sort(q); n=int(.95*len(q)); i=np.argmin(qs[n:]-qs[:-n])
    t=stats.ttest_ind(d[g=='HIIT'],d[g=='MICT']).statistic
    # JZS t test: Cauchy(r=sqrt(1/2)) as normal / sqrt(chi-square(1)).
    def mixture(v):
        scale=np.sqrt(1+10*.5/v)
        return stats.t.pdf(t/scale,38)/scale*stats.chi2.pdf(v,1)
    BF01=stats.t.pdf(t,38)/integrate.quad(mixture,0,np.inf,epsabs=1e-12)[0]
    bayes.append(dict(outcome=o,mean=q.mean(),HDI_lo=qs[i],HDI_hi=qs[i+n],
                       baseline_SD=s,ROPE_01=np.mean(abs(q)<=.1*s),
                       ROPE_02=np.mean(abs(q)<=.2*s),ROPE_03=np.mean(abs(q)<=.3*s),BF01=BF01))

assumptions=pd.DataFrame(assumptions); assumptions['interaction_Holm_p']=holm(assumptions.interaction_p)
save(assumptions,'assumptions')
save(descriptive,'descriptive');save(ancova,'ancova');save(ancova_common,'ancova_common')
save(sensitivity,'sensitivity');save(levels,'baseline_levels');save(relative,'relative_distribution');save(bayes,'bayes')
def adjust_pair_families(rows):
    df=pd.DataFrame(rows)
    df['holm_within']=df.groupby('outcome',sort=False)['p'].transform(holm)
    df['holm_all15']=holm(df.p)
    df['holm_secondary12']=np.nan
    mask=df.outcome!='BF'
    df.loc[mask,'holm_secondary12']=holm(df.loc[mask,'p'])
    return df
df=adjust_pair_families(allpairs)
save(df,'pairs')
save(df[['outcome','comparison','model','p','holm_within','holm_secondary12','holm_all15']],'holm')
save(adjust_pair_families(robust_primary),'HC3_primary_pairs')
# RHR 3x3 group-by-time interaction and sphericity tests.
Y=x[['RHR0','RHR4','RHR8']].to_numpy()
Z=Y-Y.mean(1,keepdims=True)
grand=Z.mean(0)
ssb=sum(20*np.sum((Z[g==k].mean(0)-grand)**2) for k in groups)
sse=sum(np.sum((Z[g==k]-Z[g==k].mean(0))**2) for k in groups)
f=ssb/4/(sse/114)
rm.append(dict(outcome='RHR',F=f,df_num=4,df_den=114,p=stats.f.sf(f,4,114),eta=ssb/(ssb+sse)))
save(rm,'rm_anova')
C=np.array([[1,-1,0],[1,1,-2]])/np.sqrt(np.array([2,6]))[:,None]
def sphericity(y,df,label):
    v=y@C.T; cov=v.T@v/df
    W=np.linalg.det(cov)/(np.trace(cov)/2)**2
    chi=-(df-1)*np.log(W)
    gg=np.trace(cov)**2/(2*np.trace(cov@cov))
    hf=min(1.,((df+1)*2*gg-2)/(2*(df-2*gg)))
    return dict(group=label,W=W,chi_square=chi,df=2,p=stats.chi2.sf(chi,2),GG_epsilon=gg,HF_epsilon=hf)
res=np.vstack([Y[g==k]-Y[g==k].mean(0) for k in groups])
save([sphericity(res,57,'pooled')]+[sphericity(Y[g==k]-Y[g==k].mean(0),19,k) for k in groups],'RHR_sphericity')
# Archival training HR labels; no claim about achieved HRmax or prescription adherence.
for k,cols,label in [('HIIT',['I65_1','I65_2','I65_3'],'65% label'),
                     ('HIIT',['I85_1','I85_2','I85_3'],'85% label'),
                     ('MICT',['M1','M2','M3'],'continuous training')]:
    v=x.loc[g==k,cols].to_numpy()
    assert np.isfinite(v).all()
    pm=v.mean(1)
    training.append(dict(group=k,archive_label=label,n_participants=len(v),n_records=v.size,
                         participant_mean=pm.mean(),participant_mean_SD=pm.std(ddof=1),
                         record_mean=v.mean(),record_SD=v.std(ddof=1)))
save(training,'training_hr')
# PCA and cluster results; retain the manuscript figure's dedicated seed.
X=x[[o+'chg' for o in outcomes]].to_numpy()
Z=StandardScaler().fit_transform(X)
pca=PCA().fit(Z); S=pca.transform(Z)
signs=np.array([np.sign(pca.components_[0].sum()),np.sign(pca.components_[1,3])])
L=pca.components_[:2].T*signs
save([dict(variable=o,PC1=L[i,0],PC2=L[i,1]) for i,o in enumerate(outcomes)],'pca_loadings')
save([dict(PC=i+1,explained_variance_ratio=v) for i,v in enumerate(pca.explained_variance_ratio_)],'pca_variance')
cluster=[]
for k in range(2,6):
    lab=KMeans(n_clusters=k,n_init=10,random_state=42).fit_predict(Z)
    cluster.append(dict(sample='all',k=k,silhouette=silhouette_score(Z,lab),ARI=adjusted_rand_score(g!='Control',lab)))
ix=g!='Control'; A=StandardScaler().fit_transform(X[ix])
lab=KMeans(n_clusters=2,n_init=10,random_state=42).fit_predict(A)
cluster.append(dict(sample='active',k=2,silhouette=silhouette_score(A,lab),ARI=adjusted_rand_score(g[ix],lab)))
save(cluster,'clusters')
V=S[ix,:2]*signs; yy=g[ix]=='HIIT'
dist=lambda labels: np.linalg.norm(V[labels].mean(0)-V[~labels].mean(0))
obs=dist(yy); rng=np.random.default_rng(42); b=sum(dist(rng.permutation(yy))>=obs for _ in range(5000))
save([dict(distance=obs,permutations=5000,b=b,p=(b+1)/5001)],'centroids')
print('Statistical results written:',OUT)
