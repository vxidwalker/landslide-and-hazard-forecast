import numpy as np, pandas as pd, json, time, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats
from glmlib import *; from feat import *; from stage2b import sev_frame,TS,SS,CS,RS,SZ
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
B='#2a6f97'; L='#61a5c2'; R='#bc4749'; G='#8d99ae'
d=pd.read_pickle('fin.pkl'); d=d[d.fatality_count.notna()].copy(); d=sev_frame(d); y=d.fatality_count.values
REGS=['North America','South Asia','East & Southeast Asia','Latin America & Caribbean','Europe','Oceania','Middle East & Central Asia','Africa']
Xc,nc=design(d,cont=['logpop','pop_missing','sin1','cos1','year_c'],cats={'size_g':SZ,'trig_s':TS,'sett_s':SS,'cat_s':CS,'reg_s':RS,'acc_g':ACC},ref={'reg_s':'South Asia'})
Xz,nz=design(d,cont=['logpop','pop_missing','sin1','cos1','year_c'],cats={'size_g':SIZE,'trig_g':TRIG,'sett_g':SETT,'region':REGS},ref={'region':'North America'})
S={'n':len(y),'zeros':int((y==0).sum()),'zero_share':float((y==0).mean()),'p_count':Xc.shape[1],'p_infl':Xz.shape[1]}
import os,pickle
def cached(tag,name,kind,A,yy,Z,start,newton):
    fn=f'cache_{tag}_{name}.pkl'
    if os.path.exists(fn):
        th,ll,k,gm=pickle.load(open(fn,'rb')); m=CountModel(kind,A,yy,Z=Z,names=nc,znames=nz if Z is not None else None); m.theta=th; m.ll=ll; m.k=k; m.n=len(yy); m.grad_max=gm; m.converged=gm<0.05; return m
    m=CountModel(kind,A,yy,Z=Z,names=nc,znames=nz if Z is not None else None).fit(start=start,se=False,newton=newton)
    pickle.dump((m.theta,m.ll,m.k,m.grad_max),open(fn,'wb')); return m
def fit_all(idx,tag):
    out={}; t0=time.time(); yy=y[idx]; A=Xc[idx]; Z=Xz[idx]
    out['Poisson']=cached(tag,'pois','poisson',A,yy,None,None,8); print(tag,'pois',time.time()-t0,flush=True)
    out['NB']=cached(tag,'nb','nb',A,yy,None,None,8); print(tag,'nb',time.time()-t0,flush=True)
    th=out['Poisson'].theta; 
    st=np.concatenate([out['Poisson'].theta,np.r_[-2.0,np.zeros(Z.shape[1]-1)]]); out['ZIP']=cached(tag,'zip','zip',A,yy,Z,st,2); print(tag,'zip',time.time()-t0,flush=True)
    st=np.concatenate([out['NB'].theta[:-1],np.r_[-2.0,np.zeros(Z.shape[1]-1)],out['NB'].theta[-1:]]); out['ZINB']=cached(tag,'zinb','zinb',A,yy,Z,st,2); print(tag,'zinb',time.time()-t0,flush=True)
    out['Hurdle-NB']=Hurdle(Z,A,yy,nz,nc); print(tag,'hurdle',time.time()-t0,flush=True)
    return out
allidx=np.arange(len(y)); M=fit_all(allidx,'full')
def cdf_fn(m,name,Xcs,Xzs):
    if name=='Hurdle-NB': return lambda v:m.cdf(v,Xzs,Xcs)
    return lambda v:cdf_at(m,v,X=Xcs,Z=Xzs)
rows=[]; ds={}
for k,m in M.items():
    ll=m.ll; kk=m.k; n=len(y)
    cf=cdf_fn(m,k,Xc,Xz); r=ds_from_cdf(cf,y,seed=5); ds[k]=r
    p0=cf(np.zeros(n)); ez=float(p0.sum())
    bins=[(1,2),(2,3),(3,4),(4,6),(6,11),(11,26),(26,101),(101,10**7)]
    expb=[float((cf(np.full(n,hi-1.0))-cf(np.full(n,lo-1.0))).sum()) for lo,hi in bins]
    obsb=[int(((y>=lo)&(y<hi)).sum()) for lo,hi in bins]
    rows.append(dict(model=k,k=kk,ll=ll,aic=-2*ll+2*kk,bic=-2*ll+np.log(n)*kk,exp_zero=ez,obs_zero=int((y==0).sum()),ds_mean=float(r.mean()),ds_sd=float(r.std()),ds_gt3=int((np.abs(r)>3).sum()),ks_p=float(stats.kstest(r,'norm').pvalue),exp_bins=expb,obs_bins=obsb,conv=bool(getattr(m,'converged',True))))
S['compare']=rows
S['alpha']={k:float(m.alpha()) for k,m in M.items() if k in('NB','ZINB')}; S['alpha']['Hurdle-NB']=float(M['Hurdle-NB'].zt.alpha())
# time split
tr=(d.yr<=2015).values; te=~tr; itr=np.where(tr)[0]; Mt=fit_all(itr,'split')
yt=y[te]; Xct=Xc[te]; Xzt=Xz[te]; ts=[]; ds_te={}
for k,m in Mt.items():
    if k=='Hurdle-NB': lp=m.logpmf(yt,Xzt,Xct)
    else:
        mm=CountModel(m.kind,Xct,yt,Z=Xzt if m.q else None,names=nc); lp=mm.ll_i(m.theta)
    cf=cdf_fn(m,k,Xct,Xzt); n=len(yt); p0=cf(np.zeros(n))
    # predictive mean & 95th pct exceedance
    q95=np.array([0]*n)
    r=ds_from_cdf(cf,yt,seed=2)
    exceed95=float((np.abs(r)>1.96).mean()); 
    ts.append(dict(model=k,mean_lpd=float(lp.mean()),total_lpd=float(lp.sum()),exp_zero=float(p0.sum()),obs_zero=int((yt==0).sum()),brier_zero=float(np.mean((p0-(yt==0))**2)),ds_mean=float(r.mean()),ds_sd=float(r.std()),exceed95=exceed95,n=n))
# null benchmark: NB intercept only train
n0=CountModel('nb',np.ones((tr.sum(),1)),y[tr],names=['Intercept']).fit(se=False); mm=CountModel('nb',np.ones((te.sum(),1)),yt,names=['Intercept']); lp0=mm.ll_i(n0.theta); 
ts.append(dict(model='NB intercept-only',mean_lpd=float(lp0.mean()),total_lpd=float(lp0.sum()),exp_zero=float(cdf_at(n0,np.zeros(te.sum()),X=np.ones((te.sum(),1))).sum()),obs_zero=int((yt==0).sum()),brier_zero=float(np.mean((cdf_at(n0,np.zeros(te.sum()),X=np.ones((te.sum(),1)))-(yt==0))**2)),n=int(te.sum())))
S['split']=ts; S['n_train']=int(tr.sum()); S['n_test']=int(te.sum())
# test expected total deaths vs observed (hurdle & NB)
S['test_total_obs']=float(yt.sum()); S['test_total_top3']=float(np.sort(yt)[-3:].sum())
mh=Mt['Hurdle-NB']; S['test_mean_hurdle']=float(mh.mean(Xzt,Xct).sum()); S['test_mean_nb']=float(Mt['NB'].mean(Xct).sum())
# coefficients of hurdle occurrence for report (compact): saved
json.dump(S,open('S2c.json','w'),indent=1,default=str)
# figures: rootogram-like bars + DS qq for models
fig,ax=plt.subplots(1,3,figsize=(13,3.9)); labs=['0']+['1','2','3','4-5','6-10','11-25','26-100','>100']
obs=[S['zeros']]+rows[0]['obs_bins']; x=np.arange(len(obs)); w=.16
ax[0].bar(x-2*w,obs,w,color='k',label='Observed')
for i,(r,c) in enumerate(zip(rows,[G,R,L,B,'#6a994e'])): ax[0].bar(x+(i-1.5)*w+0*w,[r['exp_zero']]+r['exp_bins'],w,color=c,label=r['model'])
ax[0].set_yscale('log'); ax[0].set_xticks(x); ax[0].set_xticklabels(labs,fontsize=7); ax[0].legend(frameon=False,fontsize=6.5,ncol=2); ax[0].set_title('(a) Deaths per event: observed vs expected counts'); ax[0].set_xlabel('Deaths per event')
for k,c in [('Poisson',G),('NB',R),('ZINB',B),('Hurdle-NB','#6a994e')]:
    (osm,osr),_=stats.probplot(ds[k],dist='norm'); ax[1].plot(osm,osr,'.',ms=2,color=c,label=k)
ax[1].plot([-4,4],[-4,4],'k-',lw=.7); ax[1].legend(frameon=False,fontsize=7); ax[1].set_title('(b) Randomized quantile residuals (QQ)'); ax[1].set_xlabel('Normal quantiles'); ax[1].set_ylabel('Residual quantiles')
cm=pd.DataFrame(rows).set_index('model'); ax[2].bar(range(len(cm)),cm.aic-cm.aic.min(),color=[G,R,L,B,'#6a994e'][:len(cm)]); ax[2].set_xticks(range(len(cm))); ax[2].set_xticklabels(cm.index,fontsize=7,rotation=20); ax[2].set_yscale('symlog',linthresh=10); ax[2].set_title('(c) AIC difference from best model'); 
plt.tight_layout(); plt.savefig('fig/m4.png',dpi=170); plt.close()
print(pd.DataFrame(rows)[['model','k','ll','aic','bic','exp_zero','obs_zero','ds_sd','ds_gt3','ks_p','conv']].round(2).to_string()); print(pd.DataFrame(ts).round(3).to_string()); print(S['alpha'],S['test_total_obs'],S['test_total_top3'],S['test_mean_hurdle'],S['test_mean_nb'])
