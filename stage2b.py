import numpy as np, pandas as pd, json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats
from glmlib import *; from feat import *
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
B='#2a6f97'; L='#61a5c2'; R='#bc4749'; G='#8d99ae'
def sev_frame(d):
    d=d.copy()
    d['trig_s']=d.trig_g.replace({'earthquake':'other_rare','other':'other_rare','snow_melt_freeze':'other_rare'})
    d['sett_s']=d.sett_g.replace({'below_road':'other','above_river':'other'})
    d['cat_s']=d.cat_g.replace({'debris_flow':'other','complex':'other'})
    d['reg_s']=d.region.replace({'Middle East & Central Asia':'Other regions','Europe':'Other regions','North America':'Other regions','Oceania':'Other regions'})
    return d
TS=['downpour','rain','continuous_rain','tropical_cyclone','anthropogenic','unknown','monsoon','other_rare']
SS=['unknown','above_road','natural_slope','urban','mine','other']; CS=['landslide','mudslide','rock_fall','other']; RS=['South Asia','East & Southeast Asia','Latin America & Caribbean','Africa','Other regions']
SZ=['small','medium','large','very_large+','unknown']
SEV=dict(cont=['logpop','pop_missing','sin1','cos1','year_c'],cats={'size_g':SZ,'trig_s':TS,'sett_s':SS,'cat_s':CS,'reg_s':RS,'acc_g':ACC})
if __name__=='__main__':
    d=pd.read_pickle('fin.pkl'); d=d[d.fatality_count>0].copy(); d=sev_frame(d); y=d.fatality_count.values; S={}
    X,nm=design(d,cont=SEV['cont'],cats=SEV['cats'],ref={'reg_s':'South Asia'})
    X0=np.ones((len(d),1))
    m0=CountModel('ztnb',X0,y,names=['Intercept']).fit()
    mp=CountModel('ztpois',X,y,names=nm).fit()
    mn=CountModel('ztnb',X,y,names=nm).fit()
    S['n']=len(d); S['mean']=float(y.mean()); S['median']=float(np.median(y)); S['var']=float(y.var()); S['p99']=float(np.quantile(y,.99)); S['max']=float(y.max())
    S['fits']={k:dict(ll=m.ll,k=m.k,aic=m.aic(),bic=m.bic(),conv=bool(m.converged),grad=float(m.grad_max)) for k,m in [('ZT-NB null',m0),('ZT-Poisson',mp),('ZT-NB',mn)]}
    S['alpha']=float(mn.alpha()); lc=mn.cov[-1,-1]; S['alpha_ci']=[float(np.exp(mn.theta[-1]-1.96*np.sqrt(lc))),float(np.exp(mn.theta[-1]+1.96*np.sqrt(lc)))]
    S['alpha0']=float(m0.alpha())
    lr=2*(mn.ll-mp.ll); S['lr_nb_vs_pois']=float(lr)  # boundary: chi-bar-square -> p = 0.5*P(chi2_1>lr)
    S['lr_nb_vs_null']=float(2*(mn.ll-m0.ll)); S['lr_df']=mn.k-m0.k; S['lr_p']=float(1-stats.chi2.cdf(2*(mn.ll-m0.ll),mn.k-m0.k))
    tab=mn.table(); tab['RR']=np.exp(tab.coef); tab['lo']=np.exp(tab.coef-1.96*tab.se); tab['hi']=np.exp(tab.coef+1.96*tab.se); tab.to_csv('coef_ztnb.csv'); S['coef']=tab.round(4).reset_index().rename(columns={'index':'term'}).to_dict('records')
    # DS residuals
    r=dunn_smyth(mn,seed=3,ymax=int(y.max())); S['ds']=dict(mean=float(r.mean()),sd=float(r.std()),skew=float(stats.skew(r)),kurt=float(stats.kurtosis(r)),ks_p=float(stats.kstest(r,'norm').pvalue),sw_p=float(stats.shapiro(r).pvalue),gt3=int((np.abs(r)>3).sum()))
    rp=dunn_smyth(mp,seed=3,ymax=int(y.max())); S['ds_pois']=dict(mean=float(rp.mean()),sd=float(rp.std()),gt3=int((np.abs(rp)>3).sum()))
    # observed vs expected bins
    edges=[1,2,3,4,6,11,26,101,10**6]; labs=['1','2','3','4-5','6-10','11-25','26-100','>100']
    pmn=mn.pmf_cdf(int(y.max())); pmp=mp.pmf_cdf(int(y.max())); bins=np.digitize(np.arange(int(y.max())+1),edges)-1
    obs=np.array([((y>=edges[i])&(y<edges[i+1])).sum() for i in range(len(labs))])
    en=np.array([pmn[:,(np.arange(pmn.shape[1])>=edges[i])&(np.arange(pmn.shape[1])<edges[i+1])].sum() for i in range(len(labs))])
    ep=np.array([pmp[:,(np.arange(pmp.shape[1])>=edges[i])&(np.arange(pmp.shape[1])<edges[i+1])].sum() for i in range(len(labs))])
    S['bins']=dict(labels=labs,obs=obs.tolist(),exp_nb=en.round(1).tolist(),exp_pois=ep.round(1).tolist())
    S['gof_chi2_nb']=float((((obs-en)**2)/en).sum()); S['gof_chi2_pois']=float((((obs-ep)**2)/ep).sum())
    # severity calibration by size and region: observed mean vs predicted mean (ZT mean)
    mu=mn.mean(); a=mn.alpha(); rr=1/a; p0=(rr/(rr+mu))**rr; ezt=mu/(1-p0)
    d['pred']=ezt; cal=d.groupby('size_g').agg(n=('pred','size'),obs=('fatality_count','mean'),med=('fatality_count','median'),pred=('pred','mean')).reindex(SZ); S['cal_size']=cal.round(2).reset_index().to_dict('records')
    cal2=d.groupby('reg_s').agg(n=('pred','size'),obs=('fatality_count','mean'),pred=('pred','mean')); S['cal_reg']=cal2.round(2).reset_index().to_dict('records')
    S['mean_pred']=float(ezt.mean()); S['obs_mean']=float(y.mean())
    d['ds']=r
    g1=d.groupby('size_g').ds.agg(['size','mean','std']).reindex(SZ); g2=d.groupby('reg_s').ds.agg(['size','mean','std']); g3=d.groupby('yr').ds.agg(['size','mean','std'])
    S['ds_size']=g1.round(3).reset_index().to_dict('records'); S['ds_reg']=g2.round(3).reset_index().to_dict('records'); S['ds_year']=g3.round(3).reset_index().to_dict('records')
    # tail: P(Y>=100) predicted vs obs
    cdf=np.cumsum(pmn,axis=1); tail100=(1-cdf[:,99]).sum(); S['tail100']=dict(obs=int((y>=100).sum()),pred_nb=float(tail100),pred_pois=float((1-np.cumsum(pmp,axis=1)[:,99]).sum()))
    # influence: refit dropping top-k deaths events
    infl={}
    top=np.argsort(-y)
    for k in [5,10,25]:
        keep=np.ones(len(y),bool); keep[top[:k]]=False
        m=CountModel('ztnb',X[keep],y[keep],names=nm).fit(start=mn.theta,se=False); infl[k]=dict(alpha=float(m.alpha()),maxabs=float(np.max(np.abs(m.theta[:-1]-mn.theta[:-1])/mn.se_[:-1])),coef=dict(zip(nm,m.theta[:-1].round(3).tolist())))
    S['influence']=infl
    S['top_events']=d.iloc[top[:5]][['event_title','country_name','fatality_count']].astype(str).values.tolist()
    # fitted-vs-observed key terms stability
    keyterms=['size_g[large]','size_g[very_large+]','trig_s[tropical_cyclone]','trig_s[anthropogenic]','reg_s[Latin America & Caribbean]','sett_s[above_road]','logpop']
    S['stability']=[[t,float(mn.theta[nm.index(t)]),float(infl[5]['coef'][t]),float(infl[10]['coef'][t]),float(infl[25]['coef'][t])] for t in keyterms]
    json.dump(S,open('S2b.json','w'),indent=1,default=str)
    # figures
    fig,ax=plt.subplots(1,3,figsize=(13,3.9))
    (osm,osr),(sl,ic,_)=stats.probplot(r,dist='norm'); ax[0].plot(osm,osr,'.',ms=3,color=B); ax[0].plot(osm,sl*osm+ic,'k-',lw=.8); ax[0].set_title('(a) Quantile residuals, ZT-NB (QQ)'); ax[0].set_xlabel('Normal quantiles'); ax[0].set_ylabel('Residual quantiles')
    x=np.arange(len(labs)); ax[1].bar(x-.27,obs,.27,color='k',label='Observed'); ax[1].bar(x,en,.27,color=B,label='ZT-NB'); ax[1].bar(x+.27,ep,.27,color=R,label='ZT-Poisson'); ax[1].set_xticks(x); ax[1].set_xticklabels(labs,fontsize=7); ax[1].set_yscale('log'); ax[1].legend(frameon=False,fontsize=8); ax[1].set_title('(b) Fatal events by deaths: observed vs expected'); ax[1].set_xlabel('Deaths per event')
    c=cal.dropna(); xs=np.arange(len(c)); ax[2].bar(xs-.2,c.obs,.4,color='k',label='Observed mean'); ax[2].bar(xs+.2,c.pred,.4,color=B,label='Predicted mean'); ax[2].set_xticks(xs); ax[2].set_xticklabels(c.index,fontsize=7); ax[2].set_yscale('log'); ax[2].legend(frameon=False,fontsize=8); ax[2].set_title('(c) Mean deaths per fatal event by size'); 
    plt.tight_layout(); plt.savefig('fig/m3.png',dpi=170); plt.close()
    print(json.dumps({k:S[k] for k in S if k!='coef'},default=str,indent=0)[:6000]); print(tab.round(3).to_string())
