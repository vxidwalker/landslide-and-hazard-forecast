import numpy as np, pandas as pd, json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats
from ts import *; from stage3 import series,ORDER,FATAL,METHODS,forecasts,dates
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
B='#2a6f97'; L='#61a5c2'; R='#bc4749'; G='#8d99ae'; GR='#6a994e'
MN=['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec']
cv=pd.read_csv('cv_metrics.csv'); S={}
best=cv.loc[cv.groupby(['kind','series']).MASE.idxmin()].set_index(['kind','series'])
# incomplete tail months (excluded) by region from the full catalog
al=pd.read_pickle('all.pkl'); al=al[(al.event_date>='2017-08-01')&(al.oregon==0)].copy(); al['grp']=al.region.map(REGMAP)
tail={g:al[al.grp==g].groupby(al.event_date.dt.to_period('M')).size().reindex(pd.period_range('2017-08','2017-09',freq='M'),fill_value=0).values for g in ORDER if g!='Global'}; tail['Global']=al.groupby(al.event_date.dt.to_period('M')).size().reindex(pd.period_range('2017-08','2017-09',freq='M'),fill_value=0).values
fd=pd.date_range('2017-08-01','2018-12-01',freq='MS'); n=len(dates)
res={}; prof={}; rows=[]; fc_rows=[]
for key,y in series.items():
    kind,g=key; m=best_nb(y,dates); K,tr,sh=m.spec
    # seasonal LR test vs no harmonics (same trend/shift)
    m0=fit_nb(y,dates,0,tr,sh); lr=2*(m.ll-m0.ll)
    mu=m.mean(); pr=(y-mu)/np.sqrt(mu+m.alpha()*mu**2); Q,pQ,ac1=ljung_box(pr,12)
    D=decompose(y); det=(np.sqrt(y)-D['trend']); ok=~np.isnan(det); kw=stats.kruskal(*[det[ok&((np.arange(n)%12)==k)] for k in range(12)])
    # seasonal profile with CI
    nm=m.names; ih=[i for i,c in enumerate(nm) if c.startswith('sin') or c.startswith('cos')]
    mon=np.arange(1,13); B_=np.column_stack([np.sin(2*np.pi*k*mon/12) if t=='sin' else np.cos(2*np.pi*k*mon/12) for (t,k) in [(nm[i][:3],int(nm[i][3:])) for i in ih]])
    rng=np.random.default_rng(1); sub=m.cov[np.ix_(ih,ih)]; dr=rng.multivariate_normal(m.theta[ih],sub,size=4000)
    f=lambda b:(B_@b.T) if b.ndim>1 else B_@b
    fh=f(m.theta[ih]); rel=np.exp(fh-fh.mean()); fd_=f(dr); reld=np.exp(fd_-fd_.mean(axis=0)); lo=np.quantile(reld,.025,axis=1); hi=np.quantile(reld,.975,axis=1)
    amp=reld.max(axis=0)/reld.min(axis=0); amp_hat=rel.max()/rel.min()
    prof[key]=dict(rel=rel,lo=lo,hi=hi)
    res[f'{kind}|{g}']=dict(n_total=float(y.sum()),mean=float(y.mean()),spec=list(m.spec),alpha=float(m.alpha()),lr=float(lr),lr_df=2*K,lr_p=float(1-stats.chi2.cdf(lr,2*K)),Q=float(Q),Q_p=float(pQ),ac1=float(ac1),Fs=D['fs'],Ft=D['ft'],kw=float(kw.statistic),kw_p=float(kw.pvalue),peak=MN[int(rel.argmax())],trough=MN[int(rel.argmin())],amp=float(amp_hat),amp_lo=float(np.quantile(amp,.025)),amp_hi=float(np.quantile(amp,.975)),
        shift=float(m.theta[nm.index('shift')]) if 'shift' in nm else None,shift_se=float(m.se_[nm.index('shift')]) if 'shift' in nm else None,trend=float(m.theta[nm.index('trend')]) if 'trend' in nm else None,trend_se=float(m.se_[nm.index('trend')]) if 'trend' in nm else None,
        best_method=best.loc[key,'method'],best_mase=float(best.loc[key,'MASE']),rel=rel.round(3).tolist(),rel_lo=lo.round(3).tolist(),rel_hi=hi.round(3).tolist())
    for i,mm in enumerate(MN): rows.append(dict(kind=kind,series=g,month=mm,rel=rel[i],lo95=lo[i],hi95=hi[i]))
    fc=forecasts(y,dates,fd,seed=11); sel=best.loc[key,'method']
    for mth in dict.fromkeys([sel,'NB harmonic (AIC)']):
        p,sims=fc[mth]; q=quant(sims)
        for j,dt in enumerate(fd): fc_rows.append(dict(kind=kind,series=g,method=mth,cv_best=(mth==sel),month=dt.strftime('%Y-%m'),median=q[0.5][j],lo80=q[0.1][j],hi80=q[0.9][j],lo95=q[0.025][j],hi95=q[0.975][j]))
    res[f'{kind}|{g}']['fc_sel']=sel; res[f'{kind}|{g}']['fc_total_2018']=float(np.sum([q[0.5][j] for j,dt in enumerate(fd) if dt.year==2018]) if sel else 0)
    res[f'{kind}|{g}']['_fc']=(fc,m)
pd.DataFrame(rows).to_csv('seasonal_profiles.csv',index=False); fcdf=pd.DataFrame(fc_rows); fcdf.to_csv('forecasts_monthly.csv',index=False)
J={k:{kk:vv for kk,vv in v.items() if kk!='_fc'} for k,v in res.items()}
cvagg=cv.groupby(['kind','method']).agg(MASE=('MASE','mean'),MAE=('MAE','mean'),cov80=('cov80','mean'),cov95=('cov95','mean'),IS80=('IS80','mean')).reset_index(); 
wins=cv.loc[cv.groupby(['kind','series']).MASE.idxmin()].groupby(['kind','method']).size().reset_index(name='wins')
J['_cv_overall']=cvagg.round(4).to_dict('records'); J['_wins']=wins.to_dict('records')
raw=pd.read_csv('cv_raw.csv'); hh=raw[raw.kind=='events'].assign(ase=lambda x:x.ae/x.scale).groupby(['method','h']).ase.mean().unstack(0); J['_mase_h']=hh.round(3).reset_index().to_dict('records')
specs=json.load(open('cv_specs.json')); J['_spec_share']={k:[sum(1 for s in v if s[2]==1)/len(v),sum(1 for s in v if s[1]==1)/len(v)] for k,v in specs.items()}
json.dump(J,open('S3.json','w'),indent=1,default=str)
# ---- figures
# t1: series with 12-mo MA and shift
fig,axs=plt.subplots(4,2,figsize=(12,10),sharex=True); axs=axs.ravel()
for ax,g in zip(axs,ORDER):
    y=series[('events',g)]; ax.plot(dates,y,color=B,lw=.9); ma=pd.Series(y).rolling(12,center=True).mean(); ax.plot(dates,ma,color=R,lw=1.6,label='12-month mean'); ax.axvline(pd.Timestamp('2011-09-01'),color='k',ls=':',lw=.8)
    ax.scatter(pd.to_datetime(['2017-08-01','2017-09-01']),tail[g],facecolors='none',edgecolors='k',s=18,zorder=5); ax.set_title(g,fontsize=9)
axs[0].legend(frameon=False,fontsize=7); axs[-1].axis('off'); axs[-1].text(0,.7,'Dotted line: level shift after Aug 2011\n(Pettitt test).\nHollow markers: Aug–Sep 2017,\nexcluded as incomplete (right-censored).\nLatin America & Global exclude the\n104-event Rio de Janeiro cluster (Apr 2010).',fontsize=8,va='top')
plt.tight_layout(); plt.savefig('fig/t1.png',dpi=170); plt.close()
# t2: seasonal profiles
fig,axs=plt.subplots(2,4,figsize=(13,6),sharey=False); axs=axs.ravel(); x=np.arange(12)
for ax,g in zip(axs,ORDER):
    p=prof[('events',g)]; ax.fill_between(x,p['lo'],p['hi'],color=B,alpha=.2); ax.plot(x,p['rel'],'-o',color=B,ms=3,label='All events')
    if ('fatal',g) in prof: q=prof[('fatal',g)]; ax.plot(x,q['rel'],'--s',color=R,ms=3,label='Fatal events'); ax.fill_between(x,q['lo'],q['hi'],color=R,alpha=.12)
    ax.axhline(1,color='k',lw=.6,ls=':'); ax.set_xticks(x); ax.set_xticklabels([m[0] for m in MN]); ax.set_title(g,fontsize=9)
axs[0].set_ylabel('Seasonal factor (1 = average month)'); axs[4].set_ylabel('Seasonal factor (1 = average month)'); axs[0].legend(frameon=False,fontsize=7)
axs[-1].axis('off'); axs[-1].text(0,.7,'Seasonal factor from the selected\nneg.-binomial harmonic model;\nbands are 95% intervals\n(parameter simulation).',fontsize=8,va='top')
plt.tight_layout(); plt.savefig('fig/t2.png',dpi=170); plt.close()
# t3/t5 forecast fans
def fan(keys,fname,title_fn,cols,rows_):
    fig,axs=plt.subplots(rows_,cols,figsize=(13,3.0*rows_)); axs=np.atleast_1d(axs).ravel()
    for ax,key in zip(axs,keys):
        kind,g=key; y=series[key]; sel=best.loc[key,'method']; fcx=fcdf[(fcdf.kind==kind)&(fcdf.series==g)&(fcdf.method==sel)]; fdd=pd.to_datetime(fcx.month)
        ax.plot(dates,y,color='k',lw=.8); ax.fill_between(fdd,fcx.lo95,fcx.hi95,color=B,alpha=.15,label='95%'); ax.fill_between(fdd,fcx.lo80,fcx.hi80,color=B,alpha=.3,label='80%'); ax.plot(fdd,fcx['median'],color=B,lw=1.6,label='Median forecast')
        mfit=res[f'{kind}|{g}']['_fc'][1]; Xf,_=harm_design(dates,*mfit.spec,tmean=mfit.tmean); ax.plot(dates,np.exp(np.clip(Xf@mfit.theta[:-1],-10,12)),color=R,lw=1,alpha=.8,label='Fitted mean (NB)')
        if kind=='events': ax.scatter(pd.to_datetime(['2017-08-01','2017-09-01']),tail[g],facecolors='none',edgecolors='k',s=16,zorder=5)
        ax.set_title(f'{g} - {sel}',fontsize=8.5); ax.set_ylim(bottom=0)
    axs[0].legend(frameon=False,fontsize=7)
    for ax in axs[len(keys):]: ax.axis('off')
    plt.tight_layout(); plt.savefig(fname,dpi=170); plt.close()
fan([('events',g) for g in ORDER],'fig/t3.png',None,2,4); fan([('fatal',g) for g in FATAL],'fig/t5.png',None,2,3)
# t4: CV summary
fig,ax=plt.subplots(1,2,figsize=(12,3.8)); ev=cv[cv.kind=='events'].pivot(index='series',columns='method',values='MASE').reindex(ORDER)[METHODS]
w=.16; xx=np.arange(len(ev)); 
for i,(mth,c) in enumerate(zip(METHODS,[G,L,'#e9c46a',B,GR])): ax[0].bar(xx+(i-2)*w,ev[mth],w,color=c,label=mth)
ax[0].axhline(1,color='k',ls=':',lw=.8); ax[0].set_xticks(xx); ax[0].set_xticklabels([s.replace(' & ','&\n').replace('Latin America&\nCaribbean','Latin Am.&\nCaribbean').replace(' ','\n',1) if len(s)>12 else s for s in ev.index],fontsize=6.5); ax[0].set_ylabel('MASE (lower is better)'); ax[0].legend(frameon=False,fontsize=6.5,ncol=2); ax[0].set_title('(a) Rolling-origin MASE by region (events)')
for mth,c in zip(METHODS,[G,L,'#e9c46a',B,GR]): ax[1].plot(hh.index,hh[mth],color=c,marker='o',ms=3,label=mth)
ax[1].set_xlabel('Forecast horizon (months)'); ax[1].set_ylabel('Mean MASE'); ax[1].set_title('(b) Error by horizon (all event series)'); ax[1].set_xticks(range(1,13))
plt.tight_layout(); plt.savefig('fig/t4.png',dpi=170); plt.close()
pd.set_option('display.width',250)
print(pd.DataFrame({k:{kk:v[kk] for kk in ['spec','alpha','lr_p','Q_p','ac1','Fs','Ft','kw_p','peak','trough','amp','amp_lo','amp_hi','shift','trend','best_method','best_mase']} for k,v in J.items() if not k.startswith('_')}).T.round(3).to_string())
print(cvagg.round(3)); print(wins)
