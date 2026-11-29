import numpy as np, pandas as pd
from scipy import stats, optimize
from glmlib import CountModel, num_hessian
REGMAP={'North America':'North America','South Asia':'South Asia','East & Southeast Asia':'East & Southeast Asia','Latin America & Caribbean':'Latin America & Caribbean','Europe':'Europe','Oceania':'Rest of World','Middle East & Central Asia':'Rest of World','Africa':'Rest of World'}
def monthly_series(d,end='2017-07-01'):
    d=d.copy(); d['grp']=d.region.map(REGMAP)
    idx=pd.date_range('2010-01-01',end,freq='MS')
    out={}; fat={}
    adj=d[d.source_name=='maps.google.com']   # single-source bulk cluster (Rio de Janeiro, April 2010)
    for g in list(dict.fromkeys(REGMAP.values()))+['Global']:
        x=d if g=='Global' else d[d.grp==g]
        s=x.groupby(pd.Grouper(key='event_date',freq='MS')).size().reindex(idx,fill_value=0).astype(float)
        a=(adj if g=='Global' else adj[adj.region.map(REGMAP)==g]).groupby(pd.Grouper(key='event_date',freq='MS')).size().reindex(idx,fill_value=0).astype(float)
        out[g]=(s,a)
        f=x[x.fatality_count>0].groupby(pd.Grouper(key='event_date',freq='MS')).size().reindex(idx,fill_value=0).astype(float); fat[g]=f
    return out,fat
# ---------- design for NB harmonic regression
def harm_design(dates,K,trend,shift,t0=None,tmean=None):
    t=np.arange(len(dates)) if t0 is None else t0
    m=dates.month.values; cols=[np.ones(len(dates))]; names=['Intercept']
    for k in range(1,K+1): cols+= [np.sin(2*np.pi*k*m/12),np.cos(2*np.pi*k*m/12)]; names+=[f'sin{k}',f'cos{k}']
    if trend: cols.append((t-(tmean if tmean is not None else 0))/12.0); names.append('trend')
    if shift: cols.append((dates>=pd.Timestamp('2011-09-01')).astype(float)); names.append('shift')
    return np.column_stack(cols),names
SPECS=[(K,tr,sh) for K in (1,2,3) for tr in (0,1) for sh in (0,1)]
def fit_nb(y,dates,K,trend,shift):
    n=len(y); tm=(n-1)/2
    X,nm=harm_design(dates,K,trend,shift,tmean=tm); m=CountModel('nb',X,y,names=nm).fit(); m.tmean=tm; m.spec=(K,trend,shift); return m
def best_nb(y,dates,specs=SPECS):
    best=None
    for sp in specs:
        try: m=fit_nb(y,dates,*sp)
        except Exception: continue
        if not np.isfinite(m.ll): continue
        if best is None or m.aic()<best.aic(): best=m
    return best
def nb_forecast(m,fdates,t_start,nsim=2000,seed=0):
    K,tr,sh=m.spec; t=np.arange(t_start,t_start+len(fdates))
    X,_=harm_design(fdates,K,tr,sh,t0=t,tmean=m.tmean)
    rng=np.random.default_rng(seed); th=rng.multivariate_normal(m.theta,m.cov,size=nsim)
    mu=np.exp(np.clip(X@th[:,:-1].T,-10,12)); a=np.exp(np.clip(th[:,-1],-8,6))[None,:]; r=1/a
    sims=rng.negative_binomial(r*np.ones_like(mu),(r/(r+mu)))  # shape (h,nsim)
    return sims,mu.mean(axis=1)
# ---------- Holt-Winters additive on sqrt scale (error-correction form)
def _hw_run(z,a,g,m=12):
    l=z[:m].mean(); s=list(z[:m]-l); errs=[]
    for t in range(m,len(z)):
        f=l+s[t-m]; e=z[t]-f; errs.append(e); l=l+a*e; s.append(s[t-m]+g*e)
    return l,s,np.array(errs)
def hw_fit(y):
    z=np.sqrt(y)
    def sse(p):
        a,g=np.clip(p,0.001,0.999); return float(np.sum(_hw_run(z,a,g)[2]**2))
    best=None
    for a0,g0 in [(0.2,0.1),(0.5,0.2),(0.05,0.05)]:
        r=optimize.minimize(sse,[a0,g0],method='Nelder-Mead',options=dict(xatol=1e-3,fatol=1e-6))
        if best is None or r.fun<best.fun: best=r
    a,g=np.clip(best.x,0.001,0.999); l,s,e=_hw_run(z,a,g); return dict(a=a,g=g,l=l,s=s,e=e,n=len(y))
def hw_forecast(f,h,nsim=2000,seed=0):
    rng=np.random.default_rng(seed); m=12; out=np.zeros((h,nsim))
    for i in range(nsim):
        l=f['l']; s=list(f['s'][-m:])
        for j in range(h):
            e=rng.choice(f['e']); z=l+s[j]+e; out[j,i]=max(z,0)**2; l=l+f['a']*e; s.append(s[j]+f['g']*e)
    return out
def snaive(y,h):
    return np.array([y[len(y)-12+((j)%12)] for j in range(h)])
def smean(y,dates,fdates):
    m=pd.Series(y,index=dates.month).groupby(level=0).mean(); return np.array([m[mm] for mm in fdates.month])
def resid_sim(point,res,nsim=2000,seed=0,scale=None):
    rng=np.random.default_rng(seed); e=rng.choice(res,size=(len(point),nsim)); 
    if scale is not None: e=e*scale[:,None]
    return np.maximum(point[:,None]+e,0)
def quant(sims,qs=(0.025,0.1,0.5,0.9,0.975)): return {q:np.quantile(sims,q,axis=1) for q in qs}
def mase_scale(y): return np.mean(np.abs(y[12:]-y[:-12]))
def decompose(y,m=12):
    z=np.sqrt(y); n=len(z); w=np.r_[0.5,np.ones(m-1),0.5]/m; tr=np.full(n,np.nan)
    for t in range(m//2,n-m//2): tr[t]=np.dot(w,z[t-m//2:t+m//2+1])
    det=z-tr; mon=np.arange(n)%m; si=np.array([np.nanmean(det[mon==k]) for k in range(m)]); si-=si.mean(); seas=si[mon]; rem=z-tr-seas
    ok=~np.isnan(rem); vr=np.var(rem[ok]); fs=max(0,1-vr/np.var((seas+rem)[ok])); ft=max(0,1-vr/np.var((tr+rem)[ok])); return dict(trend=tr,seas=seas,rem=rem,fs=fs,ft=ft,si=si)
def ljung_box(r,lag=12):
    r=r-r.mean(); n=len(r); ac=[np.sum(r[k:]*r[:-k])/np.sum(r*r) for k in range(1,lag+1)]; Q=n*(n+2)*np.sum([a*a/(n-k) for k,a in enumerate(ac,1)]); return Q,1-stats.chi2.cdf(Q,lag),ac[0]
