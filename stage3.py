import numpy as np, pandas as pd, json, time, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats
from ts import *
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
B='#2a6f97'; L='#61a5c2'; R='#bc4749'; G='#8d99ae'; GR='#6a994e'
d=pd.read_pickle('fin.pkl'); out,fat=monthly_series(d); dates=out['Global'][0].index
ORDER=['North America','South Asia','East & Southeast Asia','Latin America & Caribbean','Europe','Rest of World','Global']
FATAL=['South Asia','East & Southeast Asia','Latin America & Caribbean','Rest of World','Global']
series={}
for g in ORDER: series[('events',g)]=(out[g][0]-out[g][1]).values
for g in FATAL: series[('fatal',g)]=fat[g].values
METHODS=['Seasonal naive','Seasonal mean','Holt-Winters (sqrt)','NB harmonic (AIC)','NB harmonic (K=2, shift)']
ORIG=[48,54,60,66,72,78]; H=12; NS=1000
def forecasts(y,dts,fd,seed=0):
    """all methods -> dict name -> (point, sims)"""
    h=len(fd); n=len(y); res={}
    sn=snaive(y,h); e=y[12:]-y[:-12]; res[METHODS[0]]=(sn,resid_sim(sn,e,NS,seed,scale=np.sqrt(np.ceil((np.arange(h)+1)/12))))
    sm=smean(y,dts,fd); mm=pd.Series(y,index=dts.month).groupby(level=0).transform('mean').values; res[METHODS[1]]=(sm,resid_sim(sm,y-mm,NS,seed))
    f=hw_fit(y); sims=hw_forecast(f,h,NS,seed); res[METHODS[2]]=(np.median(sims,axis=1),sims)
    m1=best_nb(y,dts); s1,_=nb_forecast(m1,fd,n,NS,seed); res[METHODS[3]]=(np.median(s1,axis=1),s1.astype(float)); res['_spec']=m1.spec
    m2=fit_nb(y,dts,2,0,1); s2,_=nb_forecast(m2,fd,n,NS,seed); res[METHODS[4]]=(np.median(s2,axis=1),s2.astype(float))
    return res
if __name__=='__main__':
    t0=time.time(); rows=[]; specs={}
    for key,y in series.items():
        for n0 in ORIG:
            tr=y[:n0]; dts=dates[:n0]; fd=dates[n0:n0+H]; act=y[n0:n0+H]
            res=forecasts(tr,dts,fd,seed=n0); sc=mase_scale(tr); specs.setdefault(key,[]).append(res['_spec'])
            for mth in METHODS:
                p,sims=res[mth]; q=quant(sims)
                for j in range(H):
                    rows.append(dict(kind=key[0],series=key[1],origin=n0,h=j+1,method=mth,act=act[j],pt=p[j],lo80=q[0.1][j],hi80=q[0.9][j],lo95=q[0.025][j],hi95=q[0.975][j],scale=sc))
        print(key,round(time.time()-t0),flush=True)
    cv=pd.DataFrame(rows); cv['ae']=(cv.act-cv.pt).abs(); cv['se']=(cv.act-cv.pt)**2; cv['ase']=cv.ae/cv.scale
    cv['in80']=((cv.act>=cv.lo80)&(cv.act<=cv.hi80)).astype(float); cv['in95']=((cv.act>=cv.lo95)&(cv.act<=cv.hi95)).astype(float); cv['w80']=cv.hi80-cv.lo80
    cv['is80']=(cv.hi80-cv.lo80)+(2/0.2)*np.maximum(cv.lo80-cv.act,0)+(2/0.2)*np.maximum(cv.act-cv.hi80,0)
    cv.to_csv('cv_raw.csv',index=False)
    agg=cv.groupby(['kind','series','method']).agg(MAE=('ae','mean'),RMSE=('se',lambda s:np.sqrt(s.mean())),MASE=('ase','mean'),cov80=('in80','mean'),cov95=('in95','mean'),width80=('w80','mean'),IS80=('is80','mean')).reset_index()
    agg.to_csv('cv_metrics.csv',index=False)
    json.dump({f'{k[0]}|{k[1]}':[list(map(int,s)) for s in v] for k,v in specs.items()},open('cv_specs.json','w'))
    print(agg.groupby(['kind','method'])[['MAE','MASE','cov80','cov95','IS80']].mean().round(3))
