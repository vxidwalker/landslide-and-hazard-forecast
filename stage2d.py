import numpy as np, pandas as pd, json
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from glmlib import *; from feat import *
all_=pd.read_pickle('all.pkl'); all_=all_[all_.event_date<'2017-08-01']
REGS=['North America','South Asia','East & Southeast Asia','Latin America & Caribbean','Europe','Oceania','Middle East & Central Asia','Africa']
frames={'A  Primary: 2010-2017/07, excl. Oregon DOT':all_[(all_.yr>=2010)&(all_.oregon==0)],
 'B  Drop low-completeness years 2012-13':all_[(all_.yr>=2010)&(all_.oregon==0)&(~all_.yr.isin([2012,2013]))],
 'C  Keep Oregon DOT records':all_[(all_.yr>=2010)],
 'D  Drop Rio cluster (maps.google.com)':all_[(all_.yr>=2010)&(all_.oregon==0)&(all_.source_name!='maps.google.com')],
 'E  No year filter (2007-2017/07)':all_[(all_.oregon==0)]}
KEY=['size_g[large]','size_g[very_large+]','sett_g[above_road]','trig_g[anthropogenic]','region[South Asia]','region[Latin America & Caribbean]','pop_missing']
out=[]
for NAME,d in frames.items():
    d=d[d.fatality_count.notna()].copy(); d['fatal']=(d.fatality_count>0).astype(float); yrs=sorted(d.yr.unique())
    X,nm=design(d,cont=['logpop','pop_missing','sin1','cos1'],cats={'size_g':SIZE,'trig_g':TRIG,'sett_g':SETT,'cat_g':CAT,'region':REGS,'acc_g':ACC,'yr':yrs},ref={'region':'North America'})
    y=d.fatal.values; f=logit_fit(X,y,ridge=1e-5); P=np.zeros(len(y))
    for tr,te in StratifiedKFold(5,shuffle=True,random_state=7).split(X,y):
        g=logit_fit(X[tr],y[tr],ridge=1e-4); P[te]=logit_pred(g['beta'],X[te])
    row=dict(frame=NAME,n=len(y),fatal=float(y.mean()),cv_auc=float(roc_auc_score(y,P)))
    for k in KEY: row[k]=float(np.exp(f['beta'][nm.index(k)]))
    out.append(row)
json.dump(out,open('S2d.json','w'),indent=1); print(pd.DataFrame(out).round(3).to_string())
