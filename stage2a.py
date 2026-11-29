import numpy as np, pandas as pd, json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold
from glmlib import *; from feat import *
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
B='#2a6f97'; L='#61a5c2'; R='#bc4749'; G='#8d99ae'
d=pd.read_pickle('fin.pkl'); d=d[d.fatality_count.notna()].copy(); d['fatal']=(d.fatality_count>0).astype(float)
REGS=['North America','South Asia','East & Southeast Asia','Latin America & Caribbean','Europe','Oceania','Middle East & Central Asia','Africa']
YEARS=list(range(2010,2018)); S={}
SPEC={'L0':dict(cont=[],cats={}),
 'L1':dict(cont=[],cats={'size_g':SIZE}),
 'L2':dict(cont=[],cats={'size_g':SIZE,'trig_g':TRIG,'sett_g':SETT,'cat_g':CAT}),
 'L3':dict(cont=['logpop','pop_missing'],cats={'size_g':SIZE,'trig_g':TRIG,'sett_g':SETT,'cat_g':CAT,'region':REGS,'acc_g':ACC}),
 'L4':dict(cont=['logpop','pop_missing','sin1','cos1'],cats={'size_g':SIZE,'trig_g':TRIG,'sett_g':SETT,'cat_g':CAT,'region':REGS,'acc_g':ACC,'yr':YEARS})}
REF={'region':'North America'}
def dm(spec,df): return design(df,cont=spec['cont'],cats=spec['cats'],ref=REF)
y=d.fatal.values; S['n']=len(d); S['n_fatal']=int(y.sum()); S['rate']=float(y.mean())
# ---- ladder
lad=[]; fits={}; prev=None
for k in ['L0','L1','L2','L3','L4']:
    X,nm=dm(SPEC[k],d); f=logit_fit(X,y,ridge=1e-6); fits[k]=(f,X,nm)
    aic=-2*f['ll']+2*f['k']; bic=-2*f['ll']+np.log(len(y))*f['k']
    lr=None if prev is None else 2*(f['ll']-prev['ll']); dfp=None if prev is None else f['k']-prev['k']
    lad.append(dict(model=k,k=f['k'],ll=f['ll'],aic=aic,bic=bic,lr=lr,df=dfp,p=None if lr is None else float(1-stats.chi2.cdf(lr,dfp)),auc_in=roc_auc_score(y,f['mu']),conv=f['converged'])); prev=f
# ---- CV: 5-fold stratified, and time split, spatial LORO (region-free)
def cv5(k,reps=1):
    X,nm=dm(SPEC[k],d); P=np.zeros(len(y))
    for tr,te in StratifiedKFold(5,shuffle=True,random_state=7).split(X,y):
        f=logit_fit(X[tr],y[tr],ridge=1e-4); P[te]=logit_pred(f['beta'],X[te])
    return P
for r in lad:
    k=r['model']
    if k=='L0': continue
    P=cv5(k); r['cv_auc']=roc_auc_score(y,P); r['cv_brier']=brier_score_loss(y,P); r['cv_ll']=log_loss(y,P)
# time split (no year FE): train <=2015, test 2016-2017
tr=(d.yr<=2015).values; te=~tr; ts={}
for k in ['L1','L2','L3']:
    X,nm=dm(SPEC[k],d); f=logit_fit(X[tr],y[tr],ridge=1e-4); p=logit_pred(f['beta'],X[te])
    # calibration intercept & slope on test
    lg=np.log(p/(1-p)); Xc=np.column_stack([np.ones(te.sum()),lg]); fc=logit_fit(Xc,y[te])
    ts[k]=dict(auc=roc_auc_score(y[te],p),brier=brier_score_loss(y[te],p),ll=log_loss(y[te],p),mean_pred=float(p.mean()),obs=float(y[te].mean()),cal_int=float(fc['beta'][0]),cal_slope=float(fc['beta'][1]),n=int(te.sum()))
# base rate benchmark
p0=np.full(te.sum(),y[tr].mean()); ts['base']=dict(auc=0.5,brier=brier_score_loss(y[te],p0),ll=log_loss(y[te],p0),mean_pred=float(p0.mean()),obs=float(y[te].mean()))
S['time_split']=ts; S['n_train']=int(tr.sum()); S['n_test']=int(te.sum())
# leave-one-region-out with region-free spec
specL=dict(cont=['logpop','pop_missing'],cats={'size_g':SIZE,'trig_g':TRIG,'sett_g':SETT,'cat_g':CAT,'acc_g':ACC})
Xs,_=dm(specL,d); loro=[]
for rg in REGS:
    m=(d.region==rg).values
    if y[m].sum()<10 or y[~m].sum()<10: continue
    f=logit_fit(Xs[~m],y[~m],ridge=1e-4); p=logit_pred(f['beta'],Xs[m]); 
    loro.append(dict(region=rg,n=int(m.sum()),fatal=float(y[m].mean()),auc=roc_auc_score(y[m],p) if 0<y[m].sum()<m.sum() else None,mean_pred=float(p.mean())))
S['loro']=loro
# ---- diagnostics on L4
f,X,nm=fits['L4']; p=f['mu']; dev,pear,cook=logit_resid(f,y)
chi,dfh,ph,hl=hosmer_lemeshow(y,p,10); S['hl']=dict(chi=float(chi),df=int(dfh),p=float(ph))
S['hl_table']=hl.reset_index(drop=True).round(2).to_dict('records')
S['deviance']=float(-2*f['ll']); S['null_dev']=float(-2*fits['L0'][0]['ll']); S['pseudoR2']=float(1-f['ll']/fits['L0'][0]['ll'])
S['pearson_chi2']=float((pear**2).sum()); S['n_obs']=len(y)
S['cook_max']=float(cook.max()); S['cook_gt4n']=int((cook>4/len(y)).sum()); S['cook_gt1']=int((cook>1).sum())
S['top_cook']=d.assign(cook=cook).sort_values('cook',ascending=False).head(5)[['event_title','country_name','fatality_count','cook']].astype(str).values.tolist()
S['hat_max']=float(f['hat'].max())
S['dev_gt2']=float((np.abs(dev)>2).mean()); S['dev_gt3']=int((np.abs(dev)>3).sum())
S['vif_max']=sorted(vif(X,nm).items(),key=lambda kv:-kv[1])[:5]
# misspecification LRs: add logpop^2; add size x setting(above_road) ; add size x trig(rain-type)
Xq=np.column_stack([X,d.logpop.values**2]); fq=logit_fit(Xq,y,ridge=1e-6); S['lr_logpop2']=dict(lr=float(2*(fq['ll']-f['ll'])),p=float(1-stats.chi2.cdf(2*(fq['ll']-f['ll']),1)))
inter=[]; 
for a in ['medium','large','very_large+','unknown']:
    for b in ['above_road']: inter.append(((d.size_g==a)&(d.sett_g==b)).values.astype(float))
inter=np.column_stack(inter); Xi=np.column_stack([X,inter]); 
try:
    fi=logit_fit(Xi,y,ridge=1e-4); lri=2*(fi['ll']-f['ll']); S['lr_size_x_road']=dict(lr=float(lri),df=inter.shape[1],p=float(1-stats.chi2.cdf(lri,inter.shape[1])))
except Exception as e: S['lr_size_x_road']=str(e)
# coefficient table (OR) for L4
tab=pd.DataFrame({'term':nm,'OR':np.exp(f['beta']),'lo':np.exp(f['beta']-1.96*f['se']),'hi':np.exp(f['beta']+1.96*f['se']),'z':f['beta']/f['se'],'p':2*(1-stats.norm.cdf(np.abs(f['beta']/f['se'])))})
tab['n']=[int(len(d)) if t=='Intercept' else (int(d[t.split('[')[0]].eq(t.split('[')[1][:-1]).sum()) if '[' in t and t.split('[')[0]!='yr' else (int(d.yr.eq(int(t.split('[')[1][:-1])).sum()) if t.startswith('yr[') else np.nan)) for t in nm]
tab.to_csv('coef_logit.csv',index=False); S['coef']=tab.round(4).to_dict('records')
S['ladder']=lad
# ---- figures: ROC (CV, L1/L3/L4 ), calibration (CV L4), forest (selected ORs), Cook
Pcv=cv5('L4'); P1=cv5('L1'); P3=cv5('L3')
fig,ax=plt.subplots(1,3,figsize=(13,4))
for P,lbl,c in [(P1,'L1 size only',G),(P3,'L3 + trigger, setting, geography',L),(Pcv,'L4 + season, year',B)]:
    fp,tp,_=roc_curve(y,P); ax[0].plot(fp,tp,color=c,label=f'{lbl} (AUC {roc_auc_score(y,P):.3f})')
ax[0].plot([0,1],[0,1],'k:',lw=.8); ax[0].legend(frameon=False,fontsize=7.5,loc='lower right'); ax[0].set_title('(a) 5-fold CV ROC'); ax[0].set_xlabel('False-positive rate'); ax[0].set_ylabel('True-positive rate')
q=pd.qcut(Pcv,10,duplicates='drop'); cal=pd.DataFrame({'p':Pcv,'y':y,'q':q}).groupby('q',observed=True).agg(p=('p','mean'),y=('y','mean'),n=('y','size'))
ax[1].plot([0,1],[0,1],'k:',lw=.8); ax[1].plot(cal.p,cal.y,'o-',color=B); ax[1].set_title('(b) Calibration (CV predictions, deciles)'); ax[1].set_xlabel('Predicted P(fatal)'); ax[1].set_ylabel('Observed share fatal')
S['cal_cv']=cal.round(3).reset_index(drop=True).to_dict('records')
# forest: size, trigger, setting, region
sel=[t for t in tab.term if any(t.startswith(s) for s in ['size_g','trig_g','sett_g','region['])]
t2=tab[tab.term.isin(sel)].iloc[::-1]
ax[2].errorbar(t2.OR,range(len(t2)),xerr=[t2.OR-t2.lo,t2.hi-t2.OR],fmt='o',color=B,ms=3,capsize=1.5,lw=.8); ax[2].set_xscale('log'); ax[2].axvline(1,color='k',ls=':',lw=.8); ax[2].set_yticks(range(len(t2))); ax[2].set_yticklabels([s.replace('size_g','size').replace('trig_g','trigger').replace('sett_g','setting') for s in t2.term],fontsize=6); ax[2].set_title('(c) Odds ratios (L4), 95% CI'); ax[2].set_xlabel('Odds ratio (log scale)')
plt.tight_layout(); plt.savefig('fig/m1.png',dpi=170); plt.close()
fig,ax=plt.subplots(1,3,figsize=(13,3.6))
ax[0].scatter(p,dev,s=3,alpha=.25,color=B); ax[0].axhline(0,color='k',lw=.6); ax[0].set_title('(a) Deviance residuals vs fitted'); ax[0].set_xlabel('Fitted P(fatal)'); ax[0].set_ylabel('Deviance residual')
ax[1].vlines(np.arange(len(cook)),0,cook,color=B,lw=.4); ax[1].axhline(4/len(y),color=R,ls='--',lw=.8); ax[1].set_title("(b) Cook's distance"); ax[1].set_xlabel('Observation index'); 
hlg=hl.reset_index(drop=True); ax[2].bar(hlg.index-.2,hlg.obs,.4,color=B,label='Observed'); ax[2].bar(hlg.index+.2,hlg.exp,.4,color=L,label='Expected'); ax[2].legend(frameon=False,fontsize=8); ax[2].set_title(f"(c) Hosmer-Lemeshow groups (p={ph:.2f})"); ax[2].set_xlabel('Risk decile')
plt.tight_layout(); plt.savefig('fig/m2.png',dpi=170); plt.close()
json.dump(S,open('S2a.json','w'),indent=1,default=str)
print(pd.DataFrame(lad).round(3).to_string()); print(json.dumps({k:S[k] for k in S if k not in('coef','hl_table','cal_cv')},default=str)[:3500])
print(tab.round(3).to_string())
