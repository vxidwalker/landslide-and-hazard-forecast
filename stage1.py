import numpy as np, pandas as pd, json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy import stats
from glmlib import *; from feat import *
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
B='#2a6f97'; L='#61a5c2'; R='#bc4749'; G='#8d99ae'
df=add_features(pd.read_pickle('base.pkl')); S={}
raw_rows=len(pd.read_csv('/mnt/user-data/uploads/Global_Landslide_Catalog_Cleaned_1.csv'))
S['raw_rows']=raw_rows; S['after_test']=len(df); S['test_removed']=raw_rows-len(df)
S['pre2010']=int((df.yr<2010).sum()); S['pre2007']=int((df.yr<2007).sum()); S['y2007_09']=int(df.yr.between(2007,2009).sum())
S['tail_censored']=int(((df.yr>=2010)&(df.event_date>='2017-08-01')).sum()); S['tail_aug']=int(((df.event_date>='2017-08-01')&(df.event_date<'2017-09-01')).sum()); S['tail_sep']=int((df.event_date>='2017-09-01').sum()); S['jun2017']=int(((df.event_date>='2017-06-01')&(df.event_date<'2017-07-01')).sum()); S['jul2017']=int(((df.event_date>='2017-07-01')&(df.event_date<'2017-08-01')).sum())
win=df[(df.yr>=2010)&(df.event_date<'2017-08-01')]; S['win']=len(win); S['oregon_win']=int(win.oregon.sum()); S['oregon_years']=win.groupby('yr').oregon.sum().astype(int).to_dict()
S['oregon_known']=int(win[win.oregon==1].fatality_count.notna().sum()); S['oregon_deaths']=float(win[win.oregon==1].fatality_count.sum())
S['oregon_above']=float((win[win.oregon==1].landslide_setting=='above_road').mean()); S['oregon_sizeunk']=float((win[win.oregon==1].landslide_size=='unknown').mean())
fin=win[win.oregon==0]; S['final_events']=len(fin); S['final_known']=int(fin.fatality_count.notna().sum()); S['last_event']=str(win.event_date.max()); S['last_event_raw']=str(df.event_date.max())
S['fin_fatal']=int((fin.fatality_count>0).sum()); S['fin_rate']=float((fin.fatality_count.dropna()>0).mean())
gm=win[win.source_name=='maps.google.com']; S['gmaps_n']=len(gm); S['gmaps_year']=int(gm.yr.iloc[0]); S['gmaps_country']=gm.country_name.value_counts().to_dict(); S['gmaps_fatal']=float((gm.fatality_count.dropna()>0).mean())
# year table
rows=[]
for y,g in df[df.yr>=2007].groupby('yr'):
    k=g[g.oregon==0].fatality_count.dropna(); n_o=len(g[g.oregon==0])
    rows.append(dict(yr=int(y),n=len(g),n_excl=n_o,oregon=int(g.oregon.sum()),known=len(k),known_share=len(k)/n_o,fatal_rate=(k>0).mean(),fatal_k=int((k>0).sum()),inj_miss=g.injury_count.isna().mean(),geo=g.country_name.notna().mean()))
yt=pd.DataFrame(rows); S['year_table']=yt.round(4).to_dict('records')
# tests: period contrast (excluding Oregon, known fatality)
k=df[(df.oregon==0)&df.fatality_count.notna()&(df.yr>=2007)&(df.event_date<'2017-08-01')].copy(); k['fatal']=(k.fatality_count>0).astype(int)
a=k[k.yr<=2009]; b=k[k.yr>=2010]
tab=np.array([[a.fatal.sum(),len(a)-a.fatal.sum()],[b.fatal.sum(),len(b)-b.fatal.sum()]])
chi2,p,_,_=stats.chi2_contingency(tab,correction=False); orr=(tab[0,0]*tab[1,1])/(tab[0,1]*tab[1,0]); se=np.sqrt((1/tab).sum()); 
S['period']=dict(rate_early=float(a.fatal.mean()),n_early=len(a),rate_late=float(b.fatal.mean()),n_late=len(b),chi2=float(chi2),p=float(p),OR=float(orr),lo=float(np.exp(np.log(orr)-1.96*se)),hi=float(np.exp(np.log(orr)+1.96*se)))
# Mantel-Haenszel across size strata
num=den=0; R_=S_=0; PR=0; PS_QR=0; QS=0
mh=[]
for s,g in k.groupby('size_g'):
    ea=g[g.yr<=2009]; la=g[g.yr>=2010]
    A=ea.fatal.sum(); Bc=len(ea)-A; C=la.fatal.sum(); D=len(la)-C; N=len(g)
    if len(ea)==0 or len(la)==0: continue
    mh.append((s,A,Bc,C,D,N))
Rn=sum(A*D/N for _,A,Bc,C,D,N in mh); Sn=sum(Bc*C/N for _,A,Bc,C,D,N in mh); orMH=Rn/Sn
Pt=sum((A+D)*A*D/N**2 for _,A,Bc,C,D,N in mh); Qt=sum((Bc+C)*Bc*C/N**2 for _,A,Bc,C,D,N in mh)
PSQR=sum(((A+D)*Bc*C+(Bc+C)*A*D)/N**2 for _,A,Bc,C,D,N in mh)
var=Pt/(2*Rn**2)+PSQR/(2*Rn*Sn)+Qt/(2*Sn**2); S['mh']=dict(OR=float(orMH),lo=float(np.exp(np.log(orMH)-1.96*np.sqrt(var))),hi=float(np.exp(np.log(orMH)+1.96*np.sqrt(var))),strata=[(s,int(A+Bc),int(C+D)) for s,A,Bc,C,D,N in mh])
# adjusted logistic: period + size + trigger + setting + region
k['late']=(k.yr>=2010).astype(float)
X,nm=design(k,cont=['late','logpop','pop_missing'],cats={'size_g':SIZE,'trig_g':TRIG,'sett_g':SETT,'region':sorted(k.region.unique())},ref={'region':'North America'})
fit=logit_fit(X,k.fatal.values.astype(float),ridge=1e-6); i=nm.index('late'); S['adj_period']=dict(OR=float(np.exp(fit['beta'][i])),lo=float(np.exp(fit['beta'][i]-1.96*fit['se'][i])),hi=float(np.exp(fit['beta'][i]+1.96*fit['se'][i])),n=len(k))
# change-point scan
cps=[]
yrs=sorted(k.yr.unique())
def binll(f,n): 
    return 0 if n==0 else (f*np.log(max(f/n,1e-12))+(n-f)*np.log(max(1-f/n,1e-12)))
l0=binll(k.fatal.sum(),len(k))
for c in range(2008,2014):
    a=k[k.yr<c]; b=k[k.yr>=c]; g2=2*(binll(a.fatal.sum(),len(a))+binll(b.fatal.sum(),len(b))-l0)
    cps.append((c,float(g2),float(a.fatal.mean()),float(b.fatal.mean())))
S['changepoint']=cps
# within-window trend (final frame)
w=fin[fin.fatality_count.notna()].copy(); w['fatal']=(w.fatality_count>0).astype(float)
Xt=np.column_stack([np.ones(len(w)),w.year_c.values]); ft=logit_fit(Xt,w.fatal.values); S['trend']=dict(OR_per_year=float(np.exp(ft['beta'][1])),lo=float(np.exp(ft['beta'][1]-1.96*ft['se'][1])),hi=float(np.exp(ft['beta'][1]+1.96*ft['se'][1])),p=float(2*(1-stats.norm.cdf(abs(ft['beta'][1]/ft['se'][1])))),n=len(w))
Xc,nmc=design(w,cats={'yr':list(range(2010,2018))}); fc=logit_fit(Xc,w.fatal.values); lr=2*(fc['ll']-ft['ll']); S['trend']['lr_cat_vs_lin']=float(lr); S['trend']['lr_df']=6; S['trend']['lr_p']=float(1-stats.chi2.cdf(lr,6))
w['year_adj']=w.year_c
Xa,nma=design(w,cont=['year_c','logpop','pop_missing'],cats={'size_g':SIZE,'trig_g':TRIG,'sett_g':SETT,'region':sorted(w.region.unique())},ref={'region':'North America'})
fa=logit_fit(Xa,w.fatal.values,ridge=1e-6); j=nma.index('year_c'); S['trend']['adj_OR']=float(np.exp(fa['beta'][j])); S['trend']['adj_lo']=float(np.exp(fa['beta'][j]-1.96*fa['se'][j])); S['trend']['adj_hi']=float(np.exp(fa['beta'][j]+1.96*fa['se'][j])); S['trend']['adj_p']=float(2*(1-stats.norm.cdf(abs(fa['beta'][j]/fa['se'][j]))))
# Pettitt on monthly counts (window, excl Oregon)
m=fin.set_index('event_date').resample('MS').size(); m=m[m.index<='2017-07-01']; x=m.values; n=len(x)
r=stats.rankdata(x); U=np.array([2*r[:t].sum()-t*(n+1) for t in range(1,n)]); K=np.abs(U).max(); t0=int(np.abs(U).argmax())+1
S['pettitt']=dict(K=float(K),t=str(m.index[t0-1].date()),p=float(min(1,2*np.exp(-6*K**2/(n**3+n**2)))),n=n,mean_before=float(x[:t0].mean()),mean_after=float(x[t0:].mean()))
mall=win.set_index('event_date').resample('MS').size(); mall=mall[mall.index<='2017-07-01']; x2=mall.values; r2=stats.rankdata(x2); U2=np.array([2*r2[:t].sum()-t*(n+1) for t in range(1,n)]); K2=np.abs(U2).max(); t2=int(np.abs(U2).argmax())+1
S['pettitt_all']=dict(K=float(K2),t=str(mall.index[t2-1].date()),p=float(min(1,2*np.exp(-6*K2**2/(n**3+n**2)))))
S['monthly_n']=n; S['month_range']=[str(m.index[0].date()),str(m.index[-1].date())]
json.dump(S,open('S1.json','w'),indent=1,default=str)
fin.to_pickle('fin.pkl'); win.to_pickle('win.pkl'); df.to_pickle('all.pkl')
# figure
fig,ax=plt.subplots(1,3,figsize=(13,3.8))
yy=yt; ax[0].bar(yy.yr,yy.n_excl,color=B,label='Other sources'); ax[0].bar(yy.yr,yy.oregon,bottom=yy.n_excl,color=R,label='Oregon DOT'); ax[0].axvspan(2006.5,2009.5,color=G,alpha=.25); ax[0].set_title('(a) Events per year'); ax[0].legend(frameon=False,fontsize=8); ax[0].set_xticks(range(2007,2018,2))
lo=[wilson(r.fatal_k,r.known)[0] for r in yy.itertuples()]; hi=[wilson(r.fatal_k,r.known)[1] for r in yy.itertuples()]
ax[1].errorbar(yy.yr,yy.fatal_rate*100,yerr=[(yy.fatal_rate-np.array(lo))*100,(np.array(hi)-yy.fatal_rate)*100],fmt='o-',color=R,capsize=2); ax[1].axvspan(2006.5,2009.5,color=G,alpha=.25); ax[1].set_ylim(0,100); ax[1].set_title('(b) % fatal among known counts (95% CI)'); ax[1].set_xticks(range(2007,2018,2))
ax[2].plot(yy.yr,yy.known_share*100,'o-',color=B,label='Fatality count known'); ax[2].plot(yy.yr,(1-yy.inj_miss)*100,'s-',color=L,label='Injury count known'); ax[2].axvspan(2006.5,2009.5,color=G,alpha=.25); ax[2].set_ylim(0,105); ax[2].legend(frameon=False,fontsize=8); ax[2].set_title('(c) Recording completeness (%)'); ax[2].set_xticks(range(2007,2018,2))
plt.tight_layout(); plt.savefig('fig/b1.png',dpi=170); plt.close()
print(json.dumps({k:S[k] for k in S if k!='year_table'},default=str,indent=0)[:5000]); print(yt.round(3))
