"""Minimal GLM / count-model toolkit (NumPy + SciPy only; statsmodels is not available here)."""
import numpy as np, pandas as pd
from scipy import optimize, special, stats
expit=special.expit

# ---------- design matrices
def design(df, cont=(), cats=None, ref=None, intercept=True):
    """cats: dict col->list of ordered levels (first = reference unless ref given)."""
    cols=[]; names=[]
    if intercept: cols.append(np.ones(len(df))); names.append('Intercept')
    for c in cont: cols.append(df[c].astype(float).values); names.append(c)
    for c,levels in (cats or {}).items():
        r=(ref or {}).get(c,levels[0])
        for l in levels:
            if l==r: continue
            cols.append((df[c].values==l).astype(float)); names.append(f'{c}[{l}]')
    return np.column_stack(cols), names

# ---------- logistic regression (IRLS)
def logit_fit(X,y,ridge=0.0,maxit=200,tol=1e-9):
    n,p=X.shape; beta=np.zeros(p); beta[0]=np.log(y.mean()/(1-y.mean())) if X[:,0].std()==0 else 0
    for it in range(maxit):
        eta=np.clip(X@beta,-30,30); mu=expit(eta); W=np.maximum(mu*(1-mu),1e-10)
        z=eta+(y-mu)/W; XtW=X.T*W
        A=XtW@X+ridge*np.eye(p); bn=np.linalg.solve(A,XtW@z)
        if np.max(np.abs(bn-beta))<tol: beta=bn; break
        beta=bn
    eta=np.clip(X@beta,-30,30); mu=expit(eta); W=np.maximum(mu*(1-mu),1e-10)
    A=(X.T*W)@X+ridge*np.eye(p); cov=np.linalg.inv(A)
    hat=W*np.einsum('ij,jk,ik->i',X,cov,X)
    ll=float(np.sum(y*np.log(np.clip(mu,1e-300,1))+(1-y)*np.log(np.clip(1-mu,1e-300,1))))
    return dict(beta=beta,cov=cov,se=np.sqrt(np.diag(cov)),mu=mu,hat=hat,ll=ll,k=p,n=n,iters=it+1,converged=it<maxit-1)
def logit_pred(beta,X): return expit(np.clip(X@beta,-30,30))
def logit_resid(fit,y):
    mu=fit['mu']; dev=np.sign(y-mu)*np.sqrt(-2*(y*np.log(np.clip(mu,1e-300,1))+(1-y)*np.log(np.clip(1-mu,1e-300,1))))
    pear=(y-mu)/np.sqrt(mu*(1-mu)); h=fit['hat']; cook=pear**2*h/(fit['k']*(1-h)**2)
    return dev,pear,cook
def vif(X,names):
    out={}
    for j,nm in enumerate(names):
        if nm=='Intercept': continue
        idx=[i for i in range(X.shape[1]) if i!=j]; A=X[:,idx]; b=np.linalg.lstsq(A,X[:,j],rcond=None)[0]
        r2=1-((X[:,j]-A@b)**2).sum()/((X[:,j]-X[:,j].mean())**2).sum(); out[nm]=1/(1-r2)
    return out
def hosmer_lemeshow(y,p,g=10):
    q=pd.qcut(p,g,duplicates='drop'); d=pd.DataFrame({'y':y,'p':p,'q':q}).groupby('q',observed=True).agg(n=('y','size'),obs=('y','sum'),exp=('p','sum'))
    chi=(((d.obs-d.exp)**2)/(d.exp*(1-d.exp/d.n))).sum(); df=len(d)-2
    return chi,df,1-stats.chi2.cdf(chi,df),d

# ---------- NB2 family
def _lnb(y,mu,r):
    return special.gammaln(y+r)-special.gammaln(r)-special.gammaln(y+1)+r*np.log(r/(r+mu))+y*np.log(mu/(r+mu))
def _num_grad(f,th,eps=1e-6):
    g=np.zeros_like(th)
    for i in range(len(th)):
        h=eps*max(1,abs(th[i])); a=th.copy(); b=th.copy(); a[i]+=h; b[i]-=h; g[i]=(f(a)-f(b))/(2*h)
    return g
def num_hessian(f,th,eps=1e-4):
    p=len(th); H=np.zeros((p,p)); f0=f(th)
    hs=eps*np.maximum(1,np.abs(th))
    for i in range(p):
        for j in range(i,p):
            a=th.copy();b=th.copy();c=th.copy();d=th.copy()
            a[i]+=hs[i];a[j]+=hs[j]; b[i]+=hs[i];b[j]-=hs[j]; c[i]-=hs[i];c[j]+=hs[j]; d[i]-=hs[i];d[j]-=hs[j]
            H[i,j]=H[j,i]=(f(a)-f(b)-f(c)+f(d))/(4*hs[i]*hs[j])
    return H
class CountModel:
    """kind in {'poisson','nb','ztnb','ztpois','zinb','zip'}; X count design, Z inflation design (zi models)."""
    def __init__(self,kind,X,y,Z=None,names=None,znames=None):
        self.kind=kind; self.X=X; self.y=np.asarray(y,float); self.Z=Z; self.names=names; self.znames=znames
        self.p=X.shape[1]; self.q=0 if Z is None else Z.shape[1]
    # parameter vector: [beta (p), gamma (q), log_alpha (1 for nb-type)]
    def has_alpha(self): return self.kind in ('nb','ztnb','zinb')
    def _split(self,th):
        b=th[:self.p]; g=th[self.p:self.p+self.q]; la=th[-1] if self.has_alpha() else None
        return b,g,la
    def ll_i(self,th):
        b,g,la=self._split(th); y=self.y; mu=np.exp(np.clip(self.X@b,-20,20)); k=self.kind
        if k=='poisson': return y*np.log(mu)-mu-special.gammaln(y+1)
        r=np.exp(-la) if la is not None else None
        if k=='nb': return _lnb(y,mu,r)
        if k=='ztpois': return y*np.log(mu)-mu-special.gammaln(y+1)-np.log1p(-np.exp(-mu))
        if k=='ztnb':
            lp0=r*np.log(r/(r+mu)); return _lnb(y,mu,r)-np.log1p(-np.exp(np.minimum(lp0,-1e-12)))
        pi=expit(np.clip(self.Z@g,-30,30))
        if k=='zip':
            l0=np.log(pi+(1-pi)*np.exp(-mu)); lp=np.log1p(-pi)+y*np.log(mu)-mu-special.gammaln(y+1)
        else:
            l0=np.log(pi+(1-pi)*np.exp(r*np.log(r/(r+mu)))); lp=np.log1p(-pi)+_lnb(y,mu,r)
        return np.where(y==0,l0,lp)
    def fit(self,start=None,se=True,newton=8):
        p=self.p; th0=np.zeros(p+self.q+(1 if self.has_alpha() else 0))
        try:
            yy=self.y; b0=np.linalg.lstsq(self.X,np.log(yy+0.5),rcond=None)[0]; th0[:p]=np.clip(b0,-6,6)
        except Exception: pass
        if self.has_alpha(): th0[-1]=0.0
        if start is not None: th0=start.copy()
        f=lambda th:-self.ll_i(th).sum()
        best=None
        for method in ('BFGS','L-BFGS-B'):
            try:
                r=optimize.minimize(f,th0,method=method,options=dict(maxiter=5000))
                if best is None or r.fun<best.fun-1e-9: best=r
            except Exception as e: pass
        th=best.x.copy(); g=np.zeros_like(th)
        for _ in range(newton):   # Newton polish with numeric gradient / Hessian
            g=_num_grad(f,th)
            if np.max(np.abs(g))<1e-5: break
            H=num_hessian(f,th)
            try: step=np.linalg.solve(H,g)
            except np.linalg.LinAlgError: break
            t=1.0; f0=f(th)
            while t>1e-3 and not f(th-t*step)<f0: t/=2
            if f(th-t*step)<f0: th=th-t*step
            else: break
        g=_num_grad(f,th)
        self.theta=th; self.ll=-f(th); self.grad_max=float(np.max(np.abs(g))); self.converged=self.grad_max<0.05; self.k=len(th); self.n=len(self.y)
        if se:
            H=num_hessian(f,self.theta)
            try: self.cov=np.linalg.inv(H)
            except np.linalg.LinAlgError: self.cov=np.linalg.pinv(H)
            self.se_=np.sqrt(np.abs(np.diag(self.cov)))
        return self
    def aic(self): return -2*self.ll+2*self.k
    def bic(self): return -2*self.ll+np.log(self.n)*self.k
    def mean(self,X=None):
        X=self.X if X is None else X; b=self.theta[:self.p]; mu=np.exp(np.clip(X@b,-20,20))
        return mu
    def alpha(self): return np.exp(self.theta[-1]) if self.has_alpha() else None
    def table(self):
        nm=list(self.names)+[f'infl:{z}' for z in (self.znames or [])]+(['log_alpha'] if self.has_alpha() else [])
        z=self.theta/self.se_; return pd.DataFrame({'coef':self.theta,'se':self.se_,'z':z,'p':2*(1-stats.norm.cdf(np.abs(z)))},index=nm)
    # distribution pieces for residuals / expected counts
    def pmf_cdf(self,ymax,X=None,Z=None):
        """return (n x (ymax+1)) pmf matrix"""
        X=self.X if X is None else X; Z=self.Z if Z is None else Z
        b,g,la=self._split(self.theta); mu=np.exp(np.clip(X@b,-20,20)); ys=np.arange(ymax+1)[None,:]; k=self.kind
        if k in('poisson','ztpois','zip'): base=stats.poisson.pmf(ys,mu[:,None]); 
        else:
            r=np.exp(-la); base=stats.nbinom.pmf(ys,r,r/(r+mu[:,None]))
        if k in('poisson','nb'): return base
        if k.startswith('zt'):
            p0=base[:,[0]]; out=base/(1-p0); out[:,0]=0; return out
        pi=expit(np.clip(Z@g,-30,30))[:,None]; out=(1-pi)*base; out[:,[0]]+=pi; return out
def dunn_smyth(model,seed=0,ymax=None,X=None,Z=None,y=None):
    y=model.y if y is None else y; ymax=int(y.max()) if ymax is None else ymax
    rng=np.random.default_rng(seed); pm=model.pmf_cdf(ymax,X,Z); cdf=np.cumsum(pm,axis=1)
    yi=y.astype(int); hi=cdf[np.arange(len(y)),yi]; lo=np.where(yi>0,cdf[np.arange(len(y)),np.maximum(yi-1,0)],0.0)
    u=np.clip(lo+rng.uniform(size=len(y))*(hi-lo),1e-12,1-1e-12); return stats.norm.ppf(u)
def logit_hurdle_ll(y_pos_flag,p): return np.sum(y_pos_flag*np.log(p)+(1-y_pos_flag)*np.log(1-p))

# ---------- vectorised CDFs (no n x ymax matrices)
def cdf_at(model,yv,X=None,Z=None,theta=None):
    X=model.X if X is None else X; Z=model.Z if Z is None else Z; th=model.theta if theta is None else theta
    p=model.p; b=th[:p]; g=th[p:p+model.q]; k=model.kind; mu=np.exp(np.clip(X@b,-20,20)); yv=np.asarray(yv,float)
    if k in ('nb','ztnb','zinb'):
        r=np.exp(-th[-1]); F=lambda v: np.where(v<0,0.0,stats.nbinom.cdf(np.maximum(v,0),r,r/(r+mu)))
    else:
        F=lambda v: np.where(v<0,0.0,stats.poisson.cdf(np.maximum(v,0),mu))
    if k in ('nb','poisson'): return F(yv)
    if k.startswith('zt'):
        f0=F(np.zeros_like(yv)); return np.where(yv<1,0.0,(F(yv)-f0)/(1-f0))
    pi=expit(np.clip(Z@g,-30,30)); return np.where(yv<0,0.0,pi+(1-pi)*F(yv))
def ds_from_cdf(cdf_fn,y,seed=0):
    rng=np.random.default_rng(seed); hi=cdf_fn(y); lo=cdf_fn(y-1); u=np.clip(lo+rng.uniform(size=len(y))*(hi-lo),1e-12,1-1e-12); return stats.norm.ppf(u)
class Hurdle:
    """logit(P(y>0)) + zero-truncated NB for y>0"""
    def __init__(self,Xz,Xc,y,znames,cnames):
        self.Xz=Xz; self.Xc=Xc; self.y=np.asarray(y,float); pos=self.y>0
        self.lg=logit_fit(Xz,pos.astype(float),ridge=1e-6); self.zt=CountModel('ztnb',Xc[pos],self.y[pos],names=cnames).fit(); self.znames=znames; self.cnames=cnames
        self.ll=self.lg['ll']+self.zt.ll; self.k=self.lg['k']+self.zt.k; self.n=len(self.y)
    def aic(self): return -2*self.ll+2*self.k
    def bic(self): return -2*self.ll+np.log(self.n)*self.k
    def q(self,Xz): return logit_pred(self.lg['beta'],Xz)
    def logpmf(self,y,Xz,Xc):
        q=np.clip(self.q(Xz),1e-12,1-1e-12); t=CountModel('ztnb',Xc,np.maximum(y,1),names=self.cnames); lz=t.ll_i(self.zt.theta)
        return np.where(y>0,np.log(q)+lz,np.log(1-q))
    def cdf(self,yv,Xz,Xc):
        q=self.q(Xz); t=CountModel('ztnb',Xc,np.maximum(yv,1),names=self.cnames); F=cdf_at(t,yv,X=Xc,theta=self.zt.theta)
        return np.where(np.asarray(yv)<0,0.0,(1-q)+q*F)
    def mean(self,Xz,Xc):
        mu=np.exp(np.clip(Xc@self.zt.theta[:self.zt.p],-20,20)); a=np.exp(self.zt.theta[-1]); r=1/a; p0=(r/(r+mu))**r; return self.q(Xz)*mu/(1-p0)
