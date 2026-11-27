"""Regression tests: direction-dependent switching (kd lithiation, kc delithiation) and h(theta) scaling of slow populations."""
import numpy as np, json, sys, twreg as R
_orig=R.modes
def modes_dir(S, ts, kappa, taus, pre=True, m0=None):
    if not isinstance(kappa,tuple): return _orig(S,ts,kappa,taus,pre,m0)
    kd,kc=kappa; r1=2.3383e-4
    seg=[(s[0],s[1],-s[2]/15.11*r1) for s in S]
    out=np.zeros((len(ts),len(taus)))
    for j,tau in enumerate(taus):
        m=0.0 if m0 is None else m0[j]
        def lm(r): k=kd if r>0 else kc; lam=k*abs(r)+1/tau; return lam,-k*r/lam
        if pre:
            for (dur,r) in [(3600.0,-r1),(3600.0,0.0)]:
                lam,mss=lm(r); m=mss+(m-mss)*np.exp(-lam*dur)
        k=0; order=np.argsort(ts); tsrt=ts[order]; res=np.empty(len(ts))
        for (t0,dur,r) in seg:
            lam,mss=lm(r)
            while k<len(tsrt) and tsrt[k]<=t0+dur:
                res[k]=mss+(m-mss)*np.exp(-lam*max(tsrt[k]-t0,0)); k+=1
            m=mss+(m-mss)*np.exp(-lam*dur)
        while k<len(tsrt): res[k]=m; k+=1
        out[order,j]=res
    return out
R.modes=modes_dir
import joint6 as J, recov_reg as RR
res=[]
for kd in [160,250,400]:
    for kc in [100,160,250]:
        for beta in [0.6,1.2,1.8]:
            b=beta/2; r,a=J.solve((kd,kc),b,b,3); out,rr=RR.recov(a,(kd,kc),b,b)
            c=r['A']+r['C']+0.5*rr[1]+0.5*rr[3]
            print(kd,kc,beta,' '.join('%s %.2f'%kv for kv in r.items()),'| recov',np.round(rr,1),'| cost %.2f'%c,flush=True)
            res.append((c,kd,kc,beta,a.tolist()))
best=min(res); json.dump(dict(cost=best[0],kd=best[1],kc=best[2],beta=best[3],a=best[4]),open('joint8b_best.json','w')); print('best',best[:4])
