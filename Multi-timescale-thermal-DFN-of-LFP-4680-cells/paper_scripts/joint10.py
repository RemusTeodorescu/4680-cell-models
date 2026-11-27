"""slow populations with amplitude varying with theta (hat basis), NNLS"""
import numpy as np, json, twreg as R, joint6 as J, recov_reg as RR
from scipy.optimize import nnls
TAUS=J.TAUS; HREF=0.008
def run(knots,slow_from,lam_t,kappa=160,b=0.6,lam=3):
    knots=np.array(knots); ns=int((TAUS>=slow_from).sum()); nf=len(TAUS)-ns; nk=len(knots)
    def hats(th):
        th=np.clip(th,knots[0],knots[-1]); B=np.zeros((len(th),nk))
        for i in range(nk):
            if i>0: m=(th>=knots[i-1])&(th<=knots[i]); B[m,i]=(th[m]-knots[i-1])/(knots[i]-knots[i-1])
            if i<nk-1: m=(th>=knots[i])&(th<=knots[i+1]); B[m,i]=np.maximum(B[m,i],(knots[i+1]-th[m])/(knots[i+1]-knots[i]))
        return B
    def expand(X,th):
        B=hats(th); cols=[X[:,:nf]]
        for k in range(nf,len(TAUS)): cols.append(X[:,k:k+1]*B)
        return np.hstack(cols)
    rows=[];ys=[];tags=[]
    for nm,(P,m,Q,t0,y0) in J.prepd.items():
        X=J.feats(P,P['ts'],J.M(P,P['ts'],kappa,nm+'s'),b,b,Q); X0=J.feats(P,t0,J.M(P,t0,kappa,nm+'0'),b,b,Q)
        th=R.theta_of(P['S'],P['ts'],Q); th0=R.theta_of(P['S'],t0,Q)
        keep=m.copy()
        if nm=='A': keep&=np.array([not (P['S'][i][1]>300 and P['S'][i][2]!=0) for i in P['si']])
        Xr2=expand(X,th)-expand(X0,th0)
        rows.append(Xr2[keep]/np.sqrt(keep.sum())); ys.append((P['y']-y0)[keep]/np.sqrt(keep.sum())); tags.append((nm,Xr2[keep],(P['y']-y0)[keep]))
    n=nf+(len(TAUS)-nf)*nk
    D=[]
    for i in range(len(TAUS)-2): 
        pass
    a,_=nnls(np.vstack(rows+[lam_t*np.eye(n)*1e-3]),np.concatenate(ys+[np.zeros(n)]))
    rms={nm:1e3*np.sqrt(np.mean((y-X@a)**2)) for nm,X,y in tags}
    # recovery
    out=[]; S=RR.S
    for j,s in enumerate(S):
        if s[2]==0 and s[1]>3000 and j>0 and abs(S[j-1][2])>1 and S[j-1][1]>800 and s[0]+3590<RR.tb[-1] and s[0]>3000:
            ts=s[0]+np.array([-0.3,1,10,100,1000,3590]); th=R.theta_of(S,ts,6.85)
            X=expand(J.feats(dict(S=S),ts,R.modes(S,ts,kappa,TAUS),b,b,6.85),th)
            vm=np.interp(ts,RR.t,RR.V); vmod=np.interp(ts,RR.tb,RR.Vb)+X@a
            soc=100*(1-(th[0]-0.0875)/(0.8935-0.0875))
            out.append((soc,np.abs(vm[1:]-vm[0])*1e3,np.abs(vmod[1:]-vmod[0])*1e3))
    e=np.array([o[2]-o[1] for o in out if 1<o[0]<97])
    return rms,np.sqrt(np.mean(e**2,axis=0)),a
for knots,sf,lt in [([0.09,0.9],300,1.0),([0.09,0.3,0.5,0.7,0.9],1000,1.0),([0.09,0.3,0.5,0.7,0.9],300,1.0),([0.09,0.2,0.35,0.5,0.6,0.7,0.8,0.9],1000,1.0),([0.09,0.2,0.35,0.5,0.6,0.7,0.8,0.9],300,3.0)]:
    rms,rr,a=run(knots,sf,lt); print(len(knots),sf,lt,{k:round(v,2) for k,v in rms.items()},np.round(rr,1),flush=True)
