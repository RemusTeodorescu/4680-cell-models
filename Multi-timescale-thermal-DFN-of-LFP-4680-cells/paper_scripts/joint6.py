"""Fit on dynamics: voltage changes relative to the start of each segment (removes OCV mapping errors),
plus the absolute rest-end voltages of the GITT (pins the hysteresis gap)."""
import numpy as np, json, twreg as R, joint2 as J2
from scipy.optimize import nnls
A,C,mA,mC=J2.A,J2.C,J2.mA,J2.mC; TAUS=J2.TAUS; HREF=0.008
def refs(P,blk):
    d=P['d']; t=d.t.values; V=d.V.values; S=P['S']
    b=json.load(open(f'blk_{blk}_base.json')); tb=np.array(b['t']); Vb=np.array(b['V'])
    t0=np.array([S[i][0]-0.3 for i in P['si']])
    y0=np.interp(t0,t,V)-np.interp(t0,tb,Vb)
    return t0,y0
cache={}
def M(P,ts,kappa,key):
    k=(key,kappa)
    if k not in cache: cache[k]=R.modes(P['S'],ts,kappa,TAUS)
    return cache[k]
def feats(P,ts,M_,b1,b2,Qrem):
    th=R.theta_of(P['S'],ts,Qrem)[:,None]-0.5
    return (M_*(1+b1*th)-b2*th*np.abs(M_))*HREF
prepd={}
for nm,P,m,Q in (('A',A,mA,0.0),('C',C,mC,6.85)):
    t0,y0=refs(P,nm); prepd[nm]=(P,m,Q,t0,y0)
def design(kappa,b1,b2):
    rows=[];ys=[];tags=[]
    for nm,(P,m,Q,t0,y0) in prepd.items():
        X=feats(P,P['ts'],M(P,P['ts'],kappa,nm+'s'),b1,b2,Q); X0=feats(P,t0,M(P,t0,kappa,nm+'0'),b1,b2,Q)
        keep=m.copy()
        if nm=='A': keep&=np.array([not (P['S'][i][1]>300 and P['S'][i][2]!=0) for i in P['si']])
        Xr=(X-X0)[keep]; yr=(P['y']-y0)[keep]; w=1/np.sqrt(keep.sum())
        rows.append(Xr*w); ys.append(yr*w); tags.append((nm,Xr,yr))
    # absolute GITT rest ends
    P,m,Q,t0,y0=prepd['C']; S=P['S']; ends=[]
    for j,s in enumerate(S):
        if 97<=j<=170 and s[2]==0 and s[1]>3000: ends.append(s[0]+s[1]-1)
    te=np.array(ends); d=P['d']; b=json.load(open('blk_C_base.json'))
    ye=np.interp(te,d.t.values,d.V.values)-np.interp(te,np.array(b['t']),np.array(b['V']))
    Xe=feats(P,te,M(P,te,kappa,'Ce'),b1,b2,Q); w=1/np.sqrt(len(te))
    rows.append(Xe*w); ys.append(ye*w); tags.append(('Cend',Xe,ye))
    return rows,ys,tags
def solve(kappa,b1,b2,lam=3):
    rows,ys,tags=design(kappa,b1,b2); n=len(TAUS); D=np.zeros((n-2,n))
    for i in range(n-2): D[i,i:i+3]=[1,-2,1]
    a,_=nnls(np.vstack(rows+[lam*D*1e-3]),np.concatenate(ys+[np.zeros(n-2)]))
    return {nm:1e3*np.sqrt(np.mean((y-X@a)**2)) for nm,X,y in tags},a
if __name__=='__main__':
    import recov_reg as RR
    for kappa in [100,160,250]:
        for b1,b2 in [(0,0),(0.4,0),(0.8,0),(0.4,0.5),(0.8,0.5),(0.4,1.0)]:
            r,a=solve(kappa,b1,b2); out,rr=RR.recov(a,kappa,b1,b2)
            print(kappa,b1,b2,' '.join('%s %.2f'%kv for kv in r.items()),'| recov',np.round(rr,1),np.round(a,2))
