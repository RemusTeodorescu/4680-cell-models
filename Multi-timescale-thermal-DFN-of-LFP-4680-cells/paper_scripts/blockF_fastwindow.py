"""Block F, fast window at the five states of charge (paper 1.1, Table 'fastsoc'):
 - fundamental impedance of the +-0.5C square waves against the small-signal impedance (EIS) at the same frequency,
 - change of the 10 Hz ripple impedance under a superimposed 1C discharge / charge,
 - resistance and log-mean time constant of the DRT group between 3 and 40 ms.
Inputs: work/FC4680_block_F.pkl (t, I in A, V, T) and work/FC4680_block_F_EIS_{soc}SOC.pkl (EC-Lab export)."""
import pandas as pd, numpy as np, json
from scipy.optimize import nnls
W='/home/claude/p11/work/'; socs=[90,70,50,30,10]
d=pd.read_pickle(W+'FC4680_block_F.pkl'); t=d.t.values; I=d.I.values; V=d.V.values
dt=np.diff(t); fast=dt<0.005
edges=np.flatnonzero(np.diff(np.r_[0,fast.astype(int),0])); segs=[(edges[i],edges[i+1]) for i in range(0,len(edges),2) if edges[i+1]-edges[i]>20000]
eis={s:pd.read_pickle(W+f'FC4680_block_F_EIS_{s}SOC.pkl') for s in socs}
def zint(e,f):
    ff=e['freq/Hz'].values; o=np.argsort(ff); lf=np.log(ff[o])
    return np.interp(np.log(f),lf,e['Re(Z)/Ohm'].values[o])-1j*np.interp(np.log(f),lf,e['-Im(Z)/Ohm'].values[o])
sq={}; k=0
for a,b in segs:                                   # square waves without DC
    Is=I[a:b]
    if abs(Is.mean())>5: continue
    ts=t[a:b]; Vs=V[a:b]; on=np.abs(Is)>3; i0=np.argmax(on); i1=len(on)-np.argmax(on[::-1]); ts,Vs,Is=ts[i0:i1],Vs[i0:i1],Is[i0:i1]
    sg=np.sign(Is); zc=np.flatnonzero((sg[1:]>0)&(sg[:-1]<0)); z0=zc[len(zc)//10]; z1=zc[-1]
    f0=(len(zc)-1-len(zc)//10)/(ts[z1]-ts[z0]); fn=[1,10,100][np.argmin(np.abs(np.log(f0/np.array([1,10,100]))))]
    tt=ts[z0:z1]; vv=Vs[z0:z1]-Vs[z0:z1].mean(); ii=Is[z0:z1]-Is[z0:z1].mean(); fs=1/np.median(np.diff(tt))
    H=[h for h in range(1,40,2) if h*f0<0.45*fs]     # fundamental and odd harmonics below Nyquist, plus linear drift
    X=np.column_stack([np.ones_like(tt),tt-tt.mean()]+[g(2*np.pi*h*f0*tt) for h in H for g in (np.cos,np.sin)])
    cv=np.linalg.lstsq(X,vv,rcond=None)[0]; ci=np.linalg.lstsq(X,ii,rcond=None)[0]
    soc=socs[k//3]; k+=1; sq[(soc,fn)]=(f0,abs(ci[2]-1j*ci[3]),(cv[2]-1j*cv[3])/(ci[2]-1j*ci[3]),zint(eis[soc],f0))
rp={}; k=0
for a,b in segs:                                   # 10 Hz ripple on a 1C pulse
    Is=I[a:b]
    if abs(Is.mean())<5: continue
    ts=t[a:b]-t[a]; Vs=V[a:b]; soc=socs[k//2]; dirn='dis' if Is.mean()<0 else 'chg'; k+=1
    ts=ts-ts[np.argmax(np.abs(Is)>3)]; f0=sq[(soc,10)][0]; Zs=[]
    for w0 in np.arange(5,58,1.0):                   # 1 s windows, cubic drift
        m=(ts>=w0)&(ts<w0+1.0+1e-9); tt=ts[m]
        if m.sum()<900: continue
        X=np.column_stack([np.ones_like(tt),tt-w0,(tt-w0)**2,(tt-w0)**3]+[g(2*np.pi*h*f0*tt) for h in (1,3,5,7,9,11) for g in (np.cos,np.sin)])
        cv=np.linalg.lstsq(X,Vs[m],rcond=None)[0]; ci=np.linalg.lstsq(X,Is[m],rcond=None)[0]; Zs.append((cv[4]-1j*cv[5])/(ci[4]-1j*ci[5]))
    rp[(soc,dirn)]=np.mean(Zs)
def drt(f,Z,lam=30):
    m=f<=1300; f=f[m]; Z=Z[m]; w=2*np.pi*f; tau=np.logspace(-5,3,121)
    K=1/(1+1j*np.outer(w,tau)); A=np.hstack([np.ones((len(w),1)),(1j*w)[:,None]*1e-6,K])
    Ar=np.vstack([A.real,A.imag]); b=np.r_[Z.real,Z.imag]; wt=1/np.abs(np.r_[Z,Z]); Ar*=wt[:,None]; b=b*wt
    D=np.zeros((len(tau)-2,A.shape[1]))
    for i in range(len(tau)-2): D[i,2+i:5+i]=[1,-2,1]
    x,_=nnls(np.vstack([Ar,lam*D]),np.r_[b,np.zeros(len(tau)-2)]); return tau,x[2:],x[0]
print('SOC  group(mOhm) centre(ms)   |Z| sq/EIS at 1, 10, 100 Hz (mOhm)          change under 1C dis/chg (%)   R0(DRT)')
for s in socs:
    e=eis[s]; f=e['freq/Hz'].values; Z=e['Re(Z)/Ohm'].values-1j*e['-Im(Z)/Ohm'].values; tau,x,R0=drt(f,Z); m=(tau>=3e-3)&(tau<=4e-2)
    z0=abs(sq[(s,10)][2])
    print('%3d  %.2f  %5.1f   '%(s,x[m].sum()*1e3,np.exp((x[m]*np.log(tau[m])).sum()/x[m].sum())*1e3)+'  '.join('%.2f/%.2f (%+.2f %%)'%(abs(sq[(s,fq)][2])*1e3,abs(sq[(s,fq)][3])*1e3,100*(abs(sq[(s,fq)][2])/abs(sq[(s,fq)][3])-1)) for fq in (1,10,100))
          +'   %+.1f / %+.1f   %.3f'%(100*(abs(rp[(s,'dis')])/z0-1),100*(abs(rp[(s,'chg')])/z0-1),R0*1e3))
print('square-wave frequencies (Hz):',sorted({round(v[0],3) for v in sq.values()}),' fundamental amplitude (A): %.2f'%np.mean([v[1] for v in sq.values()]))
