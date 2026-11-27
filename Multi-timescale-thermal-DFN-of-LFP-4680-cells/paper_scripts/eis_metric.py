"""metrics of a model impedance file against the measured impedance: argv json files"""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0,'/home/claude/p11/code')
from scipy.optimize import nnls
def zmod(e,f):
    tg=np.array(e['taus']); Rk=np.array(e['Rk']); w=2*np.pi*f
    return e['R0']+np.array([np.sum(Rk/(1+1j*wi*tg)) for wi in w])+e['slope']/(1j*w)
def drt(f,Z,lam=30):
    m=f<=1300; f=f[m]; Z=Z[m]; w=2*np.pi*f; tau=np.logspace(-5,3,121)
    K=1/(1+1j*np.outer(w,tau)); A=np.hstack([np.ones((len(w),1)),(1j*w)[:,None]*1e-6,K])
    Ar=np.vstack([A.real,A.imag]); b=np.r_[Z.real,Z.imag]; wt=1/np.abs(np.r_[Z,Z]); Ar*=wt[:,None]; b=b*wt
    D=np.zeros((len(tau)-2,A.shape[1]))
    for i in range(len(tau)-2): D[i,2+i:5+i]=[1,-2,1]
    x,_=nnls(np.vstack([Ar,lam*D]),np.r_[b,np.zeros(len(tau)-2)]); return tau,x[2:]/np.gradient(np.log(tau))
W='/home/claude/p11/work/'
for fn in sys.argv[1:]:
    e=json.load(open(fn)); soc=e['soc']
    d=pd.read_pickle(W+f'FC4680_block_F_EIS_{soc}SOC.pkl'); f=d['freq/Hz'].values; Zr=d['Re(Z)/Ohm'].values; Zi=-d['-Im(Z)/Ohm'].values
    Zm=zmod(e,f); Zme=Zr+1j*Zi
    a=(f>=0.1)&(f<=100); b=(f>=0.01)&(f<=100)
    tm,gm=drt(f,Zm); tx,gx=drt(f,Zme); s=(tm>=1e-4)&(tm<=1)
    print(fn.split('/')[-1],'Im RMS 0.1-100Hz %.3f'%(1e3*np.sqrt(np.mean((Zm.imag-Zi)[a]**2))),'Re RMS 10mHz-100Hz %.3f'%(1e3*np.sqrt(np.mean((Zm.real-Zr)[b]**2))),
          'DRT RMS 1e-4..1 s %.3f'%(1e3*np.sqrt(np.mean((gm-gx)[s]**2))),'mOhm')
