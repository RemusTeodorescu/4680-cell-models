"""Model impedance from a small current step (linear response) -> DRT fit -> Z(w). argv: soc"""
import sys, json, numpy as np
sys.path.insert(0,'/home/claude/p11/code')
from mt import build, cr
from ddfnt import run_profile
from scipy.optimize import nnls
soc=int(sys.argv[1]); KW=sys.argv[2] if len(sys.argv)>2 else '/home/claude/p11/tw/tw10_kw.json'; TAG=sys.argv[3] if len(sys.argv)>3 else ''; Q={90:1.52,70:4.56,50:7.6,30:10.65,10:13.7}[soc]
kw=json.load(open(KW))
if 'tw_m0' in kw: kw['tw_m0']=[0.0]*len(kw['tw_m0'])
NX=(1,6,3,6,1); m,A=build(T_amb=24.0,NX=NX,Qrem=Q,**kw)
h0=run_profile(m,[(2.0,1e-9)],dt_first=0.1,dt_max=1,dV_max=1,V_min=1.5,V_max=4); V0=h0['V'][-1]
I=0.5
h=run_profile(m,[(3000.0,cr(m,I))],dt_first=1e-5,dt_max=20.0,dV_max=0.0005,V_min=1.5,V_max=4,u0=m.u_final)
t=np.asarray(h['t']); r=(V0-np.asarray(h['V']))/I   # step response (Ohm), discharge positive
taus=np.logspace(-5.5,4,120)
X=np.column_stack([np.ones_like(t)]+[1-np.exp(-t/tk) for tk in taus]+[t])
w=1.0/np.sqrt(np.gradient(np.log(t)))   # roughly uniform weight in log t
a,_=nnls(X*w[:,None]*0+X, r)
R0=a[0]; Rk=a[1:-1]; sl=a[-1]
fit=X@a
f=np.logspace(4,-2,61); wv=2*np.pi*f
Z=R0+np.array([np.sum(Rk/(1+1j*wi*taus)) for wi in wv])+(sl/(1j*wv) if sl>0 else 0)
json.dump(dict(soc=soc,f=f.tolist(),ReZ=Z.real.tolist(),ImZ=Z.imag.tolist(),taus=taus.tolist(),Rk=Rk.tolist(),R0=R0,slope=sl,
               fit_rms=float(np.sqrt(np.mean((fit-r)**2))),t=t.tolist(),r=r.tolist()),open(f'/home/claude/p11/eis7/eis{TAG}_{soc}.json','w'))
print(soc,'R0 %.3f mOhm'%(R0*1e3),'fit rms %.4f mOhm'%(np.sqrt(np.mean((fit-r)**2))*1e3),'steps',len(t))
