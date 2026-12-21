"""MT-TDFN (parameters of paper 1.1, no refit) on test B5 of 24 Nov 2026 (cell c4): full -> 1C discharge of 7.5 Ah -> rest -> 30 ohm 2 h -> rest 1 h -> 100 ohm 2 h -> rest; I = V_measured/R_nominal."""
import sys, json, time, numpy as np
import os
MT=os.environ['MTTDFN_DIR']      # folder with the MT-TDFN code and parameter file of paper 1.1 (released with that paper)
sys.path.insert(0,MT); sys.path.insert(0,os.path.join(MT,'code'))
from mt import build, cr
from ddfnt import run_profile
z=np.load('b5_rest.npz'); tr=z['tr']; Vr=z['Vr']; ev=[float(x) for x in z['ev']]; R=[30.,100.]
kw=json.load(open(os.path.join(MT,'tw13_kw.json'))); NX=tuple(kw.pop('NX',(1,6,3,6,1)))
m,A=build(T_amb=24.45,NX=NX,Qrem=0.0,**kw)
prof=[(1807.0,cr(m,14.93)),(ev[0],1e-9)]; t0=1807.0
for k in range(2):
    a,b=ev[2*k],ev[2*k+1]; edges=np.r_[a,a+np.geomspace(10,b-a,7)]
    for x0,x1 in zip(edges[:-1],edges[1:]):
        mm=(tr>=x0)&(tr<x1); prof.append((x1-x0,cr(m,float(np.mean(Vr[mm]))/R[k])))
    nxt=ev[2] if k==0 else float(tr[-1]); prof.append((nxt-b,1e-9))
tic=time.time(); h=run_profile(m,prof,dt_first=1e-3,dt_max=20.0,dV_max=0.003,V_min=1.9,V_max=4.0)
json.dump(dict(t=(np.asarray(h['t'])-t0).tolist(),V=np.asarray(h['V']).tolist(),Tcan=(np.asarray(h['Tcan'])-273.15).tolist(),ev=ev,sec=time.time()-tic),open('b5_model.json','w')); print('done %.0f s'%(time.time()-tic))
