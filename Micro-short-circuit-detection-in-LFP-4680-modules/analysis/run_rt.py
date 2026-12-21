"""MT-TDFN (parameters of paper 1.1, no refit) on the resistor test of 20 Nov 2026 on cell c4:
full -> 1C discharge of 7.496 Ah -> 2 h rest -> rest, 10 ohm, rest, 3 ohm, rest, 1 ohm, rest, with I = V_measured/R_nominal."""
import sys, json, time, numpy as np
import os
MT=os.environ['MTTDFN_DIR']      # folder with the MT-TDFN code and parameter file of paper 1.1 (released with that paper)
sys.path.insert(0,MT); sys.path.insert(0,os.path.join(MT,'code'))
from mt import build, cr
from ddfnt import run_profile
from rt_load import load, events
t,V,T=load(); ev=events(t,V); te=[float(t[i+1]) for i in ev]; R=[10,3,1]
kw=json.load(open(os.path.join(MT,'tw13_kw.json'))); NX=tuple(kw.pop('NX',(1,6,3,6,1)))
m,A=build(T_amb=24.45,NX=NX,Qrem=0.0,**kw)
prof=[(1807.7,cr(m,14.928)),(7200.0,1e-9)]; t0=1807.7+7200.0
prof.append((te[0],1e-9))
for k in range(3):
    a,b=te[2*k],te[2*k+1]; n=6; edges=np.r_[a,a+np.geomspace(10,b-a,n)]
    for x0,x1 in zip(edges[:-1],edges[1:]):
        mm=(t>=x0)&(t<x1); prof.append((x1-x0,cr(m,float(np.mean(V[mm]))/R[k])))
    nxt=te[2*k+2] if k<2 else float(t[-1]); prof.append((nxt-b,1e-9))
tic=time.time(); h=run_profile(m,prof,dt_first=1e-3,dt_max=20.0,dV_max=0.003,V_min=1.9,V_max=4.0)
json.dump(dict(t=(np.asarray(h['t'])-t0).tolist(),V=np.asarray(h['V']).tolist(),Tcan=(np.asarray(h['Tcan'])-273.15).tolist(),te=te,sec=time.time()-tic),open('rt_model.json','w')); print('done %.0f s'%(time.time()-tic))
