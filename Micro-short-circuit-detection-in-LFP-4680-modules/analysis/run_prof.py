"""MT-TDFN (paper 1.1 parameters, no refit) on the dynamic profile of tests B3/B4 (cell c4): full -> 1 h rest -> measured profile current (1 s means of the reference run),
without resistor and with 3 ohm or 10 ohm added from the measured switching time (extra discharge current V_measured/R). argv: ref | 3 | 10"""
import sys, json, time, numpy as np
import os
MT=os.environ['MTTDFN_DIR']      # folder with the MT-TDFN code and parameter file of paper 1.1 (released with that paper)
sys.path.insert(0,MT); sys.path.insert(0,os.path.join(MT,'code'))
from mt import build, cr
from ddfnt import run_profile
case=sys.argv[1]; z=np.load('prof1s.npz'); g=z['g']; IR=z['IR']; m0=(g>=0)&(g<5990); I=np.round(IR[m0],2).copy()      # A, charge positive
if case!='ref':
    R=float(case); V=z['VA'] if R==3 else z['VB']; on,off=(float(z['onA']),float(z['offA'])) if R==3 else (float(z['onB']),float(z['offB']))
    gg=g[m0]; w=(gg>=on)&(gg<off); I[w]-=np.round(V[m0][w]/R,3)
kw=json.load(open(os.path.join(MT,'tw13_kw.json'))); NX=tuple(kw.pop('NX',(1,6,3,6,1)))
m,A=build(T_amb=24.5,NX=NX,Qrem=0.0,**kw)
seg=[]
for v in I:
    if seg and abs(seg[-1][1]-v)<1e-9: seg[-1][0]+=1.0
    else: seg.append([1.0,v])
prof=[(3600.0,1e-9)]+[(d,cr(m,-v) if abs(v)>1e-6 else 1e-9) for d,v in seg]
print(case,'segments',len(prof),flush=True)
tic=time.time(); h=run_profile(m,prof,dt_first=1e-3,dt_max=30.0,dV_max=0.01,V_min=1.5,V_max=4.0)
json.dump(dict(t=(np.asarray(h['t'])-3600.0).tolist(),V=np.asarray(h['V']).tolist(),Tcan=(np.asarray(h['Tcan'])-273.15).tolist(),sec=time.time()-tic),open('prof_model_%s.json'%case,'w')); print(case,'done %.0f s'%(time.time()-tic),flush=True)
