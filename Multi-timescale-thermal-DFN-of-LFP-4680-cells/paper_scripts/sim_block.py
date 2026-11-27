"""Run the model over a whole measured block with the measured current (piecewise constant). argv: block tag kwjson [Qrem] [t_end]"""
import sys, json, time, numpy as np, pandas as pd
sys.path.insert(0,'/home/claude/p11/code')
from mt import build, cr
from ddfnt import run_profile
from segs import segments
blk, tag = sys.argv[1], sys.argv[2]; kw=json.loads(open(sys.argv[3]).read()) if sys.argv[3].endswith('.json') else json.loads(sys.argv[3])
Qrem=float(sys.argv[4]) if len(sys.argv)>4 else 0.0; tend=float(sys.argv[5]) if len(sys.argv)>5 else 1e12
tstart=float(sys.argv[6]) if len(sys.argv)>6 else 0.0
d=pd.read_pickle(f'/home/claude/p11/work/FC4680_block_{blk}.pkl')
if blk=='D':
    P=np.loadtxt('/home/claude/p11/code/FC4680_block_D_validation_profile.csv',delimiter=',',skiprows=1)
    S=[[0,3600.0,0.0],[0,722.0,-15.13*3.0/3.0]]; S[1][1]=3.0/15.13*3600; S.append([0,3600.0,0.0])
    seg=[]
    for v in P[:,1]:
        if seg and abs(seg[-1][2]-v)<1e-9: seg[-1][1]+=1.0
        else: seg.append([0,1.0,v])
    S=S+seg+[[0,3600.0,0.0]]
else:
    S=segments(d.t.values,d.I.values)
NX=tuple(kw.pop('NX',(1,6,3,6,1)))
t0=time.time(); m,A=build(T_amb=24.0,NX=NX,Qrem=Qrem,**kw)
prof=[]; tt=0.0
S=[[max(s[0],tstart),s[1]-max(0.0,tstart-s[0]),s[2]] for s in S if s[0]+s[1]>tstart]
tt=tstart
for s in S:
    if tt>=tend: break
    dur=min(s[1],tend-tt); tt+=dur
    if dur>0: prof.append((dur, cr(m,-s[2]) if s[2]!=0 else 1e-9))
h=run_profile(m,prof,dt_first=1e-3,dt_max=30.0,dV_max=0.01,V_min=1.5,V_max=4.0)
out=dict(t=(np.asarray(h['t'])+tstart).tolist(),V=np.asarray(h['V']).tolist(),Tcan=(np.asarray(h['Tcan'])-273.15).tolist(),C=np.asarray(h['C_rate']).tolist(),sec=time.time()-t0)
json.dump(out,open(f'blk_{blk}_{tag}.json','w')); print(blk,tag,'sec %.0f'%out['sec'],'steps',len(out['t']),'t_end %.0f'%out['t'][-1])
