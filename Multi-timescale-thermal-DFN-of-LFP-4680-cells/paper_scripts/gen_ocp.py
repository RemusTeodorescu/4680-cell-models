"""Regenerate ocp_gitt.json (cathode equilibrium potential and hysteresis half-width from the C/10 GITT, block C).
Rest voltage after 1 h = branch OCV; U_cell = mean of the branches; h = half difference; U_eq(theta) = U_cell + U_neg(theta_neg).
Charge removed is counted from the full state after the initial 1C charge (theta_1 = 0.8937 at the last point)."""
import numpy as np, pandas as pd, json, sys, byd4680_params as B
from gw2d import CATHODE, ANODE, F_FARADAY as F
from scipy.interpolate import PchipInterpolator
p=B.params_byd4680(C_rate=1.0,two_node=True,two_node_A_ext=1.0,particle_closure="quartic",heat_ocp="mean")
cl=[L for L in p.layers if L.kind==CATHODE][0]; al=[L for L in p.layers if L.kind==ANODE][0]
A=p.separator_area; cp=cl.eps_s*cl.L*cl.cs_max*F*A/3600; cn=al.eps_s*al.L*al.cs_max*F*A/3600; ath0=0.7962470312323038
d=pd.read_pickle('/home/claude/p11/work/FC4680_block_C.pkl'); t,V,Q=d.t.values,d.V.values,d.Q.values
def rest_end(te):
    m=(t>te-60)&(t<=te); return float(V[m].mean()), float(Q[m].mean())
dis=[rest_end(12694+7200*k) for k in range(10)]; ch=[rest_end(84694+7200*k) for k in range(9)]
full=6.8495
qd=np.array([full-q for v,q in dis]); vd=np.array([v for v,q in dis]); qc=np.array([full-q for v,q in ch]); vc=np.array([v for v,q in ch])
o=np.argsort(qc); qc,vc=qc[o],vc[o]; Pc=PchipInterpolator(qc,vc); Pd=PchipInterpolator(qd,vd)
mode=sys.argv[1] if len(sys.argv)>1 else 'union'
qg=np.sort(np.concatenate([qd,qc])) if mode=='union' else qd
def branch(P,qs,q):
    ok=(q>=qs.min())&(q<=qs.max()); out=np.full(len(q),np.nan); out[ok]=P(q[ok]); return out
Vd=branch(Pd,qd,qg); Vc=branch(Pc,qc,qg); h=(Vc-Vd)/2
ok=~np.isnan(h); h=np.interp(qg,qg[ok],h[ok])                      # constant extension outside the overlap
Vd=np.where(np.isnan(Vd),Vc-2*h,Vd); Vc=np.where(np.isnan(Vc),Vd+2*h,Vc)
Ucell=0.5*(Vd+Vc); th=cl.theta0+qg/cp; thn=ath0-qg/cn
Ueq=Ucell+np.asarray(p.U_neg(thn))
json.dump(dict(theta=th.tolist(),Ueq=Ueq.tolist(),h=h.tolist(),Ucell=Ucell.tolist(),Qrem=qg.tolist()),open('/home/claude/p11/ocp_gitt.json','w'),indent=1)
print(mode,len(th)); print(np.round(th,4)); print(np.round(Ueq,4)); print(np.round(h*1e3,1))
