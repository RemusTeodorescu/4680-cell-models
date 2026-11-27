import numpy as np, json
from mt import build, cr
from ddfnt import run_profile
def pulse(Q, I, dur=10.0, rest=0.0, pre=1.0, **kw):
    m,A=build(Qrem=Q,**kw)
    h0=run_profile(m,[(pre,1e-9)],dt_first=0.1,dt_max=1,dV_max=1,V_min=1.5,V_max=4); Vr=h0['V'][-1]
    prof=[(dur,cr(m,I))]+([(rest,1e-9)] if rest>0 else [])
    h=run_profile(m,prof,dt_first=2e-4,dt_max=min(5.0,dur/5) if rest==0 else 60.0,dV_max=0.003,V_min=1.5,V_max=4,u0=m.u_final)
    return h, Vr
def discharge_relax(I, rest=10800.0, V_cut=2.0, T_amb=24.0, **kw):
    """full discharge from 100 % at I (A) to V_cut, then rest; returns dict"""
    m,A=build(T_amb=T_amb,**kw)
    h1=run_profile(m,[(1.3*3600*15.3/abs(I),cr(m,I))],dt_first=0.05,dt_max=20*15.3/abs(I),dV_max=0.005,V_min=V_cut,V_max=5)
    tc=float(h1['t'][-1])
    h2=run_profile(m,[(rest,1e-9)],dt_first=2e-4,dt_max=120,dV_max=0.01,V_min=1.0,V_max=5,u0=m.u_final)
    return dict(t=h1['t'],V=h1['V'],Q=h1['Q_Ah'],Tcan=h1['Tcan']-273.15,tr=np.asarray(h2['t']),Vr=h2['V'],Tcan_r=h2['Tcan']-273.15,t_cut=tc,Ah=float(h1['Q_Ah'][-1]))
