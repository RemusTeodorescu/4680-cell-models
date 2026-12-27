"""Detector of the paper on the measured cell response (resistor test of 20 Nov 2026, cell c4, 25 C, 50 % SOC, at rest).
A cell loaded with R carries the current that each cell of a 9p group carries when one of them has a short of R/9, so the measured cell voltage is
the voltage of a 9p group with a short of R/9 (s=1). Scaled by s it stands for a group short of R/(9 s) if the response is linear in the current.
The other 22 groups are at rest. All 23 voltages pass the cell-monitor model of the paper (0.3 mV white noise, 0.1 mV resolution, 1 Hz)."""
import json, sys, numpy as np
import detector as DT
from rt_load import load, events
t,V,T=load(); ev=events(t,V); te=[float(t[i+1]) for i in ev]
n=len(V)//10; t1=t[:n*10].reshape(n,10).mean(1); V1=V[:n*10].reshape(n,10).mean(1)      # 1 s means
Rn=[10.,3.,1.]; NSEED=int(sys.argv[1]) if len(sys.argv)>1 else 40
def run(dev_mV, onset, seeds, noise=3e-4, lsb=1e-4, gstar=11):
    """dev_mV: deviation of the shorted group from its own rest level, 1 s grid; onset index"""
    out=[]
    for sd in seeds:
        rng=np.random.default_rng(sd); V0=3.29+1e-3*rng.uniform(-1,1,DT.NS); d=DT.Detector(); P=np.zeros(len(dev_mV)); Rh=np.zeros(len(dev_mV)); pmax_other=0.
        for k in range(len(dev_mV)):
            v=V0.copy(); v[gstar]+=1e-3*dev_mV[k]
            if noise>0: v=np.round((v+noise*rng.standard_normal(DT.NS))/lsb)*lsb
            p,R=d.observe(k,0.0,v); P[k]=p[gstar]; Rh[k]=R[gstar]; pmax_other=max(pmax_other,np.delete(p,gstar).max())
        ta=d.alarmT[gstar]; other=int(np.delete(d.alarm,gstar).sum())
        out.append(dict(alarm=bool(d.alarm[gstar]),t_alarm=None if np.isnan(ta) else float(ta-onset),false_before=bool(d.alarm[gstar] and ta<onset),other=other,
                        R_at_alarm=None if np.isnan(ta) else float(Rh[int(ta)]),pmax_other=float(pmax_other),P=P if sd==seeds[0] else None,Rh=Rh if sd==seeds[0] else None))
    return out
def ecm(Req, n_pre, n_on, n_post, R0=6e-3, R1=3e-3, tau=30., dUdSOC=0.060):
    """group deviation (mV) for the equivalent-circuit cell of the module twin"""
    I=3.3/Req/DT.NP; k=np.arange(n_pre+n_on+n_post)-n_pre; on=(k>=0)&(k<n_on); x=np.zeros(len(k)); v1=0.; q=0.
    for i in range(len(k)):
        cur=I if on[i] else 0.; v1+= (cur*R1-v1)/tau; q+=cur/3600.; x[i]=-(cur*R0+v1+dUdSOC*q/DT.Q_AH)*1e3
    return x
RES=[]; TR={}
for k in range(3):
    a=te[2*k]; b=te[2*k+1]; i0=int(np.searchsorted(t1,a-1800)); ia=int(np.searchsorted(t1,a)); ib=int(np.searchsorted(t1,b)); i1=min(int(np.searchsorted(t1,b+3600)),len(t1))
    ref=V1[ia-300:ia-2].mean(); meas=1e3*(V1[i0:i1]-ref)
    for s,lab in ((1.,'as measured'),(1/3.,'scaled 1/3'),(1/9.,'scaled 1/9')):
        Req=Rn[k]/9./s
        r=run(s*meas, ia-i0, range(NSEED)); rt=run(ecm(Req,ia-i0,ib-ia,i1-ib), ia-i0, range(NSEED))
        f=lambda rr: dict(found=float(np.mean([x['alarm'] and not x['false_before'] and x['t_alarm']<=(ib-ia) for x in rr])), found_any=float(np.mean([x['alarm'] and not x['false_before'] for x in rr])),
                          delay=float(np.median([x['t_alarm'] for x in rr if x['alarm'] and not x['false_before']])) if any(x['alarm'] and not x['false_before'] for x in rr) else None,
                          Rhat=float(np.median([x['R_at_alarm'] for x in rr if x['alarm'] and not x['false_before']])) if any(x['alarm'] and not x['false_before'] for x in rr) else None,
                          false_before=int(sum(x['false_before'] for x in rr)), other=int(sum(x['other'] for x in rr)))
        A=f(r); B=f(rt)
        RES.append(dict(R_cell=Rn[k],scale=s,lab=lab,Req=Req,meas=A,twin=B,step_mV=float(s*meas[ia-i0+1]),end_mV=float(s*meas[ib-i0-2])))
        TR['%g_%s'%(Rn[k],lab)]=dict(t=(np.arange(i1-i0)-(ia-i0)).tolist(),dev=(s*meas).tolist(),P=r[0]['P'].tolist(),Rh=r[0]['Rh'].tolist(),Ptw=rt[0]['P'].tolist(),ecm=ecm(Req,ia-i0,ib-ia,i1-ib).tolist(),on=ib-ia)
        print('R_cell %4.0f ohm %-12s -> group short %5.2f ohm | deviation: step %+6.2f mV, after 30 min %+6.2f mV | measured response: found in 30 min %3.0f %% (any time %3.0f %%), median delay %s s, R estimate %s ohm, false before %d, other groups %d | twin cell: found %3.0f %%, delay %s s'%(
            Rn[k],lab,Req,s*meas[ia-i0+1],s*meas[ib-i0-2],100*A['found'],100*A['found_any'],('%.0f'%A['delay']) if A['delay'] is not None else '-',('%.2f'%A['Rhat']) if A['Rhat'] else '-',A['false_before'],A['other'],100*B['found'],('%.0f'%B['delay']) if B['delay'] is not None else '-'),flush=True)
json.dump(dict(res=RES,tr=TR,nseed=NSEED),open('emu.json','w'))
