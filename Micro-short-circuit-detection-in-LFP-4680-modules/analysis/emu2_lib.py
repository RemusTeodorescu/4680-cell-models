"""Detector of the paper (float two-rate GRU, alarm p > 0.99 for 60 s) on the measured cell responses of 23-24 Nov 2026 (cell c4, 25 C).
Equivalence: a cell loaded with R is a 9p group with a short of R/9. The other 22 groups carry the reference voltage (rest level, or the B4 reference run under the profile).
All 23 voltages pass the cell-monitor model of the paper (0.3 mV white noise, 0.1 mV resolution, 1 Hz)."""
import json, sys, numpy as np
import detector as DT
NSEED=20
def run(Vref, dev_mV, Imod, onset, seeds, noise=3e-4, lsb=1e-4, gstar=11, keep=True):
    out=[]
    for sd in seeds:
        rng=np.random.default_rng(sd); off=1e-3*rng.uniform(-1,1,DT.NS); d=DT.Detector(); n=len(dev_mV); P=np.zeros(n); Rh=np.zeros(n); Po=np.zeros(n)
        for k in range(n):
            v=Vref[k]+off; v[gstar]+=1e-3*dev_mV[k]
            if noise>0: v=np.round((v+noise*rng.standard_normal(DT.NS))/lsb)*lsb
            p,R=d.observe(k,float(Imod[k]),v); P[k]=p[gstar]; Rh[k]=R[gstar]; Po[k]=np.delete(p,gstar).max()
        ta=d.alarmT[gstar]; oth=np.delete(d.alarmT,gstar); 
        out.append(dict(alarm=bool(d.alarm[gstar]),t_alarm=None if np.isnan(ta) else float(ta-onset),other=int(np.sum(~np.isnan(oth))),other_t=[float(x-onset) for x in oth[~np.isnan(oth)]],
                        R_at_alarm=None if np.isnan(ta) else float(Rh[int(ta)]),P=P.tolist() if (keep and sd==seeds[0]) else None,Po=Po.tolist() if (keep and sd==seeds[0]) else None,pmax_pre=float(P[:max(onset-1,1)].max()),po_max=float(Po.max())))
    return out
def summ(rr,dur):
    ok=[x for x in rr if x['alarm'] and x['t_alarm']>=0]
    return dict(found=float(np.mean([x['alarm'] and 0<=x['t_alarm']<=dur for x in rr])),found_any=len(ok)/len(rr),delay=float(np.median([x['t_alarm'] for x in ok])) if ok else None,delay_min=float(np.min([x['t_alarm'] for x in ok])) if ok else None,delay_max=float(np.max([x['t_alarm'] for x in ok])) if ok else None,
                Rhat=float(np.median([x['R_at_alarm'] for x in ok])) if ok else None,before=int(sum(1 for x in rr if x['alarm'] and x['t_alarm']<0)),other=int(sum(x['other'] for x in rr)),pmax_pre=float(np.median([x['pmax_pre'] for x in rr])),po_max=float(np.max([x['po_max'] for x in rr])))
def med5(x,w=5):
    h=w//2; xp=np.pad(x,h,mode='edge'); return np.median(np.stack([xp[i:i+len(x)] for i in range(w)]),0)
RES=[]; TR={}
def case(name,Req,Vref,dev,Imod,onset,dur):
    r=run(Vref,dev,Imod,onset,range(NSEED)); s=summ(r,dur); s.update(name=name,Req=Req,onset=onset,dur=dur); RES.append(s)
    TR[name]=dict(dev=np.asarray(dev).tolist(),P=r[0]['P'],Po=r[0]['Po'],onset=onset,dur=dur)
    print('%-34s Req %5.2f ohm | found while on %3.0f %% (any time %3.0f %%) | delay median %s s (%s..%s) | R est %s | alarms before onset %d, in other groups %d | p before onset (median of max) %.2f, others max %.2f'%(
        name,Req,100*s['found'],100*s['found_any'],'-' if s['delay'] is None else '%.0f'%s['delay'],'-' if s['delay_min'] is None else '%.0f'%s['delay_min'],'-' if s['delay_max'] is None else '%.0f'%s['delay_max'],'-' if s['Rhat'] is None else '%.2f'%s['Rhat'],s['before'],s['other'],s['pmax_pre'],s['po_max']),flush=True)
