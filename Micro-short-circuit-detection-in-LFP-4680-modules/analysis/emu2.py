"""Detector of the paper (float two-rate GRU, alarm p > 0.99 for 60 s) on the measured cell responses of 23-24 Nov 2026 (cell c4, 25 C).
Equivalence: a cell loaded with R is a 9p group with a short of R/9. The other 22 groups carry the reference voltage (rest level, or the B4 reference run under the profile).
All 23 voltages pass the cell-monitor model of the paper (0.3 mV white noise, 0.1 mV resolution, 1 Hz)."""
import json, sys, numpy as np
import detector as DT
NSEED=int(sys.argv[1]) if len(sys.argv)>1 else 20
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
# ---------------- B5: at rest, 30 and 100 ohm
z=np.load('b5_rest.npz'); tr=z['tr']; Vr=z['Vr']; ev=z['ev']
for R,(a,b),nxt in ((30.,(ev[0],ev[1]),ev[2]),(100.,(ev[2],ev[3]),tr[-1])):
    i0=int(np.searchsorted(tr,a-1800)); ia=int(np.searchsorted(tr,a)); ib=int(np.searchsorted(tr,b)); i1=int(np.searchsorted(tr,min(b+3600,nxt)))
    ref=Vr[ia-60:ia-2].mean(); dev=1e3*(Vr[i0:i1]-ref); n=i1-i0
    case('rest, %g ohm on the cell'%R,R/9,np.full((n,DT.NS),3.29),dev,np.zeros(n),ia-i0,ib-ia)
# ---------------- B3/B4: dynamic profile, 3 and 10 ohm from about 1805 s
# The two runs do not carry exactly the same current within each second (timing of the current steps, up to 2.6 A in a 1 s mean). The voltage difference is
# corrected for it with the coefficient fitted on the part before the resistor is switched on (7.7 mV/A); the residual there is 0.1 mV rms.
z=np.load('prof1s.npz'); g=z['g']; VR=z['VR']; IR=z['IR']; COR={}
for R,V,I,on,off in ((3.,z['VA'],z['IA'],float(z['onA']),float(z['offA'])),(10.,z['VB'],z['IB'],float(z['onB']),float(z['offB']))):
    d=1e3*(V-VR); di=I-IR; mp=(g>=300)&(g<on-5); A=np.c_[np.ones(mp.sum()),di[mp]]; c=np.linalg.lstsq(A,d[mp],rcond=None)[0]; dc=d-c[1]*di
    COR[R]=dict(coef=float(c[1]),off=float(c[0]),sd_raw=float(d[mp].std()),sd_cor=float(dc[mp].std()),p95=float(np.percentile(np.abs(dc[mp]-np.median(dc[mp])),95)))
    print('R=%g: correction %.2f mV/A, pre-onset deviation sd %.2f -> %.2f mV, median %.2f mV'%(R,c[1],d[mp].std(),dc[mp].std(),np.median(dc[mp])),flush=True)
    np.save('dev_cor_%g.npy'%R,dc)
    for t0,dd,lab in ((300,dc,''),(0,dc,', armed at profile start'),(300,d,', uncorrected')):
        m=(g>=t0)&(g<=5990); Vref=np.repeat(VR[m][:,None],DT.NS,1); Imod=-9*IR[m]
        case('profile, %g ohm on the cell%s'%(R,lab),R/9,Vref,dd[m],Imod,int(round(on))-t0,int(round(off-on)))
    if R==10:
        for s in (1/3.,1/9.):
            m=(g>=300)&(g<=5990); Vref=np.repeat(VR[m][:,None],DT.NS,1); Imod=-9*IR[m]
            case('profile, %g ohm scaled by 1/%d'%(R,round(1/s)),R/9/s,Vref,s*dc[m],Imod,int(round(on))-300,int(round(off-on)))
# control: reference run only, no deviation
m=(g>=300)&(g<=5990); case('profile, no short (reference only)',np.inf,np.repeat(VR[m][:,None],DT.NS,1),np.zeros(m.sum()),-9*IR[m],10**9,1)
RES.append(dict(name='correction',cor={str(k):v for k,v in COR.items()}))
json.dump(dict(res=RES,tr=TR,nseed=NSEED),open('emu2.json','w'))
