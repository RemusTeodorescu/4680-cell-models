"""Measured results of the resistor tests of 23-24 Nov 2026 on cell c4 (B3: dynamic profile with 3 and 10 ohm; B4: reference; B5: 30 and 100 ohm at rest)."""
import numpy as np, json
from load2 import load
OUT={}
# ---------- B5: rest at 50 % SOC, 30 ohm and 100 ohm for 2 h each, 1 s sampling
t,V,I,Q,T=load('B5_'); r0=13750.0; m=t>=r0; tr=t[m]-r0; Vr=V[m]; Tr=T[m]
def step_times(tr,Vr,approx,w=120):
    out=[]
    for a in approx:
        k=np.flatnonzero((tr>a-w)&(tr<a+w)); sm=np.convolve(Vr[k],np.ones(1),'same'); d=sm[3:]-sm[:-3]; j=np.argmax(np.abs(d)); out.append(float(tr[k[j+1]]))
    return out
ev=step_times(tr,Vr,[4500,11700,15370,22580]); print('B5 switching (s after end of discharge):',ev,'durations on: %.0f, %.0f s'%(ev[1]-ev[0],ev[3]-ev[2]))
def med(a,b): mm=(tr>=a)&(tr<b); return float(np.median(Vr[mm]))
def mean(a,b): mm=(tr>=a)&(tr<b); return float(np.mean(Vr[mm]))
B5=[]
for R,(a,b),nxt in ((30.,(ev[0],ev[1]),ev[2]),(100.,(ev[2],ev[3]),tr[-1])):
    vb=mean(a-60,a-2); slope=np.polyfit(tr[(tr>a-900)&(tr<a-2)],Vr[(tr>a-900)&(tr<a-2)],1)[0]
    d=lambda x,w=5: 1e3*(vb-mean(a+x-w,a+x+w))
    mm=(tr>=a)&(tr<b); Icur=Vr[mm]/R; q=np.trapezoid(Icur,tr[mm])/3600
    rec=lambda x,w=10: 1e3*(mean(min(b+x-w,nxt-2*w),min(b+x+w,nxt))-mean(b-60,b-2))
    row=dict(R=R,I=float(Icur.mean()),t_on=a,dur=b-a,V_before=vb,slope_before_mV_per_h=1e3*3600*slope,step_1s=1e3*(vb-float(np.interp(a+1.5,tr,Vr))),step_3s=1e3*(vb-mean(a+2,a+5)),d10=d(10,3),d60=d(60),d600=d(600),d1800=d(1800,15),d3600=d(3600,15),d_end=1e3*(vb-mean(b-60,b-2)),q_Ah=q,
             rec_step=1e3*(mean(b+2,b+5)-mean(b-60,b-2)),rec_10min=rec(600),rec_1h=rec(3590) if nxt-b>3500 else None,rec_avail_s=float(nxt-b),rec_end=1e3*(mean(nxt-60,nxt)-mean(b-60,b-2)))
    B5.append(row); print({k:(round(v,3) if isinstance(v,float) else v) for k,v in row.items()})
# noise at rest, 1 s samples
mm=(tr>ev[0]-900)&(tr<ev[0]-5); p=np.polyfit(tr[mm],Vr[mm],2); print('B5 noise at rest (1 s samples, detrended): %.0f uV rms; resolution %.0f uV'%(1e6*(Vr[mm]-np.polyval(p,tr[mm])).std(),1e6*np.min(np.diff(np.unique(Vr)))))
OUT['B5']=dict(ev=ev,rows=B5); np.savez('b5_rest.npz',tr=tr,Vr=Vr,Tr=Tr,ev=np.array(ev))
# ---------- B3 / B4: dynamic profile; 1 s time-weighted means aligned at the first current step of the profile
def prof(tag,a,b):
    t,V,I,Q,T=load(tag); i0=np.flatnonzero((t>a-30)&(np.abs(I)>0.05))[0]; ts=t[i0]            # first sample with profile current
    # step instant = time of the last zero-current sample before
    ts=t[i0-1] if (t[i0]-t[i0-1])<0.2 else t[i0]
    g=np.arange(-600,int(b-a)+1); 
    tt=t-ts; cV=np.concatenate([[0],np.cumsum(0.5*(V[1:]+V[:-1])*np.diff(tt))]); cI=np.concatenate([[0],np.cumsum(0.5*(I[1:]+I[:-1])*np.diff(tt))]); cT=np.concatenate([[0],np.cumsum(0.5*(T[1:]+T[:-1])*np.diff(tt))])
    f=lambda c: np.diff(np.interp(np.r_[g,g[-1]+1],tt,c))
    return g,f(cV),f(cI),f(cT),ts,(t,V,I,tt)
g,VA,IA,TA,tsA,rawA=prof('B3_',12375,18372); _,VB,IB,TB,tsB,rawB=prof('B3_',32350,38072); gR,VR,IR,TR,tsR,rawR=prof('B4_',15658,21655)
n=min(len(VA),len(VB),len(VR)); g=g[:n]; VA,IA,TA,VB,IB,TB,VR,IR,TR=[x[:n] for x in (VA,IA,TA,VB,IB,TB,VR,IR,TR)]
print('profile start times: B3 run1 %.3f, run2 %.3f, B4 %.3f; n=%d'%(tsA,tsB,tsR,n))
print('1 s mean current mismatch after alignment: run1 max %.3f A (rms %.4f), run2 max %.3f A (rms %.4f)'%(np.abs(IA-IR)[g>=0].max(),(IA-IR)[g>=0].std(),np.abs(IB-IR)[g>=0].max(),(IB-IR)[g>=0].std()))
onA=14180.5-tsA; offA=17693.6-tsA; onB=34160.0-tsB; offB=37718.2-tsB; print('resistor on/off (profile time): 3 ohm %.1f / %.1f s; 10 ohm %.1f / %.1f s; profile ends %.0f'%(onA,offA,onB,offB,5397))
dA=1e3*(VA-VR); dB=1e3*(VB-VR)
def stat(d,a,b): mm=(g>=a)&(g<b); x=d[mm]; return float(np.median(x)),float(np.percentile(x,5)),float(np.percentile(x,95)),float(x.std())
for lab,d,on,off in (('3 ohm',dA,onA,offA),('10 ohm',dB,onB,offB)):
    print(lab,'deviation from reference (mV): before onset 300-1800 s median %.2f (5-95 %%: %.2f..%.2f, sd %.2f)'%stat(d,300,1800))
    for a,b in ((on+2,on+60),(on+60,on+600),(on+600,on+1800),(on+1800,on+3000),(off-600,off-2),(off+5,off+60),(5400,5990)):
        print('   %5.0f-%5.0f s after onset: median %.2f (5-95 %%: %.2f..%.2f, sd %.2f)'%((a-on,b-on)+stat(d,a,b)))
np.savez('prof1s.npz',g=g,VA=VA,VB=VB,VR=VR,IA=IA,IB=IB,IR=IR,TA=TA,TB=TB,TR=TR,onA=onA,offA=offA,onB=onB,offB=offB)
OUT['B3']=dict(onA=onA,offA=offA,onB=onB,offB=offB,tsA=tsA,tsB=tsB,tsR=tsR)
json.dump(OUT,open('meas2.json','w'),indent=1)
