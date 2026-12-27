import numpy as np
from data import read
def load():
    """First test (file B2): 10, 3 and 1 ohm at rest, voltage and can temperature at 0.1 s."""
    t,V,I,Q,T=read("_B2_"); return t,V,T
def events(t,V):
    """switching instants from the largest sample-to-sample jumps (0.1 s)"""
    ev=[]
    for ta in (2573,4376,8165,9979,13625,15463):
        m=np.flatnonzero((t>ta-15)&(t<ta+15)); dv=np.diff(V[m]); ev.append(m[np.argmax(np.abs(dv))])
    return ev
def glitches(t,V):
    dv=np.diff(V); idx=np.flatnonzero(np.abs(dv)>2.5e-4); g=[]
    for i in idx:
        if not g or t[i]-t[g[-1]]>5: g.append(i)
    return g
if __name__=='__main__':
    t,V,T=load(); ev=events(t,V); print('events at',[round(float(t[i+1]),1) for i in ev]); g=glitches(t,V); gt=np.array([t[i] for i in g]); print('glitches (>0.25 mV in 0.1 s):',len(g),'median spacing %.1f s'%np.median(np.diff(gt))); i=g[20]; print('example glitch around t=%.1f:'%t[i],np.round(1e3*(V[i-5:i+12]-np.median(V[i-50:i-5])),3)); amp=[1e3*(V[i-3:i+8]-np.median(V[i-50:i-5])) for i in g if 500<t[i]<2500]; print('glitch peak at rest: median |max| %.2f mV, duration samples >0.1 mV: %s'%(np.median([np.abs(a).max() for a in amp]),np.median([(np.abs(a)>1e-1).sum() for a in amp])))
    R=[10,10,3,3,1,1]
    for k,i in enumerate(ev):
        on=k%2==0; t0=t[i+1]; vb=np.median(V[i-50:i+1])
        f=lambda x: float(np.interp(t0+x,t,V))
        print('%s R=%2d ohm at %8.1f s: V before %.5f | V at 0 s %.5f, 0.1 s %.5f, 1 s %.5f, 10 s %.5f, 60 s %.5f, 600 s %.5f, 1790 s %.5f | step(0.1 s) %+.2f mV, (1 s) %+.2f mV | T before %.2f, +1790 s %.2f'%('ON ' if on else 'OFF',R[k],t0,vb,V[i+1],f(0.1),f(1),f(10),f(60),f(600),f(1790),1e3*(f(0.1)-vb),1e3*(f(1)-vb),np.median(T[i-50:i]),float(np.interp(t0+1790,t,T))))
    # noise at rest: last 10 min before the first event, detrended; and during R on (10 ohm), last 10 min
    def noise(a,b):
        m=(t>=a)&(t<b); p=np.polyfit(t[m],V[m],2); r=V[m]-np.polyval(p,t[m]); return 1e6*r.std(),1e6*np.abs(np.diff(V[m])).max(),1e6*np.unique(np.diff(np.unique(V[m]))).min()
    t1=t[ev[0]+1]; print('noise rest (10 min before first switch): rms %.1f uV, max sample jump %.1f uV, resolution %.2f uV'%noise(t1-600,t1-1))
    t2=t[ev[1]+1]; print('noise during 10 ohm (last 10 min): rms %.1f uV, max jump %.1f uV, res %.2f uV'%noise(t2-600,t2-1))
    t6=t[ev[5]+1]; print('noise during 1 ohm (last 10 min): rms %.1f uV, max jump %.1f uV, res %.2f uV'%noise(t6-600,t6-1))
    # 1 s averages noise
    m=(t>=t1-600)&(t<t1-1); v1=V[m][:len(V[m])//10*10].reshape(-1,10).mean(1); x=np.arange(len(v1)); r=v1-np.polyval(np.polyfit(x,v1,2),x); print('rest, 1 s means: rms %.1f uV'%(1e6*r.std()))
    # charge drawn with nominal R
    for k in (0,2,4):
        a=ev[k]+1; b=ev[k+1]+1; I=V[a:b]/R[k]; q=np.trapezoid(I,t[a:b])/3600; print('R=%d: on %.1f s, I %.3f -> %.3f A, charge %.3f Ah, drift during on (10 s -> end) %.2f mV, energy %.2f Wh'%(R[k],t[b]-t[a],I[0],I[-1],q,1e3*(V[b-1]-np.interp(t[a]+10,t,V)),np.trapezoid(V[a:b]*I,t[a:b])/3600))
    print('rest V: start %.5f; before 3 ohm %.5f; before 1 ohm %.5f; end %.5f (t end %.0f)'%(V[0],V[ev[2]],V[ev[4]],V[-1],t[-1]))
