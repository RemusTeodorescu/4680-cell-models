import numpy as np, json, time
from simlib import pulse
from scipy.optimize import minimize
D=json.load(open('dataR.json')); grid=np.array(D['grid']); g1=grid[grid<=1]
Qmap={'90':1.52,'51':7.6,'50':7.6,'8':13.95}
KEYS=['51_-15.1','50_+15.3','90_-15.1','8_-15.1']
base=dict(dRs=1.76e-3,i0_theta_pos=0.561,i0_theta_neg=0.42,film_R_pos=893.0,film_C_pos=1.23e-5)
log=open('fit_if9.log','a')
def cost(x):
    kw=dict(base,k_pos=2.06731*np.exp(x[0]),k_neg=4.99809*np.exp(x[1]),Cdl_pos=9.2775e-05*np.exp(x[2]),Cdl_neg=4.9729e-06*np.exp(x[3]))
    e=[]
    for key in KEYS:
        p=D['pulses'][key]; I=-p['I']; h,Vr=pulse(Qmap[key.split('_')[0]],I,dur=1.0,**kw)
        R=(np.interp(g1,h['t'],h['V'])-Vr)/(-I)*1e3; e+=list(R-np.array(p['R'][:10]))
    c=float(np.sqrt(np.mean(np.square(e)))); log.write(json.dumps(dict(x=list(map(float,x)),cost=c))+'\n'); log.flush(); return c
r=minimize(cost,np.zeros(4),method='Nelder-Mead',options=dict(maxfev=90,xatol=0.02,fatol=0.003,initial_simplex=np.vstack([np.zeros(4),np.eye(4)*0.4])))
print(r.x, r.fun); json.dump(dict(x=r.x.tolist(),cost=r.fun),open('fit_if9.json','w'))
