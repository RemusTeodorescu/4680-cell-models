"""Interface with spread fractions: fit Cdl+/-, k+/-, spread sigma (both electrodes), contact share of the added series R.
x = [ln kp, ln kn, ln Cp, ln Cn, sigma, logit share, logit split]; first second of four 1C pulses, as fit_if7."""
import numpy as np, json, sys
from simlib import pulse
from scipy.optimize import minimize
D=json.load(open('dataR.json')); grid=np.array(D['grid']); g1=grid[grid<=1]
Qmap={'90':1.52,'51':7.6,'50':7.6,'8':13.95}
KEYS=['51_-15.1','50_+15.3','90_-15.1','8_-15.1']
A_POS=36540*0.007*7410.6; A_NEG=3881.25*0.00545*7410.6     # total interfacial area, cm2
base=dict(i0_theta_pos=0.561,i0_theta_neg=0.42,if_N=3)
X0=np.array([np.log(2.06731),np.log(4.99809),np.log(9.2775e-05),np.log(4.9729e-06),0.8,0.0,0.0])
def kw_of(x):
    sh=1/(1+np.exp(-x[5])); sp=1/(1+np.exp(-x[6])); dR=1.76e-3*sh
    return dict(base,k_pos=float(np.exp(x[0])),k_neg=float(np.exp(x[1])),Cdl_pos=float(np.exp(x[2])),Cdl_neg=float(np.exp(x[3])),
                if_sig_pos=float(abs(x[4])),if_sig_neg=float(abs(x[4])),dRs=1.76e-3-dR,
                if_rho_pos=float(max(dR*sp*A_POS,1e-3)),if_rho_neg=float(max(dR*(1-sp)*A_NEG,1e-3)))
log=open('fit_if8.log','a')
def resid(kw,keys=KEYS):
    e=[]
    for key in keys:
        p=D['pulses'][key]; I=-p['I']; h,Vr=pulse(Qmap[key.split('_')[0]],I,dur=1.0,**kw)
        R=(np.interp(g1,h['t'],h['V'])-Vr)/(-I)*1e3; e+=list(R-np.array(p['R'][:10]))
    return np.array(e)
def cost(x):
    try: c=float(np.sqrt(np.mean(resid(kw_of(x))**2)))
    except Exception as ex: c=10.0
    log.write(json.dumps(dict(x=list(map(float,x)),cost=c))+'\n'); log.flush(); return c
if __name__=='__main__':
    simp=np.vstack([X0]+[X0+np.eye(7)[i]*d for i,d in enumerate([0.3,0.3,0.3,0.3,0.6,1.5,1.5])])
    r=minimize(cost,X0,method='Nelder-Mead',options=dict(maxfev=int(sys.argv[1]) if len(sys.argv)>1 else 140,xatol=0.02,fatol=0.002,initial_simplex=simp))
    json.dump(dict(x=r.x.tolist(),cost=float(r.fun),kw=kw_of(r.x)),open('fit_if8.json','w'),indent=1); print(r.x,r.fun)
