import numpy as np, json
from simlib import pulse
D=json.load(open('dataR.json')); grid=np.array(D['grid'])
W1=dict(dRs=1.76e-3,k_pos=2.06731,k_neg=4.99809,Cdl_pos=9.2775e-05,Cdl_neg=4.9729e-06,i0_theta_pos=0.561,i0_theta_neg=0.42)
P0=dict(h=26.0,Rh=0.0,series_all_roll=True,dsf=1.0,ocpa=0.0)   # paper-1 set
out={}
Qmap={'90':1.52,'70':4.56,'51':7.6,'50':7.6,'28':10.95,'27':10.95,'8':13.95}
for key in ['90_-15.1','90_+15.3','51_-15.1','50_+15.3','8_-15.1','8_+15.3','28_-15.1','70_-15.1','51_-30.3','51_-7.5']:
    if key not in D['pulses']: continue
    p=D['pulses'][key]; Q=Qmap[key.split('_')[0]]; I=-p['I']
    res={}
    for lab,kw in [('W1',P0)]:
        h,Vr=pulse(Q,I,dur=1.0,**kw)
        res[lab]=((np.interp(grid[grid<=1],h['t'],h['V'])-Vr)/(-I)*1e3).tolist()
    out[key]=dict(meas=p['R'][:10],**res)
    e=np.array(res['W1'])-np.array(p['R'][:10]); e0=e
    print(key,'rms W1 %.3f  (%.3f) mOhm'%(np.sqrt(np.mean(e**2)),np.sqrt(np.mean(e0**2))),np.round(res['W1'],2),flush=True)
json.dump(out,open('val_p1.json','w'))
