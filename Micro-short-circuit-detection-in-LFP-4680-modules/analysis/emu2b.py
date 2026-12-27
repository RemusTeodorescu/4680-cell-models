"""Same two rest cases as in emu2.py (group shorts of 3.3 and 11 ohm for 2 h in a parked module), with the equivalent-circuit cell of the module twin in place of the measured response."""
import json, numpy as np, detector as DT
import emu2_lib as E
def ecm(Req, n_pre, n_on, n_post, R0=6e-3, R1=3e-3, tau=30., dUdSOC=0.060):
    I=3.3/Req/DT.NP; k=np.arange(n_pre+n_on+n_post)-n_pre; on=(k>=0)&(k<n_on); x=np.zeros(len(k)); v1=0.; q=0.
    for i in range(len(k)):
        cur=I if on[i] else 0.; v1+=(cur*R1-v1)/tau; q+=cur/3600.; x[i]=-(cur*R0+v1+dUdSOC*q/DT.Q_AH)*1e3
    return x
z=np.load('b5_rest.npz'); ev=z['ev']; tr=z['tr']
for R,(a,b),nxt in ((30.,(ev[0],ev[1]),ev[2]),(100.,(ev[2],ev[3]),tr[-1])):
    n_on=int(round(b-a)); n_post=int(round(min(3600,nxt-b))); dev=ecm(R/9,1800,n_on,n_post); n=len(dev)
    E.case('rest, %g ohm, cell of the twin'%R,R/9,np.full((n,DT.NS),3.29),dev,np.zeros(n),1800,n_on)
json.dump(dict(res=E.RES,tr=E.TR),open('emu2b.json','w'))
