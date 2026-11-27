import pandas as pd, numpy as np, json, sys
d=pd.read_pickle('/home/claude/p11/work/FC4680_block_B.pkl'); t=d.t.values; V=d.V.values; I=d.I.values
def meas(t0,t1):
    m=(t>=t0)&(t<=t1); tt=t[m]; ii=I[m]; Q=np.r_[0,np.cumsum(-ii[1:]*np.diff(tt))]/3600; return Q,V[m]
Q1,V1=meas(5485.5,9080); Q2,V2=meas(27866.6,29571.2)
qs=[2,6,10,12,13,13.5,14,14.2,14.4,14.6,14.8,15.0]
def row(Q,V): return ' '.join('%5.3f'%np.interp(q,Q,V) if q<Q[-1] else '  -  ' for q in qs)
print('Q        ',' '.join('%5.1f'%q for q in qs))
print('meas 1C  ',row(Q1,V1)); print('meas 2C  ',row(Q2,V2))
for tag in sys.argv[1:]:
    for c in ('1C','2C'):
        f=f'ccq_{tag}_{c}.json' if not tag.startswith('cc_') else f'{tag}_{c}.json'
        try: r=json.load(open(f))
        except Exception: continue
        print('%-9s'%(tag[-9:]+c[0]),row(np.array(r['Q']),np.array(r['V'])),' Ah %.3f'%r['Ah'])
