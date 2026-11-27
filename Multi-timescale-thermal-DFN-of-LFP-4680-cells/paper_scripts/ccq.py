"""1C or 2C discharge + rest with kw json + overrides; argv: tag I kwfile overrides_json [rest]"""
import sys; sys.path.insert(0,'/home/claude/p11/code')
import json, time, numpy as np
from simlib import discharge_relax
tag=sys.argv[1]; I=float(sys.argv[2]); kw=json.load(open(sys.argv[3])); kw.update(json.loads(sys.argv[4]))
rest=float(sys.argv[5]) if len(sys.argv)>5 else 10800
NX=tuple(kw.pop('NX',(1,6,3,6,1)))
t0=time.time(); r=discharge_relax(I,rest=rest,T_amb=24.0,NX=NX,**kw)
out={k:(v.tolist() if hasattr(v,'tolist') else v) for k,v in r.items()}; out['sec']=time.time()-t0
json.dump(out,open(f'ccq_{tag}.json','w')); print(tag,'Ah %.3f'%r['Ah'],'sec %.0f'%out['sec'],flush=True)
