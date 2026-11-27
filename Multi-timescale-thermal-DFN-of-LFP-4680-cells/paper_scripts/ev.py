import json, numpy as np, sys
TAGS=sys.argv[1:]; sys.argv=['x']
import nm7 as N
for tag in TAGS:
    out={}
    for c in ('1C','2C'):
        try: out[c]=json.load(open(f'ccq_{tag}_{c}.json'))
        except Exception: out[c]=None
    e,info=N.errs(out)
    if e is None: print(tag,'missing'); continue
    print('%-8s cost %.1f'%(tag,np.sqrt(np.mean(e**2))), info, 'VQ1', [int(x) for x in e[:8]], 'VQ2', [int(x) for x in e[17:24]])
