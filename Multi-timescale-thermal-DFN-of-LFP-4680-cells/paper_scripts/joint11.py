import numpy as np, json, twreg as R
exec(open('joint8.py').read().split('R.modes=modes_dir')[0]); R.modes=modes_dir
import joint6 as J, recov_reg as RR
for bl in [1.2]:
    for bd in [0.0,-0.6,-1.2,-1.8]:
        b1=(bl+bd)/2; b2=(bl-bd)/2
        r,a=J.solve((250,160),b1,b2,3); out,rr=RR.recov(a,(250,160),b1,b2)
        e1h={True:[],False:[]}
        for o in out:
            if 1<o[1]<97: e1h[o[0]].append(o[3][4]-o[2][4])
        print(bl,bd,' '.join('%s %.2f'%kv for kv in r.items()),'| recov',np.round(rr,1),'| 1h dis %.1f ch %.1f'%(np.sqrt(np.mean(np.square(e1h[True]))),np.sqrt(np.mean(np.square(e1h[False])))),flush=True)
