"""Rest voltage after 1 h following the discharge and charge steps of the C/10 GITT (block C), and the gap between the branches."""
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator
OUT='/home/claude/p11/tex/figures/'
C=['#2a78d6','#eb6834','#1baf7a']; INK='#2b2b2b'; MUTE='#8a8a85'
plt.rcParams.update({'font.size':8,'axes.edgecolor':MUTE,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'axes.grid':True,'grid.color':'#e6e6e2','grid.linewidth':0.5,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'legend.fontsize':7,'pdf.fonttype':42})
d=pd.read_pickle('/home/claude/p11/work/FC4680_block_C.pkl'); t,V,Q=d.t.values,d.V.values,d.Q.values
def rest_end(te):
    m=(t>te-60)&(t<=te); return float(V[m].mean()), float(Q[m].mean())
dis=[rest_end(12694+7200*k) for k in range(10)]; ch=[rest_end(84694+7200*k) for k in range(9)]
full=6.8495; Qn=15.11
sd=np.array([(1-(full-q)/Qn)*100 for v,q in dis]); vd=np.array([v for v,q in dis]); sc=np.array([(1-(full-q)/Qn)*100 for v,q in ch]); vc=np.array([v for v,q in ch])
o=np.argsort(sd); Pd=PchipInterpolator(sd[o],vd[o]); Pc=PchipInterpolator(sc,vc)
fig,ax=plt.subplots(1,2,figsize=(7.0,2.6),gridspec_kw=dict(width_ratios=[1.35,1]))
s=np.linspace(sd.min(),sd.max(),300); ax[0].plot(s,Pd(s),'-',color=C[0],lw=0.8)
s=np.linspace(sc.min(),sc.max(),300); ax[0].plot(s,Pc(s),'-',color=C[1],lw=0.8)
ax[0].plot(sc,vc,'^',ms=4.5,mfc='white',color=C[1],label='after charge steps'); ax[0].plot(sd,vd,'v',ms=4.5,mfc='white',color=C[0],label='after discharge steps')
ax[0].set_xlabel('state of charge (%)'); ax[0].set_ylabel('voltage after 1 h of rest (V)'); ax[0].legend(loc='lower right'); ax[0].set_xlim(0,102)
gc=[(s_,(v-float(Pd(s_)))*1e3) for s_,v in zip(sc,vc) if sd.min()<=s_<=sd.max()]; gd=[(s_,(float(Pc(s_))-v)*1e3) for s_,v in zip(sd,vd) if sc.min()<=s_<=sc.max()]
ax[1].plot(*zip(*gc),'^',ms=4.5,mfc='white',color=C[1],label='at the charge steps'); ax[1].plot(*zip(*gd),'v',ms=4.5,mfc='white',color=C[0],label='at the discharge steps')
ax[1].set_xlabel('state of charge (%)'); ax[1].set_ylabel('gap, charge − discharge (mV)'); ax[1].set_ylim(0,35); ax[1].set_xlim(0,102); ax[1].legend(loc='upper right')
for a,l in zip(ax,['(a) rest voltage of the two branches','(b) gap between the branches']): a.set_title(l,loc='left',fontweight='bold',fontsize=8)
plt.tight_layout(w_pad=1.2); plt.savefig(OUT+'fig_hyst.pdf'); plt.savefig(OUT+'fig_hyst.png',dpi=150)
print('charge-step gaps',[(round(a),round(b,1)) for a,b in gc]); print('discharge-step gaps',[(round(a),round(b,1)) for a,b in gd])
