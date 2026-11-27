import pandas as pd, numpy as np, json, sys, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT='/home/claude/p11/tex/figures/'
C=['#2a78d6','#eb6834','#1baf7a','#eda100','#e87ba4']; INK='#2b2b2b'; MUTE='#8a8a85'
plt.rcParams.update({'font.size':8,'axes.edgecolor':MUTE,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'axes.grid':True,'grid.color':'#e6e6e2','grid.linewidth':0.5,'axes.spines.top':False,'axes.spines.right':False,'lines.linewidth':1.0,'legend.frameon':False,'legend.fontsize':7,'pdf.fonttype':42})
d=pd.read_pickle('/home/claude/p11/work/FC4680_block_D.pkl'); t=d.t.values; V=d.V.values; T=d['T'].values; I=d.I.values
t0=7971.576; m=(t>=t0-60)&(t<=t0+5400); tm=t[m]-t0; Vm=V[m]; Tm=T[m]; Im=I[m]
sel=np.r_[0:len(tm):20]
tags=sys.argv[1:]; P={k:json.load(open(f'prof_{k}.json')) for k in tags}
lab={'P1':'TDFN (companion paper)','MT':'interface only','F':'one-state hysteresis','TW4':'MT-TDFN','TWF':'MT-TDFN','TW7':'MT-TDFN','TW9':'MT-TDFN','TW10':'MT-TDFN','TW12':'MT-TDFN','TW13':'MT-TDFN','P1fx':'TDFN (companion paper)','P1B':'TDFN (companion paper)','Ffx':'one-state hysteresis'}; col={'P1':MUTE,'MT':C[2],'F':C[3],'TW4':C[0],'TWF':C[0],'TW7':C[0],'TW9':C[0],'TW10':C[0],'TW12':C[0],'TW13':C[0],'P1fx':MUTE,'P1B':MUTE,'Ffx':C[3]}
fig,ax=plt.subplots(4,1,figsize=(7.0,7.2),sharex=False,gridspec_kw=dict(height_ratios=[0.8,1.4,1.0,1.0]))
ax[0].plot(tm[sel],Im[sel],color=INK,lw=0.6); ax[0].set_ylabel('current (A)'); ax[0].set_xlim(-60,1860)
ax[1].plot(tm[sel],Vm[sel],color=C[1],lw=0.8,label='measured')
for k in tags: ax[1].plot(P[k]['t'],P[k]['V'],color=col[k],lw=0.7,label=lab[k])
ax[1].set_ylabel('voltage (V)'); ax[1].set_xlim(-60,1860); ax[1].set_ylim(2.88,3.56); ax[1].legend(ncol=4,loc='lower left',fontsize=6.5)
# residual on 1 s grid
grid=np.arange(0.5,1800,1.0); idx=np.searchsorted(tm,grid); Vmeas=np.array([Vm[max(i-20,0):i].mean() for i in idx])
for k in tags: ax[2].plot(grid,(np.interp(grid,P[k]['t'],P[k]['V'])-Vmeas)*1e3,color=col[k],lw=0.6,label=lab[k])
ax[2].axhline(0,color=INK,lw=0.5); ax[2].set_ylabel('model − measured (mV)'); ax[2].set_xlim(-60,1860); ax[2].set_xlabel('time from start of profile (s)')
ax[3].plot(tm[sel],Tm[sel],color=C[1],lw=0.9,label='measured, can')
for k in tags: ax[3].plot(P[k]['t'],P[k]['Tcan'],color=col[k],lw=0.9,label=lab[k]+', can node')
ax[3].set_ylabel('temperature (°C)'); ax[3].set_xlabel('time from start of profile (s), profile then 1 h rest'); ax[3].legend(loc='upper right',fontsize=6.5)
for a,l in zip(ax,['(a) current, negative = discharge','(b) terminal voltage','(c) voltage residual','(d) can temperature']): a.set_title(l,loc='left',fontweight='bold',fontsize=8)
plt.tight_layout(); plt.savefig(OUT+'fig_profile.pdf'); plt.savefig(OUT+'fig_profile.png',dpi=140)
