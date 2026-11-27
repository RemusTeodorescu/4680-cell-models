import json, numpy as np, pandas as pd, matplotlib, sys; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import gittmet as G
OUT='/home/claude/p11/tex/figures/'
C=['#2a78d6','#eb6834','#1baf7a','#eda100','#e87ba4']; INK='#2b2b2b'; MUTE='#8a8a85'; PURP='#7a5cd6'
plt.rcParams.update({'font.size':8,'axes.edgecolor':MUTE,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'axes.grid':True,'grid.color':'#e6e6e2','grid.linewidth':0.5,'axes.spines.top':False,'axes.spines.right':False,'lines.linewidth':1.0,'legend.frameon':False,'legend.fontsize':6.5,'pdf.fonttype':42})
tag=sys.argv[1]
d=pd.read_pickle('/home/claude/p11/work/FC4680_block_C.pkl'); t=d.t.values; V=d.V.values
b=json.load(open(f'blk_C_{tag}.json')); tb=np.array(b['t']); Vb=np.array(b['V'])
btag=sys.argv[2] if len(sys.argv)>2 else 'base'
b0=json.load(open(f'blk_C_{btag}.json')); t0=np.array(b0['t']); V0=np.array(b0['V'])
fig=plt.figure(figsize=(7.0,5.6)); gs=fig.add_gridspec(3,2,height_ratios=[1.3,0.8,1.3])
a=fig.add_subplot(gs[0,:]); sel=np.r_[0:len(t):5]; th=t[sel]/3600
a.plot(th,V[sel],color=C[1],lw=0.9,label='measured')
a.plot(t0/3600,V0,color=MUTE,lw=0.7,label='TDFN')
a.plot(tb/3600,Vb,color=C[0],lw=0.7,label='MT-TDFN')
a.set_xlim(0.5,39.6); a.set_ylim(3.1,3.5); a.set_ylabel('voltage (V)'); a.legend(ncol=3,loc='lower left')
a.set_title('(a) GITT at C/10: ten discharge and nine charge steps of 1 h, each followed by 1 h of rest',loc='left',fontweight='bold',fontsize=8)
a2=fig.add_subplot(gs[1,:],sharex=a); g=np.arange(1900,142000,30.0)
vm=np.interp(g,t,V)
gg=g[g>=t0[0]]; a2.plot(gg/3600,(np.interp(gg,t0,V0)-np.interp(gg,t,V))*1e3,color=MUTE,lw=0.7,label='TDFN')
a2.plot(g/3600,(np.interp(g,tb,Vb)-vm)*1e3,color=C[0],lw=0.7,label='MT-TDFN'); a2.legend(ncol=2,loc='lower left',fontsize=6)
a2.axhline(0,color=INK,lw=0.4); a2.set_ylim(-60,60); a2.set_ylabel('model − meas. (mV)'); a2.set_xlabel('time (h)')
a2.set_title('(b) residual',loc='left',fontweight='bold',fontsize=8)
out=G.run(tag,show=False); out0=G.run(btag,show=False)
for col,(dirn,lab) in enumerate([('dis','after discharge steps'),('ch','after charge steps')]):
    ax=fig.add_subplot(gs[2,col])
    rows=[o for o in out if o[0]==dirn and 1<o[1]<97]; rows0=[o for o in out0 if o[0]==dirn and 1<o[1]<97]
    soc=np.array([o[1] for o in rows])
    for k,(ti,mk) in enumerate([(1,'s'),(2,'o'),(4,'D')]):
        ax.plot(soc,[abs(o[2][ti]) for o in rows],mk,ms=3.5,mfc='white',color=C[k+1],label=f'measured, {[1,10,100,1000,3590][ti]} s')
        s0=np.array([o[1] for o in rows0]); ax.plot(s0,[abs(o[3][ti]) for o in rows0],':',color=C[k+1],lw=1.1,label=f'TDFN, {[1,10,100,1000,3590][ti]} s')
        ax.plot(soc,[abs(o[3][ti]) for o in rows],'-',color=C[k+1],lw=1.0,label=f'MT-TDFN, {[1,10,100,1000,3590][ti]} s')
    ax.set_xlabel('state of charge (%)'); ax.set_ylabel('recovery (mV)'); ax.set_ylim(0,62)
    if col==1: ax.legend(fontsize=5.4,ncol=3,loc='upper center',columnspacing=0.8,handlelength=1.4)
    ax.set_title(f'({"c" if col==0 else "d"}) recovery {lab}',loc='left',fontweight='bold',fontsize=8)
plt.tight_layout(); plt.savefig(OUT+'fig_gitt.pdf'); plt.savefig(OUT+'fig_gitt.png',dpi=140); print('ok')
