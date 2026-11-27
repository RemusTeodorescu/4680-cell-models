"""data figures for paper 1.1 (no model): reproducibility, EIS vs SOC, rate dependence + GITT"""
import pandas as pd, numpy as np, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
W='/home/claude/p11/work/'; XMAX=16; OUT='/home/claude/p11/tex/figures/'
C=['#2a78d6','#eb6834','#1baf7a','#eda100','#e87ba4','#7a5cd6']; INK='#2b2b2b'; MUTE='#8a8a85'
plt.rcParams.update({'font.size':8,'axes.edgecolor':MUTE,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'axes.grid':True,'grid.color':'#e6e6e2','grid.linewidth':0.5,'axes.spines.top':False,'axes.spines.right':False,'lines.linewidth':1.4,'legend.frameon':False,'legend.fontsize':7,'pdf.fonttype':42})
def panel(a,l): a.set_title(l,loc='left',fontweight='bold',fontsize=8)
# ---------- Sept relaxations
S=pd.read_csv('data/bench/fc4680_c1_1C_2C_2026-09-29.csv',comment='#')
def sept_relax(step):
    r=S[S.step_index==step+1]; d=S[S.step_index==step]
    tc=d.test_time_s.values[-1]; return r.test_time_s.values-tc, r.voltage_V.values
def bio_relax(pkl,Ip_sign_lab):
    d=pd.read_pickle(pkl); t=d.t.values; I=d.I.values; V=d.V.values
    on=np.abs(I)>0.05; e=np.r_[0,np.nonzero(np.diff(on.astype(int)))[0]+1,len(I)]; out={}
    for a,b in zip(e[:-1],e[1:]):
        if on[a] or a==0: continue
        pa=e[np.searchsorted(e,a)-1]; Ip=np.median(I[pa:a])
        if Ip>-1 or V[a-1]>2.05: continue
        lab='2C' if Ip<-25 else '1C'; tc=t[a-1]; out[lab]=(t[a:b]-tc,V[a:b])
    return out
B28=bio_relax(W+'FC4680_block_B.pkl',None)
B21=bio_relax('/home/claude/bblock/work/FC4680_block_B_C01.pkl',None)
fig,ax=plt.subplots(1,2,figsize=(7.0,2.8))
for a,lab,step in [(ax[0],'1C',3),(ax[1],'2C',7)]:
    ts,vs=sept_relax(step); m=ts>0; a.plot(ts[m],vs[m],color=C[1],label='measured, September (0.1 s logging)')
    if lab in B21: tt,vv=B21[lab]; m=tt>0; a.plot(tt[m],vv[m],color=C[2],label='measured, October (1 s logging)')
    tt,vv=B28[lab]; m=tt>0; a.plot(tt[m],vv[m],color=C[0],ls='--',label='measured, October rerun (1 ms logging, first 5 s)')
    a.set_xscale('log'); a.set_xlim(0.04,1.2e4); a.set_xlabel('time after cut-off at 2.0 V (s)'); a.set_ylabel('voltage (V)')
    panel(a,f'({"a" if lab=="1C" else "b"}) after the {lab} discharge')
ax[0].legend(loc='upper left',fontsize=6.5); ax[1].legend(loc='upper left',fontsize=6.5)
plt.tight_layout(); plt.savefig(OUT+'fig_reproducibility.pdf'); plt.savefig(OUT+'fig_reproducibility.png',dpi=150); plt.close()
# numbers for text
rep={}
for lab,step in [('1C',3),('2C',7)]:
    ts,vs=sept_relax(step); tt,vv=B28[lab]
    rep[lab]={str(s):[float(np.interp(s,ts,vs)),float(np.interp(s,tt,vv))] for s in [0.1,0.3,1,3,10,30,100,300,1000,3000]}
json.dump(rep,open(W+'rep.json','w'),indent=1)
# ---------- EIS vs SOC
E=json.load(open(W+'ana_eis.json'))['eis']
fig,ax=plt.subplots(1,2,figsize=(7.0,2.8))
import os
from scipy.optimize import nnls as _nnls
def _drt(f,Z,lam=30):
    m=f<=1300; f=f[m]; Z=Z[m]; w=2*np.pi*f; tau=np.logspace(-5,3,121)
    K=1/(1+1j*np.outer(w,tau)); A=np.hstack([np.ones((len(w),1)),(1j*w)[:,None]*1e-6,K])
    Ar=np.vstack([A.real,A.imag]); b=np.r_[Z.real,Z.imag]; wt=1/np.abs(np.r_[Z,Z]); Ar*=wt[:,None]; b=b*wt
    D=np.zeros((len(tau)-2,A.shape[1]))
    for i in range(len(tau)-2): D[i,2+i:5+i]=[1,-2,1]
    x,_=_nnls(np.vstack([Ar,lam*D]),np.r_[b,np.zeros(len(tau)-2)]); return tau,x
for k,soc in enumerate([90,70,50,30,10]):
    d=pd.read_pickle(W+f'FC4680_block_F_EIS_{soc}SOC.pkl'); f=d['freq/Hz'].values
    ax[0].plot(d['Re(Z)/Ohm']*1e3,d['-Im(Z)/Ohm']*1e3,'o',ms=2.2,color=C[k],mfc='white',mew=0.8,label=f'measured, {soc} %')
    dr=np.load(W+f'drt_{soc}.npy'); g=dr[:,1]/np.gradient(np.log(dr[:,0]))*1e3
    ax[1].plot(dr[:,0],g,color=C[k],lw=1.6,alpha=0.45,label=f'measured, {soc} %')
    fe=f'/home/claude/p11/eis7/eis_{soc}.json'
    if os.path.exists(fe):
        e=json.load(open(fe)); ax[0].plot(np.array(e['ReZ'])*1e3,-np.array(e['ImZ'])*1e3,'-',lw=1.0,color=C[k],label=f'MT-TDFN, {soc} %')
        tg=np.array(e['taus']); Rk=np.array(e['Rk']); wv=2*np.pi*f
        Zm=e['R0']+np.array([np.sum(Rk/(1+1j*wi*tg)) for wi in wv])+e['slope']/(1j*wv)
        tm,xm=_drt(f,Zm); ax[1].plot(tm,xm[2:]/np.gradient(np.log(tm))*1e3,'--',lw=1.0,color=C[k],label=f'MT-TDFN, {soc} %')
fb='/home/claude/p11/eis7/eis_p1_50.json'
if os.path.exists(fb):
    e=json.load(open(fb)); ax[0].plot(np.array(e['ReZ'])*1e3,-np.array(e['ImZ'])*1e3,'-',lw=2.2,color=MUTE,label='TDFN, 50 %')
    ax[0].annotate('TDFN, 50 %:\nno arc, 11.1 mΩ\nfrom 10 kHz to 1 Hz',xy=(11.15,0.15),xytext=(12.2,1.9),fontsize=6,color=INK,arrowprops=dict(arrowstyle='->',lw=0.6,color=MUTE))
    d=pd.read_pickle(W+'FC4680_block_F_EIS_50SOC.pkl'); f=d['freq/Hz'].values; tg=np.array(e['taus']); Rk=np.array(e['Rk']); wv=2*np.pi*f
    Zm=e['R0']+np.array([np.sum(Rk/(1+1j*wi*tg)) for wi in wv])+e['slope']/(1j*wv)
    tm,xm=_drt(f,Zm); ax[1].plot(tm,xm[2:]/np.gradient(np.log(tm))*1e3,':',lw=1.4,color=MUTE,label='TDFN, 50 %')
ax[0].set_xlabel('Re Z (mΩ)'); ax[0].set_ylabel('−Im Z (mΩ)'); ax[0].set_aspect('equal'); ax[0].set_ylim(-1,5.5); ax[0].set_xlim(4,XMAX); ax[0].legend(loc='upper left',fontsize=5.3,ncol=2,columnspacing=0.6)
ax[1].set_xscale('log'); ax[1].set_xlim(1e-5,20); ax[1].set_ylim(0,3.2); ax[1].legend(fontsize=5.3,ncol=2,loc='upper left'); ax[1].set_xlabel('time constant τ (s)'); ax[1].set_ylabel('g(τ) (mΩ per ln τ)')
ax[1].axvspan(1e-3,1e-1,color=C[0],alpha=0.07)
panel(ax[0],'(a) impedance, 10 kHz – 10 mHz'); panel(ax[1],'(b) distribution of relaxation times')
plt.tight_layout(); plt.savefig(OUT+'fig_eis.pdf'); plt.savefig(OUT+'fig_eis.png',dpi=150); plt.close()
# ---------- rate dependence + GITT
P=pd.read_pickle('/home/claude/bblock/work/pulses.pkl'); P=P[P.dur==10]
G=pd.DataFrame(json.load(open(W+'ana2.json'))['gitt'])
fig,ax=plt.subplots(1,3,figsize=(7.0,2.5))
import sys as _s; _s.path.insert(0,'/home/claude/p11/tw'); import os as _o; _cw=_o.getcwd(); _o.chdir('/home/claude/p11/tw')
import pulsemet as PM, gittmet as GM
rows=PM.table('tw10'); gout=GM.run('tw10',show=False)
BT='p1b'; brows=PM.table(BT) if _o.path.exists(f'blk_A_{BT}.json') else None; bgout=GM.run(BT,show=False) if _o.path.exists(f'blk_C_{BT}.json') else None; _o.chdir(_cw)
groups=[(7500,11300,90),(15600,19300,70),(23600,29900,50),(34200,37939,27),(42200,46000,8)]
for k,soc in enumerate([90,70,50,27,8]):
    q=P[(abs(P.SOC-soc)<3)&(P.I<0)].sort_values('I')
    ax[0].plot(-q.I/15.3,q['R_9.9'],'o',ms=3.5,color=C[k],label=f'{soc} %')
    lo,hi,_=groups[k]; rr=sorted([r for r in rows if lo<r[0]<hi and r[2]<0 and r[1]<15],key=lambda r:-r[2])
    ax[0].plot([-r[2]/15.3 for r in rr],[abs(r[4][2]) for r in rr],'-',lw=1.0,color=C[k])
    if brows:
        bb=sorted([r for r in brows if lo<r[0]<hi and r[2]<0 and r[1]<15],key=lambda r:-r[2])
        ax[0].plot([-r[2]/15.3 for r in bb],[abs(r[4][2]) for r in bb],':',lw=1.1,color=C[k])
ax[0].set_xlabel('discharge pulse rate (C)'); ax[0].set_ylabel('pulse resistance (mΩ)'); ax[0].legend(fontsize=6,loc='upper right',title='measured (o), MT-TDFN (—), TDFN (···)',title_fontsize=5.0)
panel(ax[0],'(a) 10 s discharge pulse resistance')
d=G[G.dir=='dis']; c=G[G.dir=='chg']
ax[1].plot(d.SOC,d.OCV,'o',ms=3.5,color=C[0],label='measured, after discharge'); ax[1].plot(c.SOC,c.OCV,'s',ms=3.5,color=C[1],label='measured, after charge')
gd=sorted([o for o in gout if o[0]=='dis'],key=lambda o:o[1]); gc=sorted([o for o in gout if o[0]=='ch'],key=lambda o:o[1])
def _ocvmod(o,ref):
    j=int(np.argmin(np.abs(ref.SOC.values-o[1]))); return ref.OCV.values[j]+o[4]*1e-3
ax[1].plot([o[1] for o in gd],[_ocvmod(o,d) for o in gd],'-',lw=1.0,color=C[0],label='MT-TDFN')
ax[1].plot([o[1] for o in gc],[_ocvmod(o,c) for o in gc],'-',lw=1.0,color=C[1])
if bgout:
    bd=sorted([o for o in bgout if o[0]=='dis'],key=lambda o:o[1]); bc=sorted([o for o in bgout if o[0]=='ch'],key=lambda o:o[1])
    ax[1].plot([o[1] for o in bd],[_ocvmod(o,d) for o in bd],':',lw=1.1,color=C[0],label='TDFN')
    ax[1].plot([o[1] for o in bc],[_ocvmod(o,c) for o in bc],':',lw=1.1,color=C[1])
ax[1].set_xlabel('SOC (%)'); ax[1].set_ylabel('voltage after 1 h rest (V)'); ax[1].set_ylim(3.1,3.45); ax[1].legend(loc='lower right',fontsize=6); panel(ax[1],'(b) GITT, C/10')
for col,lab,k,ii in [('relax_1s','1 s',0,0),('relax_10s','10 s',1,1),('relax_100s','100 s',2,2),('relax_3590','1 h',3,4)]:
    ax[2].plot(d.SOC,d[col]*1e3,'o',ms=3.5,color=C[k],label=lab)
    ax[2].plot([o[1] for o in gd],[abs(o[3][ii]) for o in gd],'-',lw=1.0,color=C[k])
    if bgout: ax[2].plot([o[1] for o in bd],[abs(o[3][ii]) for o in bd],':',lw=1.1,color=C[k])
ax[2].set_xlabel('SOC (%)'); ax[2].set_ylabel('recovery after C/10 step (mV)'); ax[2].legend(loc='upper right',fontsize=6,title='measured (o), MT-TDFN (—), TDFN (···)',title_fontsize=5.0); panel(ax[2],'(c) relaxation, C/10')
plt.tight_layout(); plt.savefig(OUT+'fig_rate_gitt.pdf'); plt.savefig(OUT+'fig_rate_gitt.png',dpi=150); plt.close()
print('ok')
