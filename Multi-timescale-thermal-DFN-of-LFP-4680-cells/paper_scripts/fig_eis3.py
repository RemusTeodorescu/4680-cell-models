"""Impedance figure, paper 1.1 (v27, 17 Nov: measured DRT at 90 and 10 % added to panel c; legend of panel b removed): Re Z and -Im Z against frequency at 90/50/10 % SOC, DRT at 50 % up to 1 s."""
import pandas as pd, numpy as np, json, os, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.optimize import nnls
W='/home/claude/p11/work/'; E='/home/claude/p11/eis7/'; OUT='/home/claude/p11/tex/figures/'
C={90:'#2a78d6',50:'#1baf7a',10:'#e87ba4'}; INK='#2b2b2b'; MUTE='#8a8a85'
plt.rcParams.update({'font.size':8,'axes.edgecolor':MUTE,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'axes.grid':True,'grid.color':'#e6e6e2','grid.linewidth':0.5,'axes.spines.top':False,'axes.spines.right':False,'lines.linewidth':1.3,'legend.frameon':False,'legend.fontsize':6.3,'pdf.fonttype':42})
def zmod(e,f):
    tg=np.array(e['taus']); Rk=np.array(e['Rk']); w=2*np.pi*f
    return e['R0']+np.array([np.sum(Rk/(1+1j*wi*tg)) for wi in w])+e['slope']/(1j*w)
def drt(f,Z,lam=30):
    m=f<=1300; f=f[m]; Z=Z[m]; w=2*np.pi*f; tau=np.logspace(-5,3,121)
    K=1/(1+1j*np.outer(w,tau)); A=np.hstack([np.ones((len(w),1)),(1j*w)[:,None]*1e-6,K])
    Ar=np.vstack([A.real,A.imag]); b=np.r_[Z.real,Z.imag]; wt=1/np.abs(np.r_[Z,Z]); Ar*=wt[:,None]; b=b*wt
    D=np.zeros((len(tau)-2,A.shape[1]))
    for i in range(len(tau)-2): D[i,2+i:5+i]=[1,-2,1]
    x,_=nnls(np.vstack([Ar,lam*D]),np.r_[b,np.zeros(len(tau)-2)]); return tau,x[2:]/np.gradient(np.log(tau))
fig,ax=plt.subplots(1,3,figsize=(7.2,2.7),gridspec_kw=dict(width_ratios=[1,1,0.95]))
for soc in (90,50,10):
    d=pd.read_pickle(W+f'FC4680_block_F_EIS_{soc}SOC.pkl'); f=d['freq/Hz'].values; Zr=d['Re(Z)/Ohm'].values*1e3; Zi=d['-Im(Z)/Ohm'].values*1e3
    e=json.load(open(E+f'eis_f13_{soc}.json')); Zm=zmod(e,f)*1e3
    ax[0].plot(f,Zr,'o',ms=2.4,mfc='white',mew=0.8,color=C[soc],label=f'measured, {soc} %')
    ax[0].plot(f,Zm.real,'-',color=C[soc],label=f'MT-TDFN, {soc} %')
    ax[1].plot(f,Zi,'o',ms=2.4,mfc='white',mew=0.8,color=C[soc]); ax[1].plot(f,-Zm.imag,'-',color=C[soc])
    if soc==50:
        b=json.load(open(E+'eis_p1_50.json')); Zb=zmod(b,f)*1e3
        ax[0].plot(f,Zb.real,':',lw=1.6,color=MUTE,label='TDFN, 50 %'); ax[1].plot(f,-Zb.imag,':',lw=1.6,color=MUTE)
        t,x=drt(f,Zm/1e3); mm=t<=1.0; ax[2].plot(t[mm],x[mm]*1e3,'-',color=C[50],label='MT-TDFN, 50 %',zorder=3)
        t,x=drt(f,Zb/1e3); mm=t<=1.0; ax[2].plot(t[mm],x[mm]*1e3,':',lw=1.6,color=MUTE,label='TDFN, 50 %')
    t,x=drt(f,(Zr-1j*Zi)/1e3); mm=t<=1.0
    ax[2].plot(t[mm],x[mm]*1e3,'o-',ms=2.2,mfc='white',mew=0.7,lw=0.5,color=C[soc],label=f'measured, {soc} %',zorder=4 if soc==50 else 2)
for a in ax[:2]:
    a.set_xscale('log'); a.set_xlim(1.2e4,8e-3); a.set_xlabel('frequency (Hz)'); a.axvspan(100,1.2e4,color=MUTE,alpha=0.08,lw=0)
ax[0].set_ylabel('Re Z (mΩ)'); ax[0].set_ylim(3.5,13); ax[0].legend(loc='upper left',ncol=1)
ax[1].set_ylabel('−Im Z (mΩ)'); ax[1].set_ylim(-1.2,6); ax[1].axhline(0,color=INK,lw=0.4)
ax[1].text(1.0e3,4.2,'no inductance\nin the model',fontsize=6,ha='center',color=INK)
ax[2].set_xscale('log'); ax[2].set_xlim(1e-4,1.0); ax[2].set_ylim(0,1.45); ax[2].axvspan(1e-3,1e-1,color='#2a78d6',alpha=0.07,lw=0)
ax[2].set_xlabel('time constant τ (s)'); ax[2].set_ylabel('g(τ) (mΩ per ln τ)'); ax[2].legend(loc='upper left',ncol=2,columnspacing=0.8,handlelength=1.6,fontsize=5.6)
for a,l in zip(ax,['(a) real part','(b) imaginary part','(c) relaxation times']): a.set_title(l,loc='left',fontweight='bold',fontsize=8)
plt.tight_layout(w_pad=0.6); plt.savefig(OUT+'fig_eis.pdf'); plt.savefig(OUT+'fig_eis.png',dpi=150)
# numbers
for soc in (90,50,10):
    d=pd.read_pickle(W+f'FC4680_block_F_EIS_{soc}SOC.pkl'); f=d['freq/Hz'].values; m=(f<=100)&(f>=0.01)
    Zm=zmod(json.load(open(E+f'eis_f13_{soc}.json')),f[m])*1e3
    print(soc,'Re max %.2f'%np.abs(Zm.real-d['Re(Z)/Ohm'].values[m]*1e3).max(),'Im max %.2f'%np.abs(-Zm.imag-d['-Im(Z)/Ohm'].values[m]*1e3).max(),
          'Im max f>=0.1 %.2f'%np.abs((-Zm.imag-d['-Im(Z)/Ohm'].values[m]*1e3)[f[m]>=0.1]).max())
