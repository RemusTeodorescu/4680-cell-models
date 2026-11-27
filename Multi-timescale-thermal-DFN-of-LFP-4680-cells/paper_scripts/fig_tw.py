import json, numpy as np, matplotlib, sys; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import pulsemet as PM
OUT='/home/claude/p11/tex/figures/'
C=['#2a78d6','#eb6834','#1baf7a','#eda100','#e87ba4']; INK='#2b2b2b'; MUTE='#8a8a85'; PURP='#7a5cd6'
YMAX=16
plt.rcParams.update({'font.size':8,'axes.edgecolor':MUTE,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'axes.grid':True,'grid.color':'#e6e6e2','grid.linewidth':0.5,'axes.spines.top':False,'axes.spines.right':False,'lines.linewidth':1.2,'legend.frameon':False,'legend.fontsize':6.5,'pdf.fonttype':42})
tag=sys.argv[1]; kw=json.load(open(f'{tag}_kw.json')); btag=sys.argv[2] if len(sys.argv)>2 else None
tau=np.array(kw['tw_tau']); a=np.array(kw['tw_a'])*1e3; kap=kw['tw_kappa']; r1=2.3383e-4
fig,ax=plt.subplots(2,2,figsize=(7.0,5.0)); ax=ax.ravel()
rows=PM.table(tag); brows=PM.table(btag) if btag else None
groups=[(7500,11300,90),(15600,19300,70),(23600,29900,51),(34200,37939,27),(42200,46000,8)]
for pi,(rate,lab) in enumerate([(15.1,'1C'),(30.4,'2C')]):
    x=ax[pi]
    for sgn,col,dn in [(-1,C[0],'discharge'),(1,C[1],'charge')]:
        soc=[];rm=[];rmod=[];rb=[]
        for lo,hi,sv in groups:
            rr=[r for r in rows if lo<r[0]<hi and r[1]<15 and np.sign(r[2])==sgn and abs(abs(r[2])-rate)<1.0]
            if rr: soc.append(sv); rm.append(abs(rr[0][3][2])); rmod.append(abs(rr[0][4][2]))
            if brows:
                bb=[r for r in brows if lo<r[0]<hi and r[1]<15 and np.sign(r[2])==sgn and abs(abs(r[2])-rate)<1.0]
                if bb: rb.append(abs(bb[0][4][2]))
        x.plot(soc,rm,'o',ms=4.5,color=col,label=f'measured, {dn}')
        if brows and len(rb)==len(soc): x.plot(soc,rb,':',lw=1.2,color=col,label=f'TDFN, {dn}')
        x.plot(soc,rmod,'-',lw=1.2,color=col,label=f'MT-TDFN, {dn}')
    x.set_xlabel('state of charge (%)'); x.set_ylabel('10 s pulse resistance (mΩ)'); x.legend(fontsize=6,loc='upper right'); x.set_ylim(7.5,YMAX)
    x.set_title(f'({"ab"[pi]}) 10 s pulses at {lab}, block A',loc='left',fontweight='bold',fontsize=8)
# (C) 1-10 s growth at 51 %
sel=[r for r in rows if 23600<r[0]<27000]
labs=['0.5C d','0.5C c','1C d','1C c','2C d','2C c']; xx=np.arange(6)
x=ax[2]
bw=0.26 if brows else 0.34; off=[-bw,0,bw] if brows else [-0.18,None,0.18]
x.bar(xx+off[0],[abs(r[3][2])-abs(r[3][0]) for r in sel],bw,color=C[1],label='measured')
if brows:
    bsel=[r for r in brows if 23600<r[0]<27000]
    x.bar(xx+off[1],[abs(r[4][2])-abs(r[4][0]) for r in bsel],bw,color=MUTE,label='TDFN')
x.bar(xx+off[2],[abs(r[4][2])-abs(r[4][0]) for r in sel],bw,color=C[0],label='MT-TDFN')
x.set_xticks(xx); x.set_xticklabels(labs,fontsize=6.5); x.set_ylabel('R(10 s) − R(1 s) (mΩ)'); x.legend(loc='upper right')
x.set_title('(c) 1–10 s growth, pulses at 51 % in test order',loc='left',fontweight='bold',fontsize=8)
x=ax[3]; tm=np.array([1,3,9.9,29.9,59.9])
L=[r for r in rows if 27000<r[0]<29000]
for j,(lab,ls) in enumerate([('60 s, 1C','-'),('30 s, 2C','--')]):
    n=len(L[j][3])
    x.plot(tm[:n],np.abs(L[j][3]),'o',ms=4,color=C[1],mfc='white' if j else C[1],label='measured, '+lab)
    if brows:
        LB=[r for r in brows if 27000<r[0]<29000]; x.plot(tm[:n],np.abs(LB[j][4]),ls,color=MUTE,label='TDFN, '+lab)
    x.plot(tm[:n],np.abs(L[j][4]),ls,color=C[0],label='MT-TDFN, '+lab)
x.set_xscale('log'); x.set_xlabel('time into pulse (s)'); x.set_ylabel('ΔV/ΔI (mΩ)'); x.legend(fontsize=5.8,loc='upper left')
x.set_title('(d) long discharge pulses at 51 %',loc='left',fontweight='bold',fontsize=8)
plt.tight_layout(); plt.savefig(OUT+'fig_tw.pdf'); plt.savefig(OUT+'fig_tw.png',dpi=140); print('ok')
