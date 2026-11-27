import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT='/home/claude/p11/tex/figures/'
C=['#2a78d6','#eb6834','#1baf7a','#eda100','#e87ba4','#7a5cd6']; INK='#2b2b2b'; MUTE='#8a8a85'
plt.rcParams.update({'font.size':8,'axes.edgecolor':MUTE,'axes.labelcolor':INK,'xtick.color':INK,'ytick.color':INK,'axes.grid':True,'grid.color':'#e6e6e2','grid.linewidth':0.5,'axes.spines.top':False,'axes.spines.right':False,'lines.linewidth':1.4,'legend.frameon':False,'legend.fontsize':7,'pdf.fonttype':42})
V=json.load(open('val_fm.json')); import os; VB=json.load(open('val_p1.json')) if os.path.exists('val_p1.json') else None; D=json.load(open('dataR.json')); g=np.array(D['grid'])[:10]
allv=[x for k in V for x in (VB[k]['W1'] if VB else [])]
HI=max(8.0,np.ceil(max(allv+[8]))+0.5) if VB else 8.0; YA=max(10.5,HI+1)
fig,ax=plt.subplots(1,2,figsize=(7.0,3.0),gridspec_kw=dict(width_ratios=[1.35,1]))
a=ax[0]
for k,(key,lab) in enumerate([('90_-15.1','90 %'),('51_-15.1','51 %'),('8_-15.1','8 %')]):
    v=V[key]; a.plot(g,v['meas'],'o',ms=4,color=C[k],alpha=0.9,label=f'measured, {lab}')
    if VB: a.plot(g,VB[key]['W1'],':',color=C[k],lw=1.2,label=f'TDFN, {lab}')
    a.plot(g,v['W1'],'-',color=C[k],label=f'MT-TDFN, {lab}')
a.set_xscale('log'); a.set_xlabel('time after current step (s)'); a.set_ylabel('ΔV/ΔI (mΩ)'); a.set_ylim(4,YA)
a.legend(ncol=3,loc='upper left',fontsize=5.8,columnspacing=0.8,handlelength=1.5); a.set_title('(a) 1C discharge pulses, first second',loc='left',fontweight='bold',fontsize=8)
a=ax[1]; keys=list(V.keys()); rw=[np.sqrt(np.mean((np.array(V[k]['W1'])-np.array(V[k]['meas']))**2)) for k in keys]; rp=[np.sqrt(np.mean((np.array(VB[k]['W1'])-np.array(V[k]['meas']))**2)) for k in keys] if VB else rw
gi={0.001:0,0.01:3,0.1:6,1.0:9}; mk={0.001:'o',0.01:'s',0.1:'^',1.0:'D'}; cc={0.001:C[0],0.01:C[1],0.1:C[2],1.0:C[3]}
for tt,ii in gi.items():
    xm=[V[k]['meas'][ii] for k in keys]; ym=[V[k]['W1'][ii] for k in keys]
    a.plot(xm,ym,mk[tt],ms=4,color=cc[tt],label=f'{tt*1e3:g} ms' if tt<1 else '1 s')
if VB:
    for tt,ii in gi.items():
        a.plot([V[k]['meas'][ii] for k in keys],[VB[k]['W1'][ii] for k in keys],mk[tt],ms=4,mfc='white',color=MUTE,label=None)
lo,hi=4.5,HI; a.plot([lo,hi],[lo,hi],color=INK,lw=0.7); a.fill_between([lo,hi],[lo-0.35,hi-0.35],[lo+0.35,hi+0.35],color=MUTE,alpha=0.15,lw=0)
a.set_xlim(lo,hi); a.set_ylim(lo,hi); a.set_aspect('equal'); a.set_xlabel('measured ΔV/ΔI (mΩ)'); a.set_ylabel('modelled ΔV/ΔI (mΩ)')
a.legend(fontsize=6.5,loc='lower right',title='time after step\n(filled MT-TDFN,\nopen TDFN)',title_fontsize=6.0)
a.text(HI-0.2,HI-0.2,'band: ±0.35 mΩ\n10 pulses, all SOC,\nrates, directions',ha='right',va='top',fontsize=6.3,color=INK)
a.set_title('(b) measured against modelled, all pulses',loc='left',fontweight='bold',fontsize=8)
plt.tight_layout(); plt.savefig(OUT+'fig_fast.pdf'); plt.savefig(OUT+'fig_fast.png',dpi=150)
json.dump(dict(keys=keys,rms_mt=rw,rms_p1=rp),open('/home/claude/p11/work/fast_rms.json','w'),indent=1)
print(np.round(rw,3),np.round(rp,2))
