import numpy as np, matplotlib, json; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, FancyArrowPatch, FancyBboxPatch
OUT='/home/claude/p11/tex/figures/'
C=['#2a78d6','#eb6834','#1baf7a','#eda100','#e87ba4']; INK='#2b2b2b'; MUTE='#8a8a85'
plt.rcParams.update({'font.size':7.5,'pdf.fonttype':42,'axes.edgecolor':MUTE})
fig=plt.figure(figsize=(7.0,5.4))
# ---------- (A) repeating unit
ax=fig.add_axes([0.02,0.45,0.56,0.49]); ax.set_xlim(0,10); ax.set_ylim(0,6); ax.axis('off')
ax.text(0,6.15,'(a) repeating unit through the stack',fontweight='bold',fontsize=8)
lay=[(0,0.5,'#c98b4a','Cu'),(0.5,3.5,'#e9e9e6','anode'),(3.5,4.6,'#f6f3e9','separator'),(4.6,8.6,'#eef3fb','cathode'),(8.6,9.1,'#b8bcc2','Al')]
for x0,x1,col,lab in lay:
    ax.add_patch(Rectangle((x0,0.6),x1-x0,3.6,fc=col,ec=MUTE,lw=0.6)); ax.text((x0+x1)/2,4.35,lab,ha='center',fontsize=7)
rng=np.random.default_rng(3)
for (x0,x1,col,r) in [(0.7,3.3,'#5b5b5b',0.22),(4.8,8.4,C[0],0.16)]:
    for i in range(int((x1-x0)/0.55)):
        for j in range(5):
            xx=x0+0.3+i*0.55+rng.uniform(-0.05,0.05); yy=1.0+j*0.68+rng.uniform(-0.05,0.05)
            if xx<x1-0.15: ax.add_patch(Circle((xx,yy),r,fc=col,ec='white',lw=0.4,alpha=0.85))
ax.add_patch(FancyArrowPatch((3.2,2.4),(5.0,2.4),arrowstyle='-|>',mutation_scale=9,color=C[1],lw=1.2))
ax.text(4.05,2.6,'Li$^+$, $c_e$, $\\phi_e$',ha='center',fontsize=6.5,color=C[1])
ax.text(4.75,0.2,'cathode CV: $\\bar\\theta$, $c_{se}$, $\\bar q$, $m_k$, shell $\\eta_{sh}$',fontsize=6.5)
ax.text(0.6,0.2,'graphite: $U_-(\\theta_-)$',fontsize=6.5)
# interface inset
ax.add_patch(FancyBboxPatch((5.9,4.72),4.05,1.1,boxstyle='round,pad=0.05',fc='white',ec=C[0],lw=0.8))
ax.text(6.0,5.6,'each interface',fontsize=6.5,fontweight='bold',color=C[0])
ax.text(6.0,5.33,'$j^{Li}$: Butler–Volmer, $i_0$ at fixed composition',fontsize=6.2)
ax.text(6.0,5.07,'$j_{dl}=a_sC_{dl}\\,\\partial_t(\\phi_s-\\phi_e-v_f)$, thin-layer PNP',fontsize=6.0)
ax.text(6.0,4.81,'cathode surface film $R_f\\parallel C_f$, voltage $v_f$',fontsize=6.0)
ax.plot([7.2,7.5],[4.72,4.1],color=C[0],lw=0.6)
# thermal
ax.add_patch(FancyBboxPatch((0.1,4.75),5.5,1.05,boxstyle='round,pad=0.05',fc='white',ec=C[1],lw=0.8))
ax.text(0.2,5.55,'two-node thermal balance',fontsize=6.5,fontweight='bold',color=C[1])
ax.text(0.2,5.15,'roll $C_r$ ($q$, $I^2R_s$) – $R_{int}$ – can $C_c$ – $hA$ – ambient',fontsize=6.2)
ax.text(0.2,4.85,'$q=j^{Li}(\\phi_s-\\phi_e-U_{eq}+T\\partial_TU)$ + ohmic',fontsize=6.2)
# ---------- (B) branch populations
bx=fig.add_axes([0.695,0.55,0.295,0.38])
th=np.linspace(0.1,0.88,200); Ueq=3.425-0.03*(th-0.5)**3-0.05*np.clip(th-0.72,0,None)
bx.plot(th,Ueq,color=INK,lw=1.0,label='$U_{eq}$ (GITT mean)')
bx.plot(th,Ueq+0.02,color=C[1],lw=0.9,ls='--',label='delithiation branch')
bx.plot(th,Ueq-0.02*(1+1.2*(th-0.5)),color=C[0],lw=0.9,ls='--',label='lithiation branch')
for x0,mm in [(0.3,0.8),(0.45,-0.2),(0.62,-0.9)]:
    u0=np.interp(x0,th,Ueq); bx.plot([x0,x0],[u0,u0+0.02*mm],color=C[2],lw=2)
bx.annotate('switch: $\\chi|r_\\theta|$',xy=(0.45,np.interp(0.45,th,Ueq)-0.004),xytext=(0.13,3.458),fontsize=6.3,arrowprops=dict(arrowstyle='->',lw=0.6,color=C[2]),color=C[2])
bx.annotate('relax: $1/\\tau_k$',xy=(0.62,np.interp(0.62,th,Ueq)-0.012),xytext=(0.60,3.458),fontsize=6.3,arrowprops=dict(arrowstyle='->',lw=0.6,color=C[2]),color=C[2])
bx.set_xlabel('cathode stoichiometry $\\theta$'); bx.set_ylabel('cathode potential (V)'); bx.legend(fontsize=5.8,loc='lower left',frameon=False,bbox_to_anchor=(0.0,0.0))
bx.set_ylim(3.35,3.47); bx.grid(color='#e6e6e2',lw=0.5)
bx.set_title('(b) branch populations, $k=1\\ldots10$',loc='left',fontweight='bold',fontsize=8)
# ---------- (C) time scales
cx=fig.add_axes([0.08,0.09,0.88,0.31]); cx.set_xscale('log'); cx.set_xlim(1e-4,1e5); cx.set_ylim(0,7)
bands=[(6,1e-4,1e-3,'diffuse layer (ns–µs): lumped into $C_{dl}$, below the 1 ms sampling',MUTE),(5,1e-3,1,'double layer and kinetics',C[0]),(4,1,300,'electrolyte and particle diffusion',C[3]),(3,0.25,300,'lithiated shell: end of discharge',C[1]),
       (2,1,300,'fast populations: sublinear polarisation',C[2]),(1,1e3,3e4,'slow populations: hysteresis, slow relaxation',C[4]),(0,1e2,2e4,'two-node thermal response','#7a5cd6')]
for y,a,b,lab,col in bands:
    cx.add_patch(Rectangle((a,y+0.15),b-a,0.7,fc=col,alpha=0.35 if col!=MUTE else 0.2,ec=col,lw=0.6))
    cx.text(b*1.3 if b<1e3 else a/1.3, y+0.5, lab, va='center', ha='left' if b<1e3 else 'right', fontsize=6.5)
cx.set_yticks([]); cx.set_xlabel('time after a current step (s)')
for v,l,yy in [(1e-3,'1 ms sampling',0.5),(3600,'1 h',6.85)]:
    cx.axvline(v,color=INK,lw=0.5,ls=':'); cx.text(v*1.1,yy,l,fontsize=6,va='top')
cx.set_title('(c) time scales carried by the MT-TDFN',loc='left',fontweight='bold',fontsize=8)
for s in ['top','right','left']: cx.spines[s].set_visible(False)
plt.savefig(OUT+'fig_model.pdf'); plt.savefig(OUT+'fig_model.png',dpi=150); print('ok')
