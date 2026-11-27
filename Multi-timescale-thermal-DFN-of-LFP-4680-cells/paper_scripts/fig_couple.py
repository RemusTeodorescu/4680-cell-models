"""How the equations of Table 4 are coupled (E1-E11)."""
import os, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Rectangle
OUT = '/home/claude/p11/tex/figures/'
C = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#7a5cd6']; INK = '#2b2b2b'; MUTE = '#8a8a85'
plt.rcParams.update({'font.size': 7.5, 'pdf.fonttype': 42})
fig = plt.figure(figsize=(7.2, 5.1)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 71.5); ax.axis('off')
B = {}
EXT = '#c0397a'; BASE = '#ececea'
# shaded region: the thermal DFN of [3]
ax.add_patch(Polygon([(0.3, 0.3), (99.7, 0.3), (99.7, 41.3), (74.3, 41.3), (74.3, 63.6), (0.3, 63.6)], closed=True,
                     fc=BASE, ec='none', zorder=0))
ax.add_patch(Rectangle((2, 67.6), 3.2, 2.6, fc=BASE, ec=MUTE, lw=0.4))
ax.text(6.2, 68.9, 'thermal DFN [%s]'%os.environ.get('REFN','3'), va='center', fontsize=6.8, color=INK)
ax.add_patch(Rectangle((44, 67.6), 3.2, 2.6, fc='white', ec=EXT, lw=1.1))
ax.text(48.2, 68.9, 'added in the MT-TDFN (box, and bold terms)', va='center', fontsize=6.8, color=EXT, fontweight='bold')
ax.text(80.5, 68.9, '† values re-identified (Table %s)'%os.environ.get('TABN','7'), va='center', fontsize=6.8, color=EXT, fontweight='bold')
def box(key, x, y, w, h, title, sub, col):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4', fc='white', ec=col, lw=1.1))
    nt = title.count('\n') + 1
    ax.text(x + w / 2, y + h - 1.2, title, ha='center', va='top', fontsize=7.6 if col == EXT else 7.0, fontweight='bold', color=col, linespacing=1.1)
    y0 = y + h - 1.6 - 2.6 * nt - 0.5
    if isinstance(sub, str): sub = [(l, INK) for l in sub.split('\n')]
    for i, (l, c) in enumerate(sub):
        ax.text(x + w / 2, y0 - 1.95 * i, l, ha='center', va='top', fontsize=6.4 if c == EXT else 6.2, color=c, fontweight='bold' if c == EXT else 'normal')
    B[key] = (x, y, w, h)
def side(key, s, f=0.5):
    x, y, w, h = B[key]
    return {'l': (x - 0.4, y + f * h), 'r': (x + w + 0.4, y + f * h), 't': (x + f * w, y + h + 0.4), 'b': (x + f * w, y - 0.4)}[s]
def arr(p, q, lab='', col=INK, rad=0.0, lx=0, ly=0, fs=6.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle='-|>', mutation_scale=7, lw=0.8, color=col, connectionstyle=f'arc3,rad={rad}'))
    if lab: ax.text((p[0] + q[0]) / 2 + lx, (p[1] + q[1]) / 2 + ly, lab, fontsize=fs, color=col, ha='center', va='center',
                    bbox=dict(fc='white', ec='none', pad=0.3))
box('I', 2, 46, 18, 13, 'Applied current\n$I(t)$', 'boundary condition\nat the Al foil', MUTE)
box('E2', 26, 46, 20, 13, '(E2) Solid electrode:\ncurrent and Li storage', 'unknowns $\\phi_s$, $\\bar c_s$\ncharge and Li balance', INK)
box('E11', 52, 46, 18, 13, '(E11) Terminal\ncell voltage', 'output $V$:\n$\\phi_s$ at the foils, $IR_s$', INK)
box('E78', 77, 46, 21, 13, '+ (E7, E8) Memory: particle\npopulations and shell', [('populations $m_k$ (mean $r_\\theta$)', EXT), ('shell $e_j$, $Z$ (local $r_\\theta$)', EXT)], EXT)
box('E1', 2, 25, 18, 13, '(E1) Electrolyte:\nion transport', 'unknowns $c_e$, $\\phi_e$\nLi$^+$ and charge balance', C[1])
box('E4', 26, 25, 20, 13, '(E4) Electrode–electrolyte\ninterface: reaction, DL', [('$j^{Li}$: Butler–Volmer', INK), ('fixed $i_0(c^*)$; $j_{dl}$; film $v_f$ (cathode)', EXT)], C[0])
box('E3', 52, 25, 18, 13, '(E3) Particle:\nsolid-state diffusion', 'unknowns $c_{se}$, $\\bar q$\nquartic profile', C[0])
box('E56', 77, 25, 21, 13, '(E5, E6) Equilibrium\nelectrode potentials', [('anode $U_-(\\theta_-)$; cathode $U_{eq}$', INK), ('$+\\sum a_kb\\,m_k-\\eta_{sh}$', EXT)], C[2])
box('E9', 26, 3, 20, 13, '(E9) Heat\ngeneration', '$q$: reaction, reversible\nand ohmic heat', C[3])
box('E10', 52, 3, 18, 13, '(E10) Two-node thermal:\nroll and can', 'unknowns $T_r$, $T_c$\n$hA$ to ambient', C[5])
arr(side('I', 'r'), side('E2', 'l'), '$I$', MUTE, ly=1.4)
arr(side('E2', 'r'), side('E11', 'l'), '$\\phi_s$', INK, ly=1.4)
arr(side('I', 't', 0.6), side('E11', 't', 0.5), '$I$', MUTE, rad=-0.18, ly=4.5)
arr(side('E2', 'b', 0.3), side('E4', 't', 0.3), '$\\phi_s$', INK, lx=-2.5)
arr(side('E4', 't', 0.7), side('E2', 'b', 0.7), '$j^{Li}$, $j_{dl}$', C[0], lx=5)
arr(side('E1', 'r', 0.7), side('E4', 'l', 0.7), '$c_e$, $\\phi_e$', C[1], ly=1.5)
arr(side('E4', 'l', 0.3), side('E1', 'r', 0.3), '$j^{Li}$, $j_{dl}$', C[0], ly=-1.6)
arr(side('E4', 'r', 0.7), side('E3', 'l', 0.7), '$N$', C[0], ly=1.5)
arr(side('E2', 'b', 0.95), side('E3', 't', 0.2), '$\\bar c_s$', INK, lx=2)
arr(side('E3', 'r', 0.7), side('E56', 'l', 0.7), '$\\theta$', C[0], ly=1.5)
arr(side('E56', 'b', 0.3), side('E4', 'b', 0.8), '$U$', C[2], rad=-0.25, ly=-4.5)
arr(side('E2', 't', 0.85), side('E78', 't', 0.4), '$r_\\theta$, $\\bar\\theta$', EXT, rad=-0.3, ly=3.5)
arr(side('E78', 'b', 0.5), side('E56', 't', 0.5), '$m_k$, $\\eta_{sh}$', EXT, lx=5)
arr(side('E4', 'b', 0.4), side('E9', 't', 0.4), '$j^{Li}$, $\\eta$', C[0], lx=-3.5)
arr(side('E1', 'b', 0.5), side('E9', 'l', 0.6), 'ohmic', C[1], rad=0.2, lx=-3)
arr(side('E56', 'b', 0.85), side('E9', 't', 0.9), '$U_{eq}(\\bar\\theta)$, $\\partial U/\\partial T$', C[2], rad=-0.08, lx=12, ly=-0.5)
arr(side('E9', 'r', 0.5), side('E10', 'l', 0.5), '$q$', C[3], ly=1.4)
arr(side('E10', 'r', 0.5), (77, 9.5), '', C[5])
ax.text(78, 9.5, 'Arrhenius in $T_r$: all\ntransport and kinetic\ncoefficients (E1–E4)', ha='left', va='center', fontsize=6.2, color=C[5])
def step(n, x, y):
    ax.text(x, y, str(n), ha='center', va='center', fontsize=5.6, fontweight='bold', color='white',
            bbox=dict(boxstyle='circle,pad=0.18', fc=INK, ec='none'))
for n, x, y in [(1, 23, 50.6), (1, 29.5, 63.6), (2, 29.3, 39.6), (2, 23, 37.6), (3, 44.6, 39.6), (3, 23, 25.3),
                (4, 49, 32.2), (4, 49.6, 40.4), (5, 73.5, 32.2), (5, 58.8, 20.8), (6, 60.0, 63.6), (6, 84.6, 42.2),
                (7, 49, 50.6), (8, 31.0, 18.6), (8, 9.3, 18.0), (8, 92.0, 20.6), (9, 49, 7.4), (9, 73.5, 7.4)]:
    step(n, x, y)
def tag(key, t):
    x, y, w, h = B[key]
    ax.text(x + w - 0.6, y + 0.15, '† ' + t, ha='right', va='bottom', fontsize=5.8, color=EXT, fontweight='bold')
for k_, t_ in [('E3', '$D_s$ (cathode)'), ('E4', '$k_\\pm$'), ('E56', '$U_{eq}$, tail'), ('E10', '$hA$'), ('E11', '$R_s$')]:
    tag(k_, t_)
_sfx=os.environ.get('SFX',''); plt.savefig(OUT + 'fig_couple'+_sfx+'.pdf'); plt.savefig(OUT + 'fig_couple'+_sfx+'.png', dpi=150); print('ok')
