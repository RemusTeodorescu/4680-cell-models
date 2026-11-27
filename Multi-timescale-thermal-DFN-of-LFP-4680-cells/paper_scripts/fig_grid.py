"""Discretisation of the MT-TDFN: the wound roll and the two thermal nodes (a), the finite-volume grid of one repeating unit (b)."""
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle, Wedge, FancyArrowPatch
OUT = '/home/claude/p11/tex/figures/'
C = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#7a5cd6']; INK = '#2b2b2b'; MUTE = '#8a8a85'
plt.rcParams.update({'font.size': 7.5, 'pdf.fonttype': 42, 'axes.edgecolor': MUTE})
fig = plt.figure(figsize=(7.2, 3.9))
# (a) cross-section
ax = fig.add_axes([0.03, 0.04, 0.34, 0.86]); ax.set_aspect('equal'); ax.axis('off')
r0, r1, rb, rc = 3.16, 22.73, 22.73 + 0.3, 23.15
ax.add_patch(Circle((0, 0), rc, fc='#d9dadc', ec=INK, lw=0.8))
ax.add_patch(Circle((0, 0), rc - 0.42, fc='white', ec=MUTE, lw=0.4))
th = np.linspace(0, 2 * np.pi * 12, 4000); rr = r0 + (r1 - r0) * th / th[-1]
ax.plot(rr * np.cos(th), rr * np.sin(th), color=C[0], lw=0.35)
ax.add_patch(Circle((0, 0), r0, fc='#f3f3f1', ec=MUTE, lw=0.5))
ax.text(0, 0, 'mandrel', ha='center', va='center', fontsize=6)
ax.add_patch(Rectangle((r1 * 0.62, -1.2), 5.5, 2.4, fc='none', ec=C[1], lw=1.0))
ax.text(r1 * 0.62 + 2.7, -4.0, 'unit (b)', color=C[1], ha='center', fontsize=6.5, bbox=dict(fc='white', ec='none', pad=0.5))
ax.text(-9, -10, 'roll node $T_r$\n$C_r$ = 247 J/K', ha='center', fontsize=6.5, color=INK, bbox=dict(fc='white', ec=MUTE, lw=0.4, pad=1.5))
ax.text(0, -rc - 4.2, 'can node $T_c$, $C_c$ = 30 J/K; $hA$ to ambient', ha='center', fontsize=6.5)
ax.annotate('', xy=(0, -rc), xytext=(0, -rc - 2.7), arrowprops=dict(arrowstyle='-', lw=0.6, color=INK))
for rad, lab, ang in [(r0, f'{r0:.2f} mm', 120), (r1, f'roll {r1:.2f} mm', 150), (rc, f'can {rc:.2f} mm', 35)]:
    a = np.deg2rad(ang); ax.annotate(lab, xy=(rad * np.cos(a), rad * np.sin(a)), xytext=(rad * np.cos(a) * 1.0 + (6 if ang < 90 else -10), rad * np.sin(a) + 6),
                                     fontsize=6, arrowprops=dict(arrowstyle='->', lw=0.5, color=INK))
ax.set_xlim(-31, 31); ax.set_ylim(-31, 31)
ax.text(-31, 33, '(a) roll section, thermal nodes', fontweight='bold', fontsize=8, va='top')
# (b) grid of the repeating unit
bx = fig.add_axes([0.39, 0.06, 0.6, 0.84]); bx.axis('off')
layers = [('Cu', 5.0, 1, '#c98b4a'), ('anode', 54.5, 6, '#e9e9e6'), ('separator', 13.73, 3, '#f6f3e9'), ('cathode', 70.0, 6, '#eef3fb'), ('Al', 5.0, 1, '#b8bcc2')]
x = 0.0; faces = [0.0]; centres = []; kinds = []
for name, L, n, col in layers:
    bx.add_patch(Rectangle((x, 0), L, 10, fc=col, ec=INK, lw=0.6))
    bx.text(x + L / 2, 10.6, name, ha='center', fontsize=6.8)
    for i in range(n):
        xc = x + (i + 0.5) * L / n; centres.append(xc); kinds.append(name)
        if i > 0: bx.plot([x + i * L / n] * 2, [0, 10], color=MUTE, lw=0.5, ls=':')
    x += L; faces.append(x)
xt = x
rows = [('$c_e$, $\\phi_e$', ('anode', 'separator', 'cathode'), C[1]), ('$\\phi_s$', ('Cu', 'anode', 'cathode', 'Al'), INK),
        ('$\\bar c_s$, $c_{se}$, $\\bar q$', ('anode', 'cathode'), C[0]), ('$T$', ('Cu', 'anode', 'separator', 'cathode', 'Al'), C[3]),
        ('$m_1\\ldots m_{10}$', ('cathode',), C[2]), ('$e_1$, $e_2$, $e_3$, $Z$, $v_f$', ('cathode',), C[4])]
for j, (lab, where, col) in enumerate(rows):
    y = 8.8 - j * 1.45
    bx.text(-3, y, lab, ha='right', va='center', fontsize=6.6)
    for xc, k in zip(centres, kinds):
        if k in where: bx.plot([xc], [y], 'o', ms=5.5, color=col, mec='white', mew=0.4)
# widths
x = 0
for name, L, n, col in layers:
    bx.annotate('', xy=(x, -0.9), xytext=(x + L, -0.9), arrowprops=dict(arrowstyle='<->', lw=0.5, color=INK))
    bx.text(x + L / 2, -2.4, f'{L:g} µm' if name not in ('Cu', 'Al') else f'{L:g}', ha='center', fontsize=6)
    if n > 1: bx.text(x + L / 2, -3.7, f'{n} × {L / n:.1f}', ha='center', fontsize=6, color=MUTE)
    x += L
bx.text(xt / 2, -5.3, 'x: centreline of Cu foil → centreline of Al foil, 148 µm, 17 control volumes', ha='center', fontsize=6.5)
bx.set_xlim(-26, xt + 2); bx.set_ylim(-6, 12.5)
bx.text(-26, 12.5, '(b) finite-volume grid of one repeating unit, and its unknowns', fontweight='bold', fontsize=8, va='top')
plt.savefig(OUT + 'fig_grid.pdf'); plt.savefig(OUT + 'fig_grid.png', dpi=150); print('ok')
