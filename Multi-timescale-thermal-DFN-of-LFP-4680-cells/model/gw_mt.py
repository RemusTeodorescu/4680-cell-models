"""MT-TDFN: the thermal DFN of paper 1 with (i) a double-layer capacitance in the
interfacial charge balance and (ii) an ensemble of cathode particle classes.

Built on gw2d.GuWang2D with particle_closure="quartic"; nothing in gw2d changes.
  p.Cdl_pos, p.Cdl_neg : double-layer capacitance, F/cm^2 of interfacial area
  p.ens_N, p.ens_sigma : number of cathode classes and log-normal width (ln r);
                         radii r_k = r_S exp(sigma x_k + sigma^2/2) with x_k, w_k the
                         Gauss-Hermite nodes/weights (volume fractions), so the
                         Sauter-mean radius -- the total interfacial area, hence the
                         kinetics and the double layer -- equals the single-particle
                         value r_S.  N = 1 (or sigma = 0) is the paper-1 model.
Class 0 lives in the parent's cs/cse/qs unknowns; classes 1..N-1 in cs1.., cse1.., qs1..
(cathode control volumes only).  Each class has its own surface stoichiometry, OCP
(including the end-of-lithiation drop) and Butler-Volmer current; all share
phi_s, phi_e, c_e and T of the control volume.
"""
import numpy as np
from gw2d import GuWang2D, CATHODE, ANODE, F_FARADAY, divergence, face_conductance_x, face_conductance_y, face_quad

def gh_classes(N, sigma):
    if N == 1 or sigma == 0.0:
        return np.zeros(1), np.ones(1)
    x, w = np.polynomial.hermite_e.hermegauss(N)
    return x, w / w.sum()

class MTTDFN(GuWang2D):
    def __init__(self, params, nx_per_layer=(1, 20, 8, 20, 1), ny=1):
        p = params
        assert p.particle_closure == "quartic"
        self.N = int(getattr(p, 'ens_N', 1)); self.sig = float(getattr(p, 'ens_sigma', 0.0))
        if self.sig == 0.0: self.N = 1
        self.ens_vars = [(f"cs{k}", f"cse{k}", f"qs{k}") for k in range(1, self.N)]
        self.hyst = float(getattr(p, 'hyst_kappa', 0.0)) > 0.0
        self.shell = float(getattr(p, 'sh_Rinf', 0.0)) > 0.0
        self.rr = self.shell and float(getattr(params, "rr_tau", 0.0)) > 0.0
        self._ES = None
        self._H = None
        # Teodorescu-Wenzel branch-population element: K populations, common switching rate kappa,
        # relaxation times tau_k, amplitudes a_k (V); populations with tau_k >= tw_split scale with h(theta)/tw_href
        self.tw = float(getattr(p, 'tw_kappa', 0.0)) > 0.0
        self.tw_vars = tuple(f"tw{k}" for k in range(len(getattr(p, 'tw_tau', ())))) if self.tw else ()
        self._TW = None
        # interface fractions: each electrode surface split into if_N fractions with rate constants spread
        # log-normally (if_sig_*), each with its own interfacial voltage v_j, double layer, and a contact
        # resistance if_rho_* (Ohm cm2) to the solid matrix
        self.ifN = int(getattr(p, 'if_N', 1))
        self.if_vars = tuple(f"vf{j}" for j in range(self.ifN)) if self.ifN > 1 else ()
        self._ifbv = None
        # surface film (option 2): resistance film_R_* (Ohm cm2) parallel to capacitance film_C_* (F cm-2) in series
        # with the double layer and the reaction at the particle surface; state v_film
        self.film = (float(getattr(p, 'film_R_pos', 0.0)) > 0.0) or (float(getattr(p, 'film_R_neg', 0.0)) > 0.0)
        self.film_vars = ("vfm",) if self.film else ()
        super().__init__(params, nx_per_layer, ny)

    def _build_dofs(self):
        extra = tuple(v for tr in self.ens_vars for v in tr) + (("hy",) if self.hyst else ()) + (("zs", "es") if self.shell else ()) + (("er0", "er1", "er2") if self.rr else ()) + self.tw_vars
        self.VARS = GuWang2D.VARS + ("qs",) + extra + self.if_vars + self.film_vars
        m = self.m
        mc = m.region == CATHODE
        super_masks = {"ce": m.mask_e, "cs": m.mask_p, "cse": m.mask_p, "phie": m.mask_e,
                       "phis": m.mask_s, "T": np.ones(m.nx, dtype=bool), "qs": m.mask_p}
        for v in extra: super_masks[v] = mc
        for v in self.if_vars: super_masks[v] = m.mask_p
        for v in self.film_vars: super_masks[v] = m.mask_p if float(getattr(self.p, 'film_R_neg', 0.0)) > 0.0 else mc
        ny, nx = m.ny, m.nx
        self.masks = super_masks; self.idx = {}; n = 0
        for v in self.VARS:
            I = -np.ones((ny, nx), dtype=int)
            if not (v == "T" and self.p.isothermal):
                cols = np.where(self.masks[v])[0]
                I[:, cols] = np.arange(n, n + cols.size * ny).reshape(ny, cols.size); n += cols.size * ny
            self.idx[v] = I
        self.ndof = n

    def _build_static(self):
        super()._build_static()
        p = self.p
        cs_s = self.scale["cs"]
        for tr in self.ens_vars:
            for v in tr: self.scale[v] = cs_s
        for v in self.tw_vars: self.scale[v] = 1.0
        self.scale["hy"] = 1.0; self.scale["zs"] = 0.01; self.scale["es"] = 0.01; self.scale["er0"] = self.scale["er1"] = self.scale["er2"] = 0.01
        self.is_cath = np.tile(self.m.region == CATHODE, (self.m.ny, 1))
        x, w = gh_classes(self.N, self.sig)
        rS = self.r_s.copy()
        self.ens_w = w
        self.ens_r = [np.where(self.is_cath, rS * np.exp(self.sig * xk + 0.5 * self.sig ** 2), rS) for xk in x]
        self.ens_a = [np.where(self.is_cath, 3.0 * self.eps_s * wk / self.ens_r[k], self.a_s) for k, wk in enumerate(w)]
        self.ens_eps = [np.where(self.is_cath, self.eps_s * wk, self.eps_s) for wk in w]
        self.a_tot = sum(self.ens_a[k] * np.where(self.is_cath, 1.0, 1.0 if k == 0 else 0.0) for k in range(self.N))
        Cp, Cn = float(getattr(p, 'Cdl_pos', 0.0)), float(getattr(p, 'Cdl_neg', 0.0))
        self.Cdl = np.where(self.is_cath, Cp, np.where(self.is_anode, Cn, 0.0)) * self.mask_p2
        if self.ifN > 1:
            xg, wg = np.polynomial.hermite_e.hermegauss(self.ifN); wg = wg / wg.sum()
            sg = np.where(self.is_cath, float(getattr(p, 'if_sig_pos', 0.0)), float(getattr(p, 'if_sig_neg', 0.0)))
            self.if_w = wg
            self.if_kf = [np.exp(sg * xj - 0.5 * sg * sg) for xj in xg]
            self.if_rho = np.where(self.is_cath, float(getattr(p, 'if_rho_pos', 1.0)), float(getattr(p, 'if_rho_neg', 1.0)))
            for v in self.if_vars: self.scale[v] = 1.0
        if self.film:
            self.film_R = np.where(self.is_cath, float(getattr(p, 'film_R_pos', 0.0)), np.where(self.is_anode, float(getattr(p, 'film_R_neg', 0.0)), 0.0))
            self.film_C = np.where(self.is_cath, float(getattr(p, 'film_C_pos', 0.0)), np.where(self.is_anode, float(getattr(p, 'film_C_neg', 0.0)), 0.0))
            self.film_on = (self.film_R > 0.0) & self.mask_p2
            self.scale["vfm"] = 0.01

    def pack(self, d):
        d = dict(d)
        for (a, b, c) in self.ens_vars:
            d.setdefault(a, d["cs"]); d.setdefault(b, d["cse"]); d.setdefault(c, d["qs"] * 0.0)
        if self.hyst: d.setdefault("hy", d["qs"] * 0.0 + float(getattr(self.p, 'hyst_H0', 0.0)))
        for k, v in enumerate(self.tw_vars): d.setdefault(v, d["qs"] * 0.0 + float(self.p.tw_m0[k]))
        for v in self.if_vars: d.setdefault(v, d["phis"] - d["phie"])
        for v in self.film_vars: d.setdefault(v, d["phis"] * 0.0)
        if self.shell:
            d.setdefault("zs", d["qs"] * 0.0 + float(getattr(self.p, 'sh_Z0', 0.0))); d.setdefault("es", d["qs"] * 0.0 + float(getattr(self.p, 'sh_E0', 0.0)))
            if self.rr:
                for k in ("er0", "er1", "er2"): d.setdefault(k, d["qs"] * 0.0)
        return super().pack(d)

    def initial_state(self):
        u = super().initial_state()
        s = self.unpack(u)
        for (a, b, c) in self.ens_vars:
            s[a] = s["cs"].copy(); s[b] = s["cse"].copy(); s[c] = np.zeros_like(s["cs"])
        if self.hyst: s["hy"] = np.full_like(s["cs"], float(getattr(self.p, 'hyst_H0', 0.0)))
        for k, v in enumerate(self.tw_vars): s[v] = np.full_like(s["cs"], float(self.p.tw_m0[k]))
        for v in self.if_vars: s[v] = s["phis"] - s["phie"]
        for v in self.film_vars: s[v] = np.zeros_like(s["phis"])
        if self.shell:
            s["zs"] = np.full_like(s["cs"], float(getattr(self.p, 'sh_Z0', 0.0))); s["es"] = np.full_like(s["cs"], float(getattr(self.p, 'sh_E0', 0.0)))
            if self.rr:
                for k in ("er0", "er1", "er2"): s[k] = np.zeros_like(s["cs"])
        return self.pack(s)

    def unpack(self, u):
        m, p = self.m, self.p
        out = {}
        defaults = {"ce": p.ce0, "phie": 0.0, "phis": 0.0, "T": p.T0}
        for v in self.VARS:
            I = self.idx[v]
            A = np.full((m.ny, m.nx), defaults.get(v, 1.0 if v.startswith("cs") else 0.0), dtype=float)
            sel = I >= 0
            if sel.any(): A[sel] = u[I[sel]] * self.scale[v]
            out[v] = A
        return out

    def _scales(self, dt):
        sc = super()._scales(dt)
        for (a, b, c) in self.ens_vars:
            sc[a] = sc["cs"]; sc[b] = sc["cse"]; sc[c] = sc["qs"]
        for v in self.tw_vars: sc[v] = self._Vref / dt
        for v in self.if_vars: sc[v] = self._Vref
        for v in self.film_vars: sc[v] = self._Vref
        sc["hy"] = self._Vref / dt; sc["zs"] = 0.01 * self._Vref / dt; sc["es"] = 0.01 * self._Vref / dt; sc["er0"] = sc["er1"] = sc["er2"] = 0.01 * self._Vref / dt
        return sc

    def build_sparsity(self):
        if getattr(self, '_S', None) is not None:
            return self._S, self._groups
        S, groups = super().build_sparsity()
        if self.tw and getattr(self.p, 'tw_global', False):
            from gw2d import group_columns
            rows = np.concatenate([self.idx[v][self.idx[v] >= 0] for v in self.tw_vars])
            I = self.idx["cs"]; cols = I[self.is_cath & (I >= 0)]
            for (a, b, c) in self.ens_vars:
                Ia = self.idx[a]; cols = np.concatenate([cols, Ia[self.is_cath & (Ia >= 0)]])
            R, C = np.meshgrid(rows, cols, indexing='ij')
            S2 = S.tolil(); S2[R.ravel(), C.ravel()] = 1
            S = S2.tocsr(); S.data[:] = 1
            self._S, self._groups = S, group_columns(S)
        return self._S, self._groups

    def _limit_step(self, u, du):
        lam = super()._limit_step(u, du)
        for (a, b, c) in self.ens_vars:
            for v in (a, b):
                I = self.idx[v]; sel = I >= 0
                x, d = u[I[sel]], du[I[sel]]
                bad = d < -self.DC_FRAC * np.abs(x)
                if np.any(bad): lam = min(lam, float(np.min(-self.DC_FRAC * np.abs(x[bad]) / d[bad])))
                head = 0.999 * self.cs_max[sel] / self.scale[v] - x
                lim = (d > 0.0) & (head > 0.0)
                if np.any(lim): lam = min(lam, float(np.min(0.8 * head[lim] / d[lim])))
        return max(lam, 1e-4)

    def _reaction(self, ce, cse, phie, phis, T, kr):
        if (not self.hyst or self._H is None) and (not self.shell or self._ES is None) and (not self.tw or self._TW is None):
            return super()._reaction(ce, cse, phie, phis, T, kr)
        p = self.p
        f0 = p.ocp_pos
        H = self._H if self.hyst else 0.0; hfn = p.hyst_h_fn if self.hyst else (lambda th: 0.0)
        ES = self._ES if (self.shell and self._ES is not None) else 0.0
        TWs = self._TW if (self.tw and self._TW is not None) else None
        def Upos(theta, f0=f0):
            u = f0(theta) + hfn(theta) * H - ES
            if TWs is not None:
                if getattr(p, 'tw_beta', None) is not None:
                    dth = np.asarray(theta) - 0.5
                    for k, mk in enumerate(TWs):
                        if getattr(p, 'tw_lith', False):
                            # the lithiation branch (m < 0) grows toward the end of lithiation: b = 1 + beta (theta - 1/2)
                            mneg = 0.5 * (mk - np.sqrt(mk * mk + 1e-8))
                            fl = p.tw_beta * dth
                            if getattr(p, 'tw_gamma', 0.0) > 0.0:
                                # steep growth of the lithiation branch as the lithium-poor phase is exhausted
                                xe = np.clip((np.asarray(theta) - p.tw_the) / (1.0 - p.tw_the), 0.0, None)
                                fl = fl + p.tw_gamma * xe * xe
                            u = u + p.tw_a[k] * (mk + fl * mneg)
                        else:
                            u = u + p.tw_a[k] * (1.0 + p.tw_beta * dth) * mk
                else:
                    hr = p.tw_hfn(theta) / p.tw_href
                    for k, mk in enumerate(TWs):
                        ak = p.tw_a[k] * (hr if p.tw_tau[k] >= p.tw_split else 1.0)
                        u = u + ak * mk
            return u
        p.ocp_pos = Upos
        try:
            return super()._reaction(ce, cse, phie, phis, T, kr)
        finally:
            p.ocp_pos = f0

    # ---- ensemble reaction ---------------------------------------------------
    def _classes(self, s):
        cls = [(s["cs"], s["cse"], s["qs"])]
        for (a, b, c) in self.ens_vars: cls.append((s[a], s[b], s[c]))
        return cls

    def _ens(self, s, ce, phie, phis, T, kr):
        """per-class i_n, U, and the total transfer current and reaction heat"""
        out = []; jLi = np.zeros_like(ce); qr = np.zeros_like(ce)
        phis_r = phis - np.where(self.film_on, s["vfm"], 0.0) if self.film else phis
        for k, (cs, cse, qs) in enumerate(self._classes(s)):
            i_n, _, U, eta = self._reaction(ce, cse, phie, phis_r, T, kr)
            if k == 0 and self.ifN > 1:
                bv = [self._reaction(ce, cse, phie, phie + s[v], T, kr * kf)[0] for v, kf in zip(self.if_vars, self.if_kf)]
                self._ifbv = bv
                i_n = sum(w * b for w, b in zip(self.if_w, bv))
            if k > 0: i_n = np.where(self.is_cath, i_n, 0.0)
            ak = self.ens_a[k] if k == 0 else np.where(self.is_cath, self.ens_a[k], 0.0)
            jk = ak * i_n
            jLi = jLi + jk
            qr = qr + jk * (phis - phie - self._U_heat(cs, U, T) + T * self._dUdT_heat(cs, cse))
            out.append((i_n, U, eta))
        return out, jLi, qr

    def residual(self, u, u_old, dt):
        m, p = self.m, self.p
        s = self.unpack(u); so = self.unpack(u_old)
        ce, phie, phis = s["ce"], s["phie"], s["phis"]
        T = np.full_like(s["T"], p.T0) if p.isothermal else s["T"]
        V = m.V
        De_eff, kap_eff, kapD_mag, Ds, kr = self._properties(ce, T)
        if self.hyst: self._H = np.where(self.is_cath, s["hy"], 0.0)
        if self.tw: self._TW = [np.where(self.is_cath, s[v], 0.0) for v in self.tw_vars]
        if self.shell: self._ES = np.where(self.is_cath, s["es"] + ((s["er0"] + s["er1"] + s["er2"]) if self.rr else 0.0), 0.0)
        cls_out, jLi, q_rxn = self._ens(s, ce, phie, phis, T, kr)
        sgn = 1.0 if p.paper_literal_signs_13_14 else -1.0
        Gxc, Gyc = face_conductance_x(De_eff, m), face_conductance_y(De_eff, m)
        Gxe, Gye = face_conductance_x(kap_eff, m), face_conductance_y(kap_eff, m)
        GxD = -face_conductance_x(kapD_mag, m); GyD = -face_conductance_y(kapD_mag, m)
        lnce = np.log(np.clip(ce, 1e-12, None))
        R = {}
        R["ce"] = (self.eps_e * V * (ce - so["ce"]) / dt - divergence(ce, Gxc, Gyc)
                   - (1.0 - p.t_plus) / F_FARADAY * jLi * V)
        names = [("cs", "cse", "qs")] + self.ens_vars
        for k, ((cs, cse, qs), (i_n, U, eta)) in enumerate(zip(self._classes(s), cls_out)):
            a, b, c = names[k]
            rk = self.ens_r[k]; ek = self.ens_eps[k]
            ak = self.ens_a[k]
            N = -sgn * i_n / F_FARADAY
            R[a] = ek * V * (cs - so[a]) / dt - sgn * ak * i_n * V / F_FARADAY
            Dk = Ds
            if getattr(p, 'dth_lam', 0.0) > 0.0:
                # cathode diffusivity falling toward full lithiation: D = D0 exp(-lam * (theta_mean - theta_a)_+ / (1 - theta_a))
                xa = cs / self.cs_max - p.dth_a
                spx = 0.5 * (xa + np.sqrt(xa * xa + 1e-6))
                Dk = np.where(self.is_cath, Ds * np.exp(-p.dth_lam * spx / (1.0 - p.dth_a)), Ds)
            R[b] = (Dk * (35.0 * (cse - cs) - 8.0 * qs) / rk + N) / 7.0
            R[c] = V * (qs - so[c]) / dt + V * (30.0 * Dk * qs / rk ** 2 + 22.5 * N / rk)
        if self.shell or self.hyst:
            th = sum(w * c[0] for w, c in zip(self.ens_w, self._classes(s))) / self.cs_max
            tho = sum(w * c for w, c in zip(self.ens_w, [so["cs"]] + [so[a] for (a, b, c) in self.ens_vars])) / self.cs_max
            r = (th - tho) / dt
        if self.shell:
            # resistive-reactant shell: Z = leaky charge passed in one direction (stoichiometry), shell resistance grows with |Z|
            # and saturates at R_inf (V at 1C); eta_shell relaxes to R(Z)*rate/rate_1C with time constant tau_sh
            zc = p.sh_Zc; Rinf = p.sh_Rinf; r1 = p.sh_r1C
            Rz = Rinf * (1.0 - np.exp(-np.sqrt(s["zs"] ** 2 + 1e-12) / zc))
            Rrr = float(getattr(p, 'sh_Rrr', 0.0))
            if Rrr > 0.0 and not self.rr:
                Rz = Rz + Rrr * np.clip(th / 0.9, 0.0, 2.0) ** float(getattr(p, 'sh_m', 6.0))
            if float(getattr(p, 'sh_dir', 0.0)) > 0.0:
                # the shell resists only current in the direction that built it (r and Z of the same sign); a reversal
                # transforms at the other interface and sees no shell. Smoothed over |r Z| ~ 1e-9 1/s.
                Rz = Rz * 0.5 * (1.0 + np.tanh(r * s["zs"] / 1e-9))
            q = float(getattr(p, 'sh_q', 1.0))
            if q == 1.0:
                ess = Rz * r / r1
            else:
                # sublinear in rate: |r/r1|^q with the sign of r (smoothed at r = 0)
                ar = np.sqrt(r * r + (1e-3 * r1) ** 2)
                ess = Rz * (r / ar) * (ar / r1) ** q
            if self.rr:
                # resistive reactant (Thorat et al. 2011; Safari & Delacourt 2011): the lithiated phase is resistive, so the
                # particle resistance grows with the lithiated fraction (normalised at theta = 0.9); own relaxation time
                thn = float(getattr(p, 'sh_thn', 0.9))
                rp = 0.5 * (r + np.sqrt(r * r + 1e-18))      # lithiation only: the resistive phase forms on discharge
                err_ss = Rrr * np.clip(th / thn, 0.0, 2.0) ** float(getattr(p, 'sh_m', 6.0)) * (rp / r1) ** float(getattr(p, 'sh_p', 1.0))
                zc_rr = float(getattr(p, 'rr_Zc', 0.0))
                if zc_rr > 0.0:
                    # the shell forms only under sustained lithiation: scaled by the recent lithiation charge Z (leaky, tau_Z)
                    zp = 0.5 * (s["zs"] + np.sqrt(s["zs"] * s["zs"] + 1e-12))
                    err_ss = err_ss * (1.0 - np.exp(-zp / zc_rr))
                # relaxation times spread over two decades (tau/10, tau, 10 tau), equal weights: the particles of the
                # electrode do not share one time constant
                _fs = float(getattr(p, "rr_spread", 10.0))
                for k, f in zip(("er0", "er1", "er2"), (1.0 / _fs, 1.0, _fs)):
                    R[k] = V * ((s[k] - so[k]) / dt - (err_ss / 3.0 - s[k]) / (p.rr_tau * f))
            R["zs"] = V * ((s["zs"] - so["zs"]) / dt - r + s["zs"] / p.sh_tauZ)
            taud = float(getattr(p, 'sh_taud', 0.0))
            if taud > 0.0:
                # the stored part of the shell polarisation decays more slowly than it builds: tau_sh while |target| > |es|,
                # tau_d when the target falls below it (rest, or a lower current); smooth switch over 1 mV
                sw = 0.5 * (1.0 + np.tanh((s["es"] ** 2 - ess ** 2) / 1e-6))
                if float(getattr(p, 'sh_drest', 0.0)) > 0.0:
                    # slow decay only at rest (cell current below 2 % of 1C); under any current the shell follows tau_sh
                    arr = abs(float(p.C_rate))
                    sw = sw * 0.5 * (1.0 - np.tanh((arr - 0.02) / 0.005))
                tau = p.sh_tau * (1.0 - sw) + taud * sw
            else:
                tau = p.sh_tau
            R["es"] = V * ((s["es"] - so["es"]) / dt - (ess - s["es"]) / tau)
        if self.tw:
            # branch populations: dm_k/dt = kappa*|r|*(-sgn r - m_k) - m_k/tau_k, r = d(theta_mean)/dt of the cathode CV
            th = sum(w * c[0] for w, c in zip(self.ens_w, self._classes(s))) / self.cs_max
            tho = sum(w * c for w, c in zip(self.ens_w, [so["cs"]] + [so[a] for (a, b, c) in self.ens_vars])) / self.cs_max
            r = (th - tho) / dt
            if getattr(p, 'tw_global', False):
                # electrode-level populations: driven by the mean lithiation rate of the whole cathode
                wv = np.where(self.is_cath, V, 0.0)
                r = np.full_like(r, float((r * wv).sum() / wv.sum()))
            ar = np.sqrt(r * r + 1e-18)
            for k, v in enumerate(self.tw_vars):
                kc = float(getattr(p, 'tw_kappa_c', 0.0))
                if kc > 0.0:
                    # direction-dependent switching: tw_kappa under lithiation (r > 0), tw_kappa_c under delithiation
                    wl = 0.5 * (1.0 + np.tanh(r / 1e-8))
                    kap = p.tw_kappa * wl + kc * (1.0 - wl)
                else:
                    kap = p.tw_kappa
                R[v] = V * ((s[v] - so[v]) / dt - kap * (-r - ar * s[v]) + s[v] / float(p.tw_tau[k]))
        if self.hyst:
            # dH/dt = kappa*|r|*(-sgn(r) - H),  r = d(theta_mean)/dt of the cathode CV (lithiation r>0 -> discharge branch H=-1)
            th = sum(w * c[0] for w, c in zip(self.ens_w, self._classes(s))) / self.cs_max
            tho = sum(w * c for w, c in zip(self.ens_w, [so["cs"]] + [so[a] for (a, b, c) in self.ens_vars])) / self.cs_max
            r = (th - tho) / dt
            eps = 1e-9
            ar = np.sqrt(r * r + eps * eps)
            R["hy"] = V * ((s["hy"] - so["hy"]) / dt - p.hyst_kappa * (-r - ar * s["hy"]) + s["hy"] / float(getattr(p, 'hyst_tau', 1e30)))
        # double layer: capacitive transfer current, same sign convention as jLi
        dphi = (phis - phie) - (so["phis"] - so["phie"])
        if self.film:
            dvf = np.where(self.film_on, s["vfm"] - so["vfm"], 0.0)
            dphi = dphi - dvf
        jdl = self.a_tot * self.Cdl * dphi / dt
        if self.film:
            # film: C_f dv/dt + v/R_f = i_total = C_dl d(phis-phie-v)/dt + i_n (per unit area), residual in volts
            i_n0 = cls_out[0][0]
            itot = self.Cdl * dphi / dt + i_n0
            Rf = np.where(self.film_on, self.film_R, 1.0)
            R["vfm"] = np.where(self.film_on, Rf * (self.film_C * dvf / dt - itot) + s["vfm"], s["vfm"])
        if self.ifN > 1:
            # fractions: total transfer current is the contact current; the double layer lives on each v_j
            ic = [(phis - phie - s[v]) / self.if_rho for v in self.if_vars]
            jtot = self.a_tot * sum(w * c for w, c in zip(self.if_w, ic)) * self.mask_p2
            jdl = jtot - jLi
            for v, c, b in zip(self.if_vars, ic, self._ifbv):
                R[v] = (self.if_rho * (self.Cdl * (s[v] - so[v]) / dt + b) - (phis - phie - s[v])) * self.mask_p2
        R["phie"] = divergence(phie, Gxe, Gye) + divergence(lnce, GxD, GyD) + (jLi + jdl) * V
        R["phis"] = (divergence(phis, self.Gxs, self.Gys) + self.G_phis_dir * (0.0 - phis)
                     - self.A_tab_pos * p.I_tab - (jLi + jdl) * V)
        if p.isothermal:
            R["T"] = np.zeros_like(T)
        else:
            q = (q_rxn + (face_quad(phis, phis, self.Gxs, self.Gys) + face_quad(phie, phie, Gxe, Gye)
                          + face_quad(lnce, phie, GxD, GyD)) / V)
            T_env = p.Ta if self.T_env is None else self.T_env
            R["T"] = (self.rho_cp * V * (T - so["T"]) / dt - divergence(T, self.GxT, self.GyT)
                      - self.G_bcT * (T_env - T) - q * V)
            if self.P_ext is not None: R["T"] = R["T"] - self.P_ext
            if self.can_node:
                Gi, hA, Cd = self.G_int, self.hA_can, p.two_node_C_can / dt
                Qc, Qr = self._series_heat()
                D = Cd + Gi + hA
                G_eff = Gi * (Cd + hA) / D
                T_eff = (Cd * self.T_can + hA * p.Ta) / max(Cd + hA, 1e-300)
                R["T"] = R["T"] - self.w_can * (G_eff * (T_eff - T) + Gi * Qc / D) - Qr * V / V.sum()
        rs = self._scales(dt)
        res = np.zeros(self.ndof)
        for v in self.VARS:
            I = self.idx[v]; sel = I >= 0
            if sel.any(): res[I[sel]] = R[v][sel] / rs[v]
        return res

    def state(self, u):
        st = super().state(u)            # uses class 0 only for i_n/q -- fix totals below
        s = self.unpack(u)
        T = st["T"]
        De_eff, kap_eff, kapD_mag, Ds, kr = self._properties(st["ce"], T)
        if self.hyst: self._H = np.where(self.is_cath, s["hy"], 0.0)
        if self.tw: self._TW = [np.where(self.is_cath, s[v], 0.0) for v in self.tw_vars]
        if self.shell: self._ES = np.where(self.is_cath, s["es"] + ((s["er0"] + s["er1"] + s["er2"]) if self.rr else 0.0), 0.0)
        cls_out, jLi, q_rxn = self._ens(s, st["ce"], st["phie"], st["phis"], T, kr)
        st["jLi"] = jLi
        st["q"] = st["q"] - st["q_rxn"] + q_rxn; st["q_rxn"] = q_rxn
        st["ens"] = s
        return st
