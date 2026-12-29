/* Compiled version of the thermal DFN of gw2d.py for one row along the winding (ny = 1).
 *
 * Same equations and the same finite-volume discretisation as gw2d.GuWang2D: electrolyte and solid
 * balances, Butler-Volmer kinetics, reaction heat at the potential of the particle-mean concentration,
 * two-node thermal balance (roll and can), backward Euler, one Newton iteration over all unknowns with
 * a finite-difference Jacobian and a block-tridiagonal solver (seven unknowns per control volume:
 * ce, cs, cse, qs, phi_e, phi_s, T).
 *
 * Particles: with ns = 0 the quartic profile of Subramanian et al. (2005), as gw2d; with ns > 0 every
 * control volume carries one particle with ns spherical shells, which are eliminated in each step.
 *
 * Called from fast_dfn.py, which packs the arrays of a GuWang2D object. Units: cm, s, A, V, mol, K, J.
 * Licence: MIT.
 */
#include <math.h>
#include <string.h>
#include <stdlib.h>
#define NV 7
#define F 96487.0
#define RG 8.3143
#define TREF 298.15
/* Properties of a control volume (columns of the array c), in the order used by fast_dfn.pack(). */
enum {
    pV, pDX,      /* volume, width through the stack */
    pEE, pES,     /* porosity, solid volume fraction */
    pAS, pLS,     /* interfacial area per volume, diffusion length r_s/5 */
    pCM,          /* maximum solid concentration */
    pAA, pAC,     /* symmetry factors */
    pDS, pED,     /* solid diffusivity and its activation energy */
    pKR, pEI,     /* rate constant and its activation energy */
    pRC,          /* volumetric heat capacity */
    pGD, pAT, pGB, /* boundary conductances: solid potential, current at the tab, temperature */
    pWC, pPX,     /* weight of the volume in the coupling to the can, external heat */
    pTF,          /* factor on the Bruggeman transport efficiency */
    pME, pMP, pMS, pAN, /* masks: electrolyte, particles, solid; 1 in the anode */
    NP
};
/* Scalars of the cell (array S), in the order used by fast_dfn.pack(). */
enum {
    sAX, sCE0, sTP, sDLN,       /* face area, initial salt concentration, transference number, d ln f / d ln ce */
    sEDE, sEKA,                 /* activation energies of the salt diffusivity and of the conductivity */
    sKREG, sHMEAN, sISO,        /* floor of the concentration factors of i0, reaction heat at the mean, isothermal */
    sT0, sTA, sGI, sHA, sCC,    /* initial and ambient temperature, 1/R_int, hA, heat capacity of the can node */
    sPCAN, sRHO, sRSER, sRROLL, /* heat in the can node, contact resistance (heat only), series resistance, its share in the roll */
    sSER, sITAB, sICELL,        /* series heat on or off, tab current and cell current at 1C */
    sSCS, sVREF, sJSC, sCSESC, sRCPM, /* scales of the residuals */
    sDPHI, sDTM, sDCF, sGROW,   /* limits of the Newton step */
    sCEMAX,                     /* upper end of the electrolyte tables */
    NS
};
typedef struct {
    int nx;
    const double *c, *S, *GT, *Gs;
    int nt;
    const double *tb;
    double Crate, Tcan;
    const double *pa, *pb;
} MD;
static inline double tab(const double *t, int n, double x) {
    double y = x * (n - 1);
    int i = (int)y;
    if (i < 0)
        i = 0;
    if (i > n - 2)
        i = n - 2;
    double f = y - i;
    return t[i] + (t[i + 1] - t[i]) * f;
}
static inline double arr(double v, double E, double T) {
    if (E <= 0)
        return v;
    double e = (E / RG) * (1 / TREF - 1 / T);
    if (e > 50)
        e = 50;
    if (e < -50)
        e = -50;
    return v * exp(e);
}
static inline double clip(double x, double a, double b) { return x < a ? a : (x > b ? b : x); }
static inline double sp(double x, double d) { return 0.5 * (x + sqrt(x * x + d * d)); }
static inline double hc(double kl, double kr, double dl, double dr, double A) {
    if (kl <= 0 || kr <= 0)
        return 0;
    return A / (dl / (2 * kl) + dr / (2 * kr));
}
#define C(k, q) (m->c[(k) * NP + (q)])
/* residual for cells ka..kb (scaled) ; y physical units: ce cs cse qs phie phis T.  qout: heat per cell (W)
 * if not NULL */
static void resid(const MD *m, const double *y, const double *yo, double dt, int ka, int kb, double *R,
                  double *qout, double *jout) {
    const double *S = m->S;
    int nx = m->nx, n = m->nt;
    const double *tU[2] = {m->tb, m->tb + n}, *tD[2] = {m->tb + 2 * n, m->tb + 3 * n}, *tk = m->tb + 4 * n,
                 *tde = m->tb + 5 * n;
    int a = ka > 0 ? ka - 1 : 0, b = kb < nx - 1 ? kb + 1 : nx - 1;
    double De[128], Ka[128], Kd[128], Ln[128], Tc[128];
    for (int k = a; k <= b; k++) {
        const double *u = y + k * NV;
        double T = S[sISO] > 0 ? S[sT0] : u[6];
        Tc[k] = T;
        if (C(k, pME) > 0) {
            double ce = u[0];
            double x = clip(ce / S[sCEMAX], 0, 1);
            double br = pow(C(k, pEE), 1.5) * C(k, pTF);
            De[k] = arr(tab(tde, n, x), S[sEDE], T) * br;
            Ka[k] = arr(tab(tk, n, x), S[sEKA], T) * br;
            Kd[k] = 2 * RG * T * Ka[k] / F * (1 - S[sTP]) * (1 + S[sDLN]);
            Ln[k] = log(ce > 1e-12 ? ce : 1e-12);
        } else {
            De[k] = Ka[k] = Kd[k] = 0;
            Ln[k] = 0;
        }
    }
    double cd = S[sCC] / dt, D = cd + S[sGI] + S[sHA], I = m->Crate * S[sICELL],
           Qc = S[sPCAN] + I * I * S[sRHO], Qr = 0;
    if (S[sSER] > 0) {
        double r = S[sRSER] - S[sRROLL];
        Qc += I * I * (r > 0 ? r : 0);
        Qr = I * I * S[sRROLL];
    }
    double Ge = S[sGI] * (cd + S[sHA]) / D,
           Te = (cd * m->Tcan + S[sHA] * S[sTA]) / (cd + S[sHA] > 1e-300 ? cd + S[sHA] : 1e-300);
    double Vs = 0;
    for (int k = 0; k < nx; k++)
        Vs += C(k, pV);
    double Vr = S[sVREF];
    double rs[NV] = {S[sCE0] * Vr / dt, S[sSCS] * Vr / dt, S[sCSESC],         S[sSCS] * Vr / dt,
                     S[sJSC],           S[sJSC],           S[sRCPM] * Vr / dt};
    for (int k = ka; k <= kb; k++) {
        const double *u = y + k * NV, *o = yo + k * NV;
        double *r = R + k * NV;
        double V = C(k, pV), T = Tc[k];
        double ce = u[0], cs = u[1], cse = u[2], qs = u[3], pe = u[4], ps = u[5];
        double j = 0, U = 0, Uh = 0, dUh = 0, Ds = 0;
        if (C(k, pMP) > 0) {
            int e = C(k, pAN) > 0 ? 0 : 1;
            double cm = C(k, pCM);
            double th = clip(cse / cm, 1e-6, 1 - 1e-6);
            U = tab(tU[e], n, th) + (T - TREF) * tab(tD[e], n, th);
            double kr = arr(C(k, pKR), C(k, pEI), T);
            double aa = C(k, pAA), ac = C(k, pAC), x1, x2;
            if (S[sKREG] > 0) {
                double d = S[sKREG] * cm;
                x1 = sp(cm - cse, d);
                x2 = sp(cse, d);
            } else {
                x1 = cm - cse > 1e-12 ? cm - cse : 1e-12;
                x2 = cse > 1e-12 ? cse : 1e-12;
            }
            double c0 = ce > 1e-12 ? ce : 1e-12;
            double i0 = (aa == 0.5 && ac == 0.5) ? kr * sqrt(c0 * x1 * x2)
                                                 : kr * pow(c0, aa) * pow(x1, aa) * pow(x2, ac);
            double eta = ps - pe - U, f = F / (RG * T);
            j = C(k, pAS) * i0 * (exp(clip(aa * f * eta, -60, 60)) - exp(clip(-ac * f * eta, -60, 60)));
            Ds = arr(C(k, pDS), C(k, pED), T);
            if (S[sHMEAN] > 0) {
                double tm = clip(cs / cm, 1e-6, 1 - 1e-6);
                dUh = tab(tD[e], n, tm);
                Uh = tab(tU[e], n, tm) + (T - TREF) * dUh;
            } else {
                Uh = U;
                dUh = tab(tD[e], n, th);
            }
        }
        if (jout)
            jout[k] = j;
        double dc = 0, dpe = 0, dps = 0, dT = 0, qj = 0;
        for (int s = -1; s <= 1; s += 2) {
            int q = k + s;
            if (q < 0 || q >= nx)
                continue;
            int fi = s < 0 ? k - 1 : k;
            const double *w = y + q * NV;
            double A = S[sAX], d1 = C(k, pDX), d2 = C(q, pDX);
            double gc = hc(De[k], De[q], d1, d2, A), ge = hc(Ka[k], Ka[q], d1, d2, A),
                   gd = -hc(Kd[k], Kd[q], d1, d2, A);
            if (gc > 0)
                dc += gc * (w[0] - ce);
            if (ge > 0) {
                dpe += ge * (w[4] - pe) + gd * (Ln[q] - Ln[k]);
                qj += 0.5 * ge * (w[4] - pe) * (w[4] - pe) + 0.5 * gd * (Ln[q] - Ln[k]) * (w[4] - pe);
            }
            if (m->Gs[fi] > 0) {
                dps += m->Gs[fi] * (w[5] - ps);
                qj += 0.5 * m->Gs[fi] * (w[5] - ps) * (w[5] - ps);
            }
            dT += m->GT[fi] * (Tc[q] - T);
        }
        if (C(k, pME) > 0) {
            r[0] = (C(k, pEE) * V * (ce - o[0]) / dt - dc - (1 - S[sTP]) / F * j * V) / rs[0];
            r[4] = (dpe + j * V) / rs[4];
        } else {
            r[0] = (ce - o[0]) / S[sCE0];
            r[4] = pe - o[4];
        }
        if (C(k, pMP) > 0) {
            double rp = 5 * C(k, pLS), N = j / (C(k, pAS) * F);
            r[1] = (C(k, pES) * V * (cs - o[1]) / dt + j * V / F) / rs[1];
            if (m->pa) {
                r[2] = ((cse - m->pa[k]) / (-m->pb[k]) + N) / 7.0 / rs[2];
                r[3] = (qs - o[3]) / S[sSCS];
            } else {
                r[2] = (Ds * (35 * (cse - cs) - 8 * qs) / rp + N) / 7.0 / rs[2];
                r[3] = (V * (qs - o[3]) / dt + V * (30 * Ds * qs / (rp * rp) + 22.5 * N / rp)) / rs[3];
            }
        } else {
            r[1] = (cs - o[1]) / S[sSCS];
            r[2] = (cse - o[2]) / S[sSCS];
            r[3] = (qs - o[3]) / S[sSCS];
        }
        if (C(k, pMS) > 0)
            r[5] = (dps + C(k, pGD) * (0 - ps) - C(k, pAT) * m->Crate * S[sITAB] - j * V) / rs[5];
        else
            r[5] = ps - o[5];
        double q = j * V * (ps - pe - Uh + T * dUh) + qj;
        if (qout)
            qout[k] = q;
        if (S[sISO] > 0)
            r[6] = (u[6] - o[6]) / 100.;
        else {
            r[6] = C(k, pRC) * V * (T - o[6]) / dt - dT - C(k, pGB) * (S[sTA] - T) - q - C(k, pPX);
            if (S[sCC] > 0)
                r[6] = r[6] - C(k, pWC) * (Ge * (Te - T) + S[sGI] * Qc / D) - Qr * V / Vs;
            r[6] /= rs[6];
        }
    }
}
static int lu(double *A, int *p) {
    for (int i = 0; i < NV; i++) {
        int b = i;
        double mx = fabs(A[i * NV + i]);
        for (int r = i + 1; r < NV; r++)
            if (fabs(A[r * NV + i]) > mx) {
                mx = fabs(A[r * NV + i]);
                b = r;
            }
        p[i] = b;
        if (mx == 0 || !isfinite(mx))
            return 1;
        if (b != i)
            for (int c = 0; c < NV; c++) {
                double t = A[i * NV + c];
                A[i * NV + c] = A[b * NV + c];
                A[b * NV + c] = t;
            }
        double iv = 1 / A[i * NV + i];
        for (int r = i + 1; r < NV; r++) {
            double l = A[r * NV + i] *= iv;
            if (l != 0)
                for (int c = i + 1; c < NV; c++)
                    A[r * NV + c] -= l * A[i * NV + c];
        }
    }
    return 0;
}
static void sol(const double *A, const int *p, double *b, int nr,
                int st) { /* b: NV rows, nr columns, stride st */
    for (int i = 0; i < NV; i++)
        if (p[i] != i)
            for (int c = 0; c < nr; c++) {
                double t = b[i * st + c];
                b[i * st + c] = b[p[i] * st + c];
                b[p[i] * st + c] = t;
            }
    for (int i = 0; i < NV; i++)
        for (int k = 0; k < i; k++) {
            double l = A[i * NV + k];
            if (l != 0)
                for (int c = 0; c < nr; c++)
                    b[i * st + c] -= l * b[k * st + c];
        }
    for (int i = NV - 1; i >= 0; i--) {
        for (int k = i + 1; k < NV; k++) {
            double l = A[i * NV + k];
            if (l != 0)
                for (int c = 0; c < nr; c++)
                    b[i * st + c] -= l * b[k * st + c];
        }
        double iv = 1 / A[i * NV + i];
        for (int c = 0; c < nr; c++)
            b[i * st + c] *= iv;
    }
}
static double ninf(const double *r, int n) {
    double m = 0;
    for (int i = 0; i < n; i++) {
        if (!isfinite(r[i]))
            return INFINITY;
        double a = fabs(r[i]);
        if (a > m)
            m = a;
    }
    return m;
}
static double n2(const double *r, int n) {
    double s = 0;
    for (int i = 0; i < n; i++)
        s += r[i] * r[i];
    return sqrt(s);
}
static int step(const MD *m, const double *uo, double *u, double dt, int maxit, int *nit) {
    int nx = m->nx, N = nx * NV;
    const double *S = m->S;
    double sc[NV] = {S[sCE0], S[sSCS], S[sSCS], S[sSCS], 1, 1, 100};
    static __thread double r[128 * NV], rt[128 * NV], up[128 * NV], du[128 * NV], Ld[128 * 49], Dg[128 * 49],
        Ud[128 * 49];
    static __thread int pv[128 * NV];
    memcpy(u, uo, N * sizeof(double));
    resid(m, u, uo, dt, 0, nx - 1, r, 0, 0);
    double prev = INFINITY;
    int stall = 0;
    for (int it = 0; it < maxit; it++) {
        double ni = ninf(r, N), nn = n2(r, N);
        *nit = it;
        if (ni < 5e-8)
            return 1;
        if (ni > 0.7 * prev && ni < 1e-6)
            return 1;
        prev = ni;
        if (!isfinite(ni))
            return 0;
        memset(Ld, 0, sizeof(double) * nx * 49);
        memset(Dg, 0, sizeof(double) * nx * 49);
        memset(Ud, 0, sizeof(double) * nx * 49);
        memcpy(up, u, N * sizeof(double));
        for (int k = 0; k < nx; k++)
            for (int v = 0; v < NV; v++) {
                double h = 1e-7 * sc[v];
                int e = k * NV + v;
                if (v == 5 || v == 4)
                    h = 1e-7;
                double sv = up[e];
                if ((v == 1 || v == 2) && C(k, pMP) > 0 && sv > 0.5 * C(k, pCM))
                    h = -h;
                up[e] = sv + h;
                h = up[e] - sv;
                int ka = k > 0 ? k - 1 : 0, kb = k < nx - 1 ? k + 1 : nx - 1;
                resid(m, up, uo, dt, ka, kb, rt, 0, 0);
                up[e] = sv;
                double g = sc[v] / h;
                for (int q = ka; q <= kb; q++) {
                    double *B = q == k ? Dg : (q == k - 1 ? Ud : Ld);
                    for (int w = 0; w < NV; w++)
                        B[q * 49 + w * NV + v] = (rt[q * NV + w] - r[q * NV + w]) * g;
                }
            }
        /* row scaling and block Thomas */
        for (int k = 0; k < nx; k++)
            for (int w = 0; w < NV; w++) {
                double mx = 0;
                for (int v = 0; v < NV; v++) {
                    double a1 = fabs(Dg[k * 49 + w * NV + v]), a2 = fabs(Ld[k * 49 + w * NV + v]),
                           a3 = fabs(Ud[k * 49 + w * NV + v]);
                    if (a1 > mx)
                        mx = a1;
                    if (a2 > mx)
                        mx = a2;
                    if (a3 > mx)
                        mx = a3;
                }
                if (mx == 0)
                    mx = 1;
                double iv = 1 / mx;
                for (int v = 0; v < NV; v++) {
                    Dg[k * 49 + w * NV + v] *= iv;
                    Ld[k * 49 + w * NV + v] *= iv;
                    Ud[k * 49 + w * NV + v] *= iv;
                }
                du[k * NV + w] = -r[k * NV + w] * iv;
            }
        for (int k = 0; k < nx; k++) {
            if (k > 0) {
                for (int w = 0; w < NV; w++)
                    for (int q = 0; q < NV; q++) {
                        double l = Ld[k * 49 + w * NV + q];
                        if (l == 0)
                            continue;
                        for (int v = 0; v < NV; v++)
                            Dg[k * 49 + w * NV + v] -= l * Ud[(k - 1) * 49 + q * NV + v];
                        du[k * NV + w] -= l * du[(k - 1) * NV + q];
                    }
            }
            if (lu(Dg + k * 49, pv + k * NV))
                return 0;
            if (k < nx - 1)
                sol(Dg + k * 49, pv + k * NV, Ud + k * 49, NV, NV);
            sol(Dg + k * 49, pv + k * NV, du + k * NV, 1, 1);
        }
        for (int k = nx - 2; k >= 0; k--)
            for (int w = 0; w < NV; w++) {
                double s = 0;
                for (int v = 0; v < NV; v++)
                    s += Ud[k * 49 + w * NV + v] * du[(k + 1) * NV + v];
                du[k * NV + w] -= s;
            }
        /* du is scaled update */
        double lam = 1, mp = 0, ms = 0, mT = 0;
        for (int k = 0; k < nx; k++) {
            if (C(k, pME) > 0 && fabs(du[k * NV + 4]) > mp)
                mp = fabs(du[k * NV + 4]);
            if (C(k, pMS) > 0 && fabs(du[k * NV + 5]) > ms)
                ms = fabs(du[k * NV + 5]);
            if (!(S[sISO] > 0) && fabs(du[k * NV + 6]) > mT)
                mT = fabs(du[k * NV + 6]);
        }
        if (!isfinite(mp + ms + mT))
            return 0;
        if (mp > S[sDPHI])
            lam = fmin(lam, S[sDPHI] / mp);
        if (ms > S[sDPHI])
            lam = fmin(lam, S[sDPHI] / ms);
        mT *= 100;
        if (mT > S[sDTM])
            lam = fmin(lam, S[sDTM] / mT);
        for (int k = 0; k < nx; k++)
            for (int v = 0; v < 3; v++) {
                if (v == 0 ? !(C(k, pME) > 0) : !(C(k, pMP) > 0))
                    continue;
                double x = u[k * NV + v] / sc[v], d = du[k * NV + v];
                if (!isfinite(d))
                    return 0;
                if (d < -S[sDCF] * fabs(x))
                    lam = fmin(lam, -S[sDCF] * fabs(x) / d);
                if (v > 0) {
                    double h = 0.999 * C(k, pCM) / sc[v] - x;
                    if (d > 0 && h > 0)
                        lam = fmin(lam, 0.8 * h / d);
                }
            }
        if (lam < 1e-4)
            lam = 1e-4;
        int ok = 0;
        for (int q = 0; q < 12; q++) {
            for (int i = 0; i < N; i++)
                up[i] = u[i] + lam * du[i] * sc[i % NV];
            resid(m, up, uo, dt, 0, nx - 1, rt, 0, 0);
            double a = n2(rt, N);
            if (isfinite(a) && a < S[sGROW] * nn) {
                ok = 1;
                break;
            }
            lam *= 0.5;
        }
        if (!ok)
            return 0;
        memcpy(u, up, N * sizeof(double));
        memcpy(r, rt, N * sizeof(double));
        if (lam >= 0.999 && n2(r, N) >= nn) {
            if (++stall > 6)
                return ninf(r, N) < 1e-6;
        } else
            stall = 0;
    }
    *nit = maxit;
    return ninf(r, N) < 1e-6;
}
static const double *FT = 0;
static int FN = 0;
void set_ftab(const double *t, int n) {
    FT = t;
    FN = n;
}
/* resolved particle: ns shells with faces xf[0..ns] (0..1), implicit Euler; c_new = AL + BE*N, surface value
 * = pa + pb*N */
static void shells(const MD *m, const double *u, double dt, int ns, const double *xf, const double *cp,
                   double *AL, double *BE, double *pa, double *pb) {
    for (int k = 0; k < m->nx; k++) {
        if (!(C(k, pMP) > 0)) {
            pa[k] = 0;
            pb[k] = -1;
            continue;
        }
        double rp = 5 * C(k, pLS), T = m->S[sISO] > 0 ? m->S[sT0] : u[k * NV + 6],
               Ds = arr(C(k, pDS), C(k, pED), T);
        double g = Ds * dt / (rp * rp);
        int cf = FT && !(C(k, pAN) > 0);
        double cm = C(k, pCM);
        double cc[256], da[256], db[256];
        const double *c0 = cp + (size_t)k * ns;
        double *al = AL + (size_t)k * ns, *be = BE + (size_t)k * ns;
        double kf = C(k, pAS) * rp / (3 * C(k, pES));
        for (int i = 0; i < ns; i++) {
            double v = (xf[i + 1] * xf[i + 1] * xf[i + 1] - xf[i] * xf[i] * xf[i]) / 3, lo = 0, up = 0;
            double xi = 0.5 * (xf[i] + xf[i + 1]);
            if (i > 0)
                lo = (cf ? tab(FT, FN, clip(0.5 * (c0[i - 1] + c0[i]) / cm, 0, 1)) : 1.) * g * xf[i] * xf[i] /
                     (xi - 0.5 * (xf[i - 1] + xf[i])) / v;
            if (i < ns - 1)
                up = (cf ? tab(FT, FN, clip(0.5 * (c0[i + 1] + c0[i]) / cm, 0, 1)) : 1.) * g * xf[i + 1] *
                     xf[i + 1] / (0.5 * (xf[i + 1] + xf[i + 2]) - xi) / v;
            double d = 1 + lo + up, ra = c0[i], rb = i == ns - 1 ? -dt / rp / v * kf : 0;
            if (i > 0) {
                d -= lo * cc[i - 1];
                ra += lo * da[i - 1];
                rb += lo * db[i - 1];
            }
            cc[i] = up / d;
            da[i] = ra / d;
            db[i] = rb / d;
        }
        al[ns - 1] = da[ns - 1];
        be[ns - 1] = db[ns - 1];
        for (int i = ns - 2; i >= 0; i--) {
            al[i] = da[i] + cc[i] * al[i + 1];
            be[i] = db[i] + cc[i] * be[i + 1];
        }
        double dx = 1 - 0.5 * (xf[ns - 1] + xf[ns]);
        pa[k] = al[ns - 1];
        pb[k] = be[ns - 1] - dx * rp / (Ds * (cf ? tab(FT, FN, clip(c0[ns - 1] / cm, 0, 1)) : 1.)) * kf;
    }
}
/* ctl: dt_first dt_max dV_max V_min V_max ; rec columns: t Crate V Tavg Tmax qtot Q_Ah Tcan */
int run(int nx, const double *c, const double *S, const double *GT, const double *Gs, int nt,
        const double *tb, int nseg, const double *dur, const double *rate, const double *ctl, double *u,
        double *Tcan, int maxrec, double *rec, double *jrec, int ns, const double *xf, double *cp) {
    double *AL = 0, *BE = 0, PA[128], PB[128];
    if (ns > 0) {
        AL = malloc((size_t)nx * ns * sizeof(double));
        BE = malloc((size_t)nx * ns * sizeof(double));
    }
    MD M = {nx, c, S, GT, Gs, nt, tb, 0, *Tcan, ns > 0 ? PA : 0, ns > 0 ? PB : 0}, *m = &M;
    int N = nx * NV, n = 0;
    double *un = malloc(N * sizeof(double)), *q = malloc(nx * sizeof(double)),
           *rr = malloc(N * sizeof(double));
    double t = 0, Q = 0, Vp = 0, wcp = 0;
    for (int k = 0; k < nx; k++)
        wcp += C(k, pRC) * C(k, pV);
    int kp = nx - 1, kn = 0, ret = 0;
    double tstart = 0;
    for (int g = 0; g < nseg; g++) {
        double tstop = tstart + dur[g];
        M.Crate = rate[g];
        double dt = ctl[0];
        int brk = 0, nev = 0, evdt = 0;
        double db = 0, Va = 0;
        (void)db;
        (void)evdt;
        while (t < tstop - 1e-9) {
            double d = fmin(dt, tstop - t);
            int first = fabs(t - tstart) < 1e-9, nit = 0;
            if (ns > 0)
                shells(m, u, d, ns, xf, cp, AL, BE, PA, PB);
            int ok = step(m, u, un, d, first ? 200 : 25, &nit);
            double I = M.Crate * S[sICELL];
            double V = un[kp * NV + 5] - un[kn * NV + 5] - I * S[sRSER];
            if (ok && n > 0 && fabs(V - Vp) > ctl[2] && d > ctl[0] * 1.01 && t != tstart)
                ok = 0;
            if (!ok) {
                dt = 0.4 * d;
                if (dt < 1e-5) {
                    ret = -1;
                    goto end;
                }
                continue;
            }
            if (ctl[5] > 0 && n > 0 && !first && (V < ctl[3] || V > ctl[4])) {
                double lim = V < ctl[3] ? ctl[3] : ctl[4];
                double fr = (lim - Vp) / (V - Vp);
                if (fr > 0 && fr < 1 && fabs(V - lim) > 1e-6 && nev < 30) {
                    nev++;
                    if (nev > 1) {
                        if ((V - lim) * (Va - lim) > 0) {
                            db = d;
                        }
                    } /* secant on the bracket [0,d] */
                    db = d;
                    Va = V;
                    dt = d * (fr < 0.02 ? 0.02 : fr * 1.0000001);
                    evdt = 1;
                    continue;
                }
            }
            double *uo = rr;
            memcpy(uo, u, N * sizeof(double));
            memcpy(u, un, N * sizeof(double));
            if (S[sCC] > 0 && !(S[sISO] > 0)) {
                double Tr = 0;
                for (int k = 0; k < nx; k++)
                    Tr += C(k, pWC) * u[k * NV + 6];
                double cd = S[sCC] / d, Qc = S[sPCAN] + I * I * S[sRHO];
                if (S[sSER] > 0) {
                    double r = S[sRSER] - S[sRROLL];
                    Qc += I * I * (r > 0 ? r : 0);
                }
                M.Tcan = (cd * M.Tcan + S[sGI] * Tr + S[sHA] * S[sTA] + Qc) / (cd + S[sGI] + S[sHA]);
            }
            t += d;
            Q += I * d;
            if (n >= maxrec) {
                ret = -2;
                goto end;
            }
            double Rtmp[128 * NV], jl[128];
            resid(m, u, uo, d, 0, nx - 1, Rtmp, q, jl);
            if (jrec)
                memcpy(jrec + (size_t)n * nx, jl, nx * sizeof(double));
            if (ns > 0)
                for (int k = 0; k < nx; k++)
                    if (C(k, pMP) > 0) {
                        double Nk = jl[k] / (C(k, pAS) * F);
                        for (int i = 0; i < ns; i++)
                            cp[(size_t)k * ns + i] = AL[(size_t)k * ns + i] + BE[(size_t)k * ns + i] * Nk;
                    }
            double Ta = 0, Tm = -1e9, qt = 0;
            for (int k = 0; k < nx; k++) {
                double T = S[sISO] > 0 ? S[sT0] : u[k * NV + 6];
                Ta += T * C(k, pRC) * C(k, pV) / wcp;
                if (T > Tm)
                    Tm = T;
                qt += q[k];
            }
            double *z = rec + (size_t)n * 8;
            z[0] = t;
            z[1] = M.Crate;
            z[2] = V;
            z[3] = Ta;
            z[4] = Tm;
            z[5] = qt;
            z[6] = Q / 3600;
            z[7] = M.Tcan;
            n++;
            Vp = V;
            if (V < ctl[3] || V > ctl[4]) {
                brk = 1;
                break;
            }
            double gg = ctl[2] >= 1 ? 1.35 : (nit <= 4 ? 1.6 : (nit <= 8 ? 1.15 : 0.7));
            dt = fmin(dt * gg, ctl[1]);
        }
        tstart = tstop;
        if (brk)
            break;
    }
end:
    *Tcan = M.Tcan;
    free(un);
    free(q);
    free(rr);
    if (ns > 0) {
        free(AL);
        free(BE);
    }
    return ret < 0 ? ret * 100000000 - n : n;
}
