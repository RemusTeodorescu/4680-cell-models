"""MT-TDFN model builder: the paper-1 calibrated LFP set (opt9, 1 Oct 2026) on gw2d + gw_mt."""
import numpy as np, byd4680_params as B, byd_parts as BP
from gw2d import GuWang2D, CATHODE, ANODE, F_FARADAY
import gw_mt
CAL=dict(dsf=0.7673684118399565, eact=18783.42932869164, ath0=0.7962470312323038, Rh=0.0013416696252717254,
         ocpw=0.13066734021559778, ocpn=2.5776234838218794, ocpa=1.4, kreg=2e-4, h=22.4, C_cell=277.0)
NXF=(1,20,8,20,1); NXC=(1,10,4,10,1)
def build(T_amb=23.2, NX=NXC, Qrem=0.0, dRs=0.0, k_pos=1.0, k_neg=1.0, Cdl_pos=0.0, Cdl_neg=0.0, ens_N=1, ens_sigma=0.0, **over):
    c=dict(CAL); c.update(over); h=c['h']; C_cell=c['C_cell']
    r=BP.CAN_OD/2; A=2*np.pi*r*BP.CAN_H+2*np.pi*r**2; Tk=T_amb+273.15
    p=B.params_byd4680(C_rate=1.0,two_node=True,two_node_A_ext=A,particle_closure="quartic",heat_ocp="mean",T0=Tk,Ta=Tk,h_can=h*1e-4)
    cl=[L for L in p.layers if L.kind==CATHODE][0]; al=[L for L in p.layers if L.kind==ANODE][0]
    cl.Ds*=c['dsf']; cl.Eact_Ds=c['eact']; al.theta0=c['ath0']
    if 'adsf' in c: al.Ds*=c['adsf']
    if 'def' in c:
        _o=p.De_fn; _f=c['def']; p.De_fn=lambda *a,_o=_o,_f=_f,**k: _f*_o(*a,**k)
    cl.m_ref*=k_pos; al.m_ref*=k_neg
    f0=p.ocp_pos; tw=1.0-c['ocpw']; w=c['ocpw']; Aa=c['ocpa']; n=c['ocpn']
    if c.get('ocp_gitt'):
        import json
        from scipy.interpolate import PchipInterpolator
        G=json.load(open(__file__.replace('mt.py','ocp_gitt.json')))
        th_d=np.array(G['theta']); U_d=np.array(G['Ueq']); h_d=np.array(G['h'])
        # thin to monotone theta, light smoothing of the anode-staging ripple is NOT applied: cell OCV is reproduced exactly
        P=PchipInterpolator(th_d,U_d); t0d,t1d=th_d[0],th_d[-1]; U0,U1=float(P(t0d)),float(P(t1d)); s1=float(P.derivative()(t1d))
        Atl=c.get('tailA',1.4); wtl=c.get('tailw',0.05); ntl=c.get('tailn',2.58); dU=c.get('ocp_shift',0.0)
        f0lit=f0; Ul0=float(f0lit(t0d))
        def _ocp(th):
            th=np.asarray(th,float); thc=np.clip(th,t0d,t1d)
            u=P(thc)
            u=np.where(th<t0d, np.asarray(f0lit(th))-Ul0+U0, u)
            x=np.clip((th-t1d)/wtl,0.0,None)
            u=np.where(th>t1d, U1+s1*(th-t1d)-Atl*x**ntl, u)
            return u+dU
        p.ocp_pos=_ocp
        _g=c.get('hyst_g',1.0); hfn_i=lambda th,_g=_g: _g*np.interp(np.asarray(th,float),th_d,h_d)
        p.hyst_h_fn=hfn_i
    else:
        def _ocp(th,f0=f0):
            th=np.asarray(th,float); x=np.clip((th-tw)/w,0.0,None); return f0(th)-Aa*x**n
        p.ocp_pos=_ocp
    for k in ('sh_Rinf','sh_Zc','sh_tau','sh_tauZ','sh_Z0','sh_E0','sh_Rrr','sh_m','rr_tau','sh_thn','sh_p','sh_taud','sh_q','sh_dir','sh_drest','rr_Zc','rr_spread','tw_kappa_c','if_N','if_sig_pos','if_sig_neg','if_rho_pos','if_rho_neg','film_R_pos','film_C_pos','film_R_neg','film_C_neg'):
        if k in c: setattr(p,k,c[k])
    if 'sh_Rinf' in c:
        _Cc=[L for L in p.layers if L.kind==CATHODE][0]; p.sh_r1C=15.11/(_Cc.eps_s*_Cc.L*_Cc.cs_max*F_FARADAY*p.separator_area)
    for k in ('hyst_kappa','hyst_tau','hyst_H0'):
        if k in c: setattr(p,k,c[k])
    for k in ('i0_theta_pos','i0_theta_neg','dth_a','dth_lam'):
        if k in c: setattr(p,k,float(c[k]))
    if any(k in c for k in ('brug_pos','brug_sep','brug_neg')):
        from gw2d import SEP
        p.brug={CATHODE:float(c.get('brug_pos',1.5)), SEP:float(c.get('brug_sep',1.5)), ANODE:float(c.get('brug_neg',1.5))}
    if c.get('tw_kappa',0)>0:
        import json as _j
        Gw=_j.load(open(__file__.replace('mt.py','ocp_gitt.json'))); _th=np.array(Gw['theta']); _h=np.array(Gw['h'])
        p.tw_kappa=float(c['tw_kappa']); p.tw_tau=[float(x) for x in c['tw_tau']]; p.tw_a=[float(x) for x in c['tw_a']]
        p.tw_split=float(c.get('tw_split',1e30)); p.tw_href=float(c.get('tw_href',0.008))
        p.tw_m0=[float(x) for x in c.get('tw_m0',[0.0]*len(p.tw_tau))]
        p.tw_beta=float(c['tw_beta']) if 'tw_beta' in c else None
        p.tw_lith=bool(c.get('tw_lith',False))
        p.tw_global=bool(c.get('tw_global',False))
        p.tw_gamma=float(c.get('tw_gamma',0.0)); p.tw_the=float(c.get('tw_the',0.8935))
        p.tw_hfn=lambda th,_th=_th,_h=_h: np.interp(np.asarray(th,float),_th,_h)
    p.Cdl_pos=Cdl_pos; p.Cdl_neg=Cdl_neg; p.ens_N=ens_N; p.ens_sigma=ens_sigma
    m=GuWang2D(p,nx_per_layer=NX,ny=1); Cr=float((m.rho_cp*m.m.V).sum())
    p.two_node_C_can=C_cell-Cr; p.series_heat=True; p.series_R_roll=BP.build().R_collect_mean; p.R_heat_only=c['Rh']; p.kin_reg=c['kreg']
    p.R_series+=dRs
    if c.get('dRs_roll',True): p.series_R_roll+=dRs   # the resistance added from R0 sits in the roll (ionic and contact paths), so its heat goes to the roll node
    if c.get('series_all_roll',False): p.series_R_roll=p.R_series   # all series heat in the roll node
    if Qrem:
        q=Qrem*3600.0/p.separator_area
        al.theta0-= q/(al.eps_s*al.L*al.cs_max*F_FARADAY); cl.theta0+= q/(cl.eps_s*cl.L*cl.cs_max*F_FARADAY)
    return gw_mt.MTTDFN(p,nx_per_layer=NX,ny=1), A
def cr(m, I_A):
    return I_A/m.p.capacity_Ah
