"""Python port of the stage-1 detector of module_twin/detector.js (version 'tworate'): RLS observer per group, slow GRU on 10 s means,
fast GRU at 1 Hz with the slow state appended, alarm when p > thr for k_consec consecutive seconds. Group level only."""
import json, numpy as np
import os
W=json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","module_twin","detector_weights.json")))
NS=23; NP=9; Q_AH=15.4; CAP=NP*Q_AH
def _g(p):
    return {k:np.asarray(v,float) for k,v in p.items()}
class GRU:
    def __init__(s,p): s.p=_g(p); s.H=s.p['Wh'].shape[0]
    def step(s,h,x):
        p=s.p; H=s.H; xg=p['b']+x@p['Wx']; hg=h@p['Wh']          # (NS,3H)
        z=1/(1+np.exp(-(xg[:,:H]+hg[:,:H]))); r=1/(1+np.exp(-(xg[:,H:2*H]+hg[:,H:2*H]))); n=np.tanh(xg[:,2*H:]+r*hg[:,2*H:])
        return (1-z)*n+z*h
    def out(s,h): return s.p['bo']+h@s.p['Wo']
cl=lambda v,m: np.clip(v,-m,m)
med=lambda a: np.sort(np.asarray(a))[(len(a)-1)>>1]
class Detector:
    def __init__(s):
        s.gf=GRU(W['fast']); s.gs=GRU(W['slow']); s.lam=1-1/W['tau_rls']; s.W10=W['w10']; s.thr=W['thr']; s.kc=W['k_consec']; s.reset()
    def reset(s):
        s.hG=np.zeros((NS,s.gf.H)); s.hS=np.zeros((NS,s.gs.H)); s.pG=np.zeros(NS); s.Rg=np.zeros(NS); s.run=np.zeros(NS,int); s.alarm=np.zeros(NS,bool); s.alarmT=np.full(NS,np.nan)
        s.th=np.zeros((NS,2)); s.P=np.tile([100.,0.,100.],(NS,1)); s.Ch=[]; s.C0=None; s.Iprev=None; s.n=0
        s.cacc=np.zeros(NS); s.eacc=np.zeros(NS); s.iacc=0.; s.n1=0; s.chS=[]; s.cS0=None; s.nS=0; s.pS=np.zeros(NS)
    def observe(s,t,Imod,Vm):
        L1,L2=300,1800; m0=med(Vm); Ic=Imod/CAP
        dv=cl((Vm-m0)*1e3,20); err=dv-(s.th[:,0]*Ic+s.th[:,1]); Q=s.P
        px0=Q[:,0]*Ic+Q[:,1]; px1=Q[:,1]*Ic+Q[:,2]; den=s.lam+Ic*px0+px1; k0=px0/den; k1=px1/den
        s.th[:,0]+=k0*err; s.th[:,1]+=k1*err
        Q0=(Q[:,0]-k0*px0)/s.lam; Q1=(Q[:,1]-k0*px1)/s.lam; Q2=(Q[:,2]-k1*px1)/s.lam; s.P=np.stack([Q0,Q1,Q2],1)
        c=s.th[:,1].copy(); e=err
        if s.C0 is None: s.C0=c
        s.Ch.append(c)
        if len(s.Ch)>L2+1: s.Ch.pop(0)
        lag=lambda L: s.Ch[len(s.Ch)-1-L] if s.n>=L else s.C0
        d1=c-lag(L1); d2=c-lag(L2); m1=med(d1); m2=med(d2); m3=med(e); m6=med(np.abs(d1)); m7=med(np.abs(e))
        dIc=0. if s.Iprev is None else Ic-s.Iprev; s.Iprev=Ic
        s.cacc+=c/s.W10; s.eacc+=e/s.W10; s.iacc+=abs(Ic)/s.W10; s.n1+=1
        if s.n1==s.W10:
            cb=s.cacc.copy()
            if s.cS0 is None: s.cS0=cb
            s.chS.append(cb)
            if len(s.chS)>181: s.chS.pop(0)
            lagS=lambda L: s.chS[len(s.chS)-1-L] if s.nS>=L else s.cS0
            e1=cb-lagS(30); e2=cb-lagS(180); q1=med(e1); q2=med(e2); q3=med(s.eacc); q5=med(np.abs(e1))
            x=np.stack([cl(e1-q1,30),cl(e2-q2,30),cl(s.eacc-q3,30),np.full(NS,cl(s.iacc,30)),np.full(NS,cl(q5,30))],1)
            s.hS=s.gs.step(s.hS,x); s.pS=1/(1+np.exp(-s.gs.out(s.hS)[:,0]))
            s.cacc[:]=0; s.eacc[:]=0; s.iacc=0.; s.n1=0; s.nS+=1
        xf=np.stack([cl(d1-m1,30),cl(d2-m2,30),cl(e-m3,30),np.full(NS,cl(abs(Ic),30)),np.full(NS,cl(dIc,30)),np.full(NS,cl(m6,30)),np.full(NS,cl(m7,30))],1)
        s.hG=s.gf.step(s.hG,np.concatenate([xf,s.hS],1)); o=s.gf.out(s.hG)
        s.pG=1/(1+np.exp(-o[:,0])); s.Rg=10.0**o[:,1]
        s.run=np.where(s.pG>s.thr,s.run+1,0); new=(~s.alarm)&(s.run>=s.kc); s.alarm|=new; s.alarmT[new]=t; s.n+=1
        return s.pG.copy(), s.Rg.copy()
