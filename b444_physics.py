"""B44.4 marginalized kinematic hypotheses for a single 12-pair observation bundle."""
from itertools import product
from pathlib import Path
import torch
import numpy as np
from b44_bank import ROOT
from b442_path import BUNDLE,local
from b443_physics import templates
from b44_evidence import two,smooth

OUT = ROOT/'mixture'
# speed scatter, lane shear, translation and spread in the second lane term
BANK = dict(coherent=(.040,.045,0.,0.,0.),async_mid=(.12,.105,0.,0.,0.),
            independent=(.26,.22,0.,0.,0.),lane_tight=(.04,.045,.72,0.,.32),
            lane_mid=(.12,.105,.72,0.,.32),lane_wide=(.22,.19,.94,0.,.57),
            shift_tight=(.04,.045,0.,.105,0.),shift_mid=(.12,.105,0.,.105,0.),
            both=(.095,.090,.72,.095,.32),broad=(.21,.17,.85,.095,.45))
EXTRA = ('hard_template','soft_template','mixed_template','nominal','dp','fitted')
NAMES = [*BANK,*EXTRA]
PAIR = [k for k,a in BANK.items() if a[2]>0]
DP = ['dp','fitted']


def tracks(c):
    """For every joint assignment, derive lateral and longitudinal residuals from measurements."""
    feat,raw = local(c)
    z = np.nan_to_num(c).astype('f')
    def edge(y,sgn):
        mean = y.mean(1)
        v = ((y-mean[:,None])*np.arange(-2,3,dtype='f')[None,:,None]).sum(1)
        return mean+.4*sgn*v
    start = edge(z[:,:5,:,1],1.)
    end = edge(z[:,5:10,:,1],-1.)
    from b442_path import I,J,U,V
    lane = .5*(z[:,10,U,1]+z[:,11,V,1]-start[:,I]-end[:,J])
    d,m,g,r = np.moveaxis(raw[:,BUNDLE],-1,0)
    return (d,m,g,lane[:,BUNDLE],-r),raw


def dot(x,y):
    return (x*y).sum(-1)


def eliminate(residual,sigma,columns,lane):
    """Compute three quadratic forms and logdet for diagonal plus low-rank covariance."""
    inv = 1./(sigma*sigma)
    logdet = 2*np.log(sigma).sum(-1)
    factors = []
    def project(z):
        p = inv*z
        for a in factors:
            p = p-a*dot(a,z)[...,None]
        return p
    for u in columns:
        v = project(u)
        t = 1.+dot(v,u)
        factors.append(v/np.sqrt(t)[...,None])
        logdet += np.log(t)
    a = project(residual)
    b = project(lane)
    return logdet+dot(residual,a),dot(residual,b),dot(lane,b)


def nuisance(tr,config):
    """Integrate a shared motion phase, rate, carrier shift, longitudinal shear and twist."""
    d,m,g,q,r = tr
    b,e,shear,shift,twist = config
    mcols = [.365*d]
    gcols = [.245*d]
    if shift:
        mcols.append(np.full_like(d,shift))
        gcols.append(np.full_like(d,.45*shift))
    if twist:
        gcols.append(twist*q)
    mm,mq,qq = eliminate(m-.50*d,.060+b*abs(d),mcols,q)
    gg,gr,rr = eliminate(g-.27*d,.032+e*abs(d),gcols,r)
    # The *same* shear coefficient contributes to the two measurements.
    v = shear*shear
    amount = 1.+v*(qq+rr)
    energy = mm+gg+np.log(amount)-v*(mq+gr)**2/amount
    return -.5*(energy+dot(r,r)/(.041**2))


def normalized(z):
    u = z-z.max(-1,keepdims=True)
    return u-np.log(np.exp(u).sum(-1,keepdims=True))


def bank(c):
    """Return one distribution of assignment scores per hypothesis, plus evidence summaries."""
    tr,raw = tracks(c)
    scores = []
    best = []
    for cfg in BANK.values():
        z = nuisance(tr,cfg).reshape(-1,6,36)
        top = z.max(2)
        best.append(top)
        scores.append(top+np.log(np.exp(z-top[:,:,None]).sum(2)))
    marginal = np.stack(scores,2)
    hard = np.stack(best,2)
    z = np.nan_to_num(c)
    x,a,b = z[:,:10],z[:,10],z[:,11]
    costs = np.stack([two(x,a,b,3,5),two(smooth(x),a,b,3,5)],2)
    logit = np.concatenate([marginal,-templates(raw),-costs],2)
    return dict(logit=logit,hard=hard,ok=np.isfinite(c).all((1,2,3)))


def measured(c):
    parts = [bank(c[i:i+96]) for i in range(0,len(c),96)]
    return {k:np.concatenate([a[k] for a in parts]) for k in parts[0]}
