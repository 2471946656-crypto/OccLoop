"""B44.3 geometry evidence. All functions accept only one measured camera bundle per row."""
from itertools import product
from math import log
from pathlib import Path
import numpy as np
import torch
from b442_path import local, BUNDLE, prior, combine
from b44_evidence import RULES
from b44_bank import ROOT

OUT = ROOT/'check'
# Intercept and slope of the two observation standard deviations vs. net displacement.
WIDTHS = [(0.059,.04,.032,.045),(.060,.12,.032,.105),(.060,.22,.035,.19),(.065,.35,.040,.32)]
SIDE = (.020,.032,.048,.072,.11)
MODES = ('integrated','heldout')
ANCHORS = ('hard_template','soft_template','mixed_template','nominal')
KEYS = [f'{k}{i}_{j}' for k,i,j in product(MODES,range(len(WIDTHS)),range(len(SIDE)))]
LABELS = [*ANCHORS,*KEYS,*RULES]
DPCOLS = ['dp','fitted']
# Supervised B42 and B43 costs excluded when choosing a classical initial decision.
PHYSICAL = [k for k in LABELS if k not in ('b42','base')]
BASE = [k for k in PHYSICAL if not k.startswith('heldout')]


def nuisance(d,z,sigma,mean,tau):
    """Gaussian motion shared by three tracks, and three conditional predictive costs."""
    residual = z-mean*d
    inv = 1/(sigma*sigma)
    precision = inv*d*d
    weighted = inv*d*residual
    info = tau**-2+precision.sum(2,keepdims=True)
    evidence = weighted.sum(2,keepdims=True)
    # Integrate f under z_i=d_i*f+noise_i and f~N(mean,tau^2).
    energy = (inv*residual**2+np.log(sigma**2)).sum(2)
    logdet = np.log((tau*tau)*info[...,0])
    integrated = .5*(energy+logdet-evidence[...,0]**2/info[...,0])
    # Remove the tested item on both sides of the conjugate update.
    other = info-precision
    prediction = d*(evidence-weighted)/other
    variance = sigma**2+d*d/other
    heldout = .5*(((residual-prediction)**2/variance)+np.log(variance)).sum(2)
    return np.stack([integrated,heldout],0)


def profiles(raw):
    """Columns are costs for all six exits, minimizing over 36 internal assignments."""
    d,m,s,y = np.moveaxis(raw[:,BUNDLE],-1,0)
    out = {}
    penalty = (y*y).sum(2)
    for i,(a,b,c,e) in enumerate(WIDTHS):
        cost = nuisance(d,m,a+b*abs(d),.50,.365)+nuisance(d,s,c+e*abs(d),.27,.245)
        for j,scale in enumerate(SIDE):
            z = cost+.5*penalty[None]/(scale*scale)
            for k,value in zip(MODES,z):
                out[f'{k}{i}_{j}'] = value.reshape(-1,6,36).min(2)
    return np.stack([out[k] for k in KEYS],2)


def templates(raw):
    z = torch.from_numpy(prior(raw,.65,4.))
    scores = [combine(z,'shared',True),combine(z,'shared'),
              combine(torch.from_numpy(prior(raw,.45,8.)),'joint'),
              combine(torch.from_numpy(prior(raw)),'joint')]
    return -torch.stack(scores,2).numpy()


def geometry(c):
    _,raw = local(c)
    return np.concatenate([templates(raw),profiles(raw)],2)


def measured(c,score):
    assert score.shape==(len(c),6,len(RULES))
    new = np.concatenate([geometry(c[i:i+128]) for i in range(0,len(c),128)])
    return np.concatenate([new,score],2)


def select(cols):
    return [LABELS.index(k) for k in cols]
