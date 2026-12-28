"""Necessary kinematic tests. Times enter in chronological order only."""
import numpy as np
from b31_scene import PERM,RADIUS
from b32_bank import GRID,ROOT

STATIC = {'none':[], 'one':[4], 'two':[2,6], 'three':[2,4,6],
          'five':[0,2,4,6,8], 'seven':[0,1,2,4,6,7,8], 'nine':list(range(9))}
INV = np.array([np.where((PERM==p.argsort()).all(1))[0][0] for p in PERM])
SPEED,ACC = 1.65,8.
FULL,PARTIAL = .007,.016


def schedule(x,name):
    n = len(x)
    if name in STATIC:
        return np.tile(np.array(STATIC[name],int),(n,1))
    assert name=='active'
    # No frames beyond tick 2 have been acquired.
    first = x[:,0]
    alternatives = x[:,2][:,PERM]
    cost = ((alternatives-first[:,None])**2).sum((2,3))
    latest = alternatives[np.arange(n),cost.argmin(1)]
    ticks = np.array([4,3,5])
    guess = latest[:,None]+(latest-first)[:,None]*((ticks-2)/2)[None,:,None,None]
    dist = ((guess-np.roll(guess,1,axis=2))**2).sum(-1).min(2)
    plan = np.tile([0,2,4,6,8],(n,1))
    plan[:,2] = ticks[dist.argmin(1)]
    return plan


def edges(x,y,dt,e0,e1,clearance=True):
    # Axis order: sample, previous permutation, next permutation, object, spatial coordinate.
    start = x[:,PERM][:,:,None]
    end = y[:,PERM][:,None]
    delta = end-start
    slack = e0+e1
    valid = ((delta**2).sum(-1)<=(SPEED*dt+slack)**2)&(delta[...,1]>=-slack)
    if clearance:
        # At the closest point of each relative chord, a bounded-acceleration
        # curve differs by <= A dt^2 u(1-u)/2 per object, plus center uncertainty.
        rel = start-np.roll(start,1,axis=3)
        change = delta-np.roll(delta,1,axis=3)
        u = np.clip(-(rel*change).sum(-1)/np.maximum((change**2).sum(-1),1e-15),0,1)
        sep = ((rel+change*u[...,None])**2).sum(-1)
        extra = ACC*dt**2*u*(1-u)+2*((1-u)*e0+u*e1)
        valid &= sep>=np.maximum(2*RADIUS-extra,0)**2
    return valid.all(-1),delta/dt


def propagate(sequence,times,errors,exit_index,accel=True,clearance=True):
    n = len(sequence)
    reach = np.zeros((n,6,6),bool)
    reach[:,0,0] = True
    prev = None
    history = []
    for j in range(1,len(times)):
        dt = times[j]-times[j-1]
        e0,e1 = errors[j-1:j+1]
        valid,vel = edges(sequence[:,j-1],sequence[:,j],dt,e0,e1,clearance)
        if j>exit_index:
            valid &= np.eye(6,dtype=bool)
        if j==1:
            reach &= valid
        elif not accel:
            reach = reach.any(1)[:,:,None]&valid
        else:
            # Adjacent secant slopes differ by at most A times the distance
            # between interval midpoints, plus both velocity error radii.
            limit = ACC*(dt+last_dt)/2+(errors[j-2]+e0)/last_dt+(e0+e1)/dt
            nxt = np.zeros_like(reach)
            for mid in range(6):
                ids,old = np.where(reach[:,:,mid])
                if not len(ids):
                    continue
                dif = vel[ids,mid]-prev[ids,old,mid,None]
                ok = ((dif**2).sum(-1)<=limit**2).all(-1)&valid[ids,mid]
                np.logical_or.at(nxt[:,mid],ids,ok)
            reach = nxt
        if j>=exit_index:
            # DP maps entry indices to current indices. B31 labels map exit to entry.
            history.append(reach.any(1)[:,INV])
        prev,last_dt = vel,dt
    return np.stack(history,1)


def filter_paths(observed,x,plan,accel=True,clearance=True,scale=1.):
    # The two pre-occlusion and five post-occlusion positions are in camera-plane
    # world coordinates. Only explicitly requested interior positions enter the DP.
    outer = observed[...,0:2].mean(2)
    result = np.zeros((len(x),5,6),bool)
    for ticks in np.unique(plan,axis=0):
        rows = np.where((plan==ticks).all(1))[0]
        times = np.r_[-.3,-.2,GRID[ticks],1.2,1.3,1.4,1.5,1.6]
        errors = np.full(len(times),FULL)
        errors[[1,-5]] = PARTIAL
        for start in range(0,len(rows),150):
            i = rows[start:start+150]
            seq = np.concatenate([outer[i,3:5],x[i[:,None],ticks],outer[i,5:]],1)
            result[i] = propagate(seq,times,errors*scale,len(times)-5,accel,clearance)
    return result


def read(s):
    with np.load(ROOT/f'tracks{s}.npz') as d:
        observed = d['observed']
    return observed,np.load(ROOT/f'points{s}.npz')['centers']
