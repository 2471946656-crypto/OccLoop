"""B41 and B42.2 two-view perception, isolated from all simulator dependencies."""

import cv2
import numpy as np
from kernels import P,PERMS

def extract(frames,h,n):
    inv = np.linalg.inv(h)
    centers = np.full((len(frames),n,2),np.nan)
    views = np.zeros((len(frames),2),bool)
    for k,pair in enumerate(frames):
        points = []
        for j,frame in enumerate(pair):
            _,_,stats,xy = cv2.connectedComponentsWithStats(cv2.threshold(frame,54,255,cv2.THRESH_BINARY)[1])
            cand = xy[1:][stats[1:,4]>=5]
            if len(cand)==n:
                views[k,j] = True
                points.append(cv2.perspectiveTransform(cand[:,None],inv[j])[:,0])
        if not points:
            continue
        a = points[0]
        if len(points)==2:
            b = points[1][PERMS[n]]
            a = (a+b[((a-b)**2).sum((1,2)).argmin()])/2
        centers[k] = a[a[:,0].argsort()]
    return centers,views


def split(points):
    if len(points)<12:
        return None
    initial = [points[((points-points.mean(0))**2).sum(1).argmax()]]
    for _ in range(2):
        dist = ((points[:,None]-np.array(initial))**2).sum(2)
        initial.append(points[dist.min(1).argmax()])
    centers = np.array(initial)
    for _ in range(12):
        assign = ((points[:,None]-centers)**2).sum(2).argmin(1)
        if np.bincount(assign,minlength=3).min()<3:
            return None
        new = np.array([points[assign==i].mean(0) for i in range(3)])
        if np.array_equal(new,centers):
            break
        centers = new
    return centers


def recover(pair,h,joint=False):
    clouds = []
    for frame,inv in zip(pair,np.linalg.inv(h)):
        y,x = np.where(frame>54)
        if len(x):
            uv = np.column_stack([x,y]).astype(float)
            clouds.append(cv2.perspectiveTransform(uv[:,None],inv)[:,0])
    if not clouds:
        return np.full((3,2),np.nan)
    objects = [split(np.concatenate(clouds))] if joint else [split(p) for p in clouds]
    good = [x for x in objects if x is not None]
    if not good:
        return np.full((3,2),np.nan)
    a = good[0]
    if len(good)==2:
        b = good[1][P]
        a = (a+b[((a-b)**2).sum((1,2)).argmin()])/2
    return a[a[:,0].argsort()]


def fill(c,frames,h,joint=False):
    z = c.copy()
    for t in np.where(~np.isfinite(c).all((1,2)))[0]:
        z[t] = recover(frames[t],h,joint)
    return z
