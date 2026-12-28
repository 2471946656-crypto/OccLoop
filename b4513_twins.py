"""A constructive ambiguity for two finite disks, outside all evaluation banks.

The two motions obey every nominal bound. They differ in which one of the
three intermediate observations is rotated. At each observed time the
exposure samples agree up to time reversal and, at the exit, exchanging
the two visually identical disks. No search, training or held-out inputs.
"""
import math
import numpy as np
from b4513_grid import ROOT, TIMES, V, ERROR, D, A, OMEGA, SLEW, npz, save, digest
from b4513_motion import screen, candidates, exit_mask
from b4513_reference import rescreen
from b4513_bank import setup, render, centers, BODY, unit

RADIUS = .09
PAD = .012
LENGTH = .75-2*PAD
V0 = .90
Q = math.hypot(.75, LENGTH)-.75
INITIAL = V0/Q
SWITCH = PAD+(LENGTH-Q)/2
LAST = (.6828+1.5*.75-math.pi/2)/(.375*LENGTH)
# Each tuple gives a constant signed angular acceleration on [left,right].
SEGMENTS = ((PAD,SWITCH,-INITIAL),(SWITCH,.75-PAD,INITIAL),
            (.75+PAD,.95+PAD,3.),(1.25+PAD,2-PAD,-LAST))
SEED = 451316
WIDTH = .022
PHASE = .27


def angle(t):
    """Integral of the angular rate and the rate itself, continuous at knots."""
    t = np.asarray(t,float)
    theta,rate = np.zeros_like(t),np.zeros_like(t)
    for start,end,k in SEGMENTS:
        dt = np.clip(t-start,0.,end-start)
        theta += k*dt*(t-start-dt/2)
        rate += k*dt
    return theta,rate


def bounds():
    knots = np.unique([p for a,b,_ in SEGMENTS for p in (a,b)])
    # Linear angular speed on each piece. Extremes occur at knots.
    maximum = float(np.max(abs(angle(knots)[1])))
    slew = max(abs(k) for _,_,k in SEGMENTS)
    acc = RADIUS*math.hypot(maximum**2,slew)
    if not (maximum<OMEGA and slew<SLEW and acc<A and RADIUS*maximum<V and 2*RADIUS>D):
        raise ValueError('Invalid physical witness')
    return dict(speed_max=RADIUS*maximum,spacing=2*RADIUS,acceleration_bound=acc,
                rate_max=maximum,slew_max=slew)


def orbit(phi):
    z = RADIUS*unit(PHASE+phi)
    return np.stack([z,-z],axis=-2)


def world(sign,t):
    # Opposite choices of the one untrusted capture, no unobserved motion input.
    faulty = 6 if sign==1 else 7
    rotation = np.zeros(len(TIMES))
    rotation[faulty] = -2*sign*angle(TIMES[faulty])[0]
    if not .60<abs(rotation[faulty])<1.40:
        raise ValueError('Bad rotation')
    physical = orbit(sign*angle(TIMES)[0])
    seen = orbit(sign*angle(t)[0]+rotation[:,None])
    return physical,seen,rotation


def verify():
    envelope = bounds()
    theta,rate = angle(TIMES)
    np.testing.assert_allclose(theta[5:],[0.,.3078,.6828,math.pi/2],atol=1.e-14,rtol=0)
    if WIDTH/2>=PAD:
        raise ValueError('Exposure outside the constant-rate intervals')
    times = TIMES[:,None]+WIDTH*np.array([-.5,0.,.5])
    np.testing.assert_allclose(angle(times)[0],theta[:,None]+rate[:,None]*(times-TIMES[:,None]),
                               rtol=0,atol=2.e-15)
    actual,seen,errors = map(np.stack,zip(world(1,times),world(-1,times)))
    # Before any projection or digitization, opposite worlds have the same
    # points in reversed exposure order, with body labels exchanged at exit.
    reflected = seen[1, :, ::-1].copy()
    reflected[-1] = reflected[-1,:,::-1]
    np.testing.assert_allclose(seen[0],reflected,atol=5.e-16,rtol=0)
    np.testing.assert_allclose(actual[0,4],actual[1,4],atol=1.e-15,rtol=0)
    np.testing.assert_allclose(actual[0,-1],actual[1,-1,::-1],atol=1.e-15,rtol=0)
    ids = np.arange(9)
    jitter = .006*unit(ids)
    with np.load(ROOT/'design.npz') as f:
        hom,_ = setup(SEED,2,True,f['hom'])
    frames = np.stack([render(SEED,row+jitter[:,None,None],ids,np.zeros((2,2)),hom,BODY)
                       for row in seen])
    np.testing.assert_array_equal(frames[0],frames[1])
    xy,valid,split = centers(frames[0],hom)
    aligned = np.stack([actual,actual[:,:,::-1]],axis=2)
    mismatch = np.linalg.norm(xy[None,:,None]-aligned,axis=-1).max(3)
    inlier_error = float(np.max(mismatch.min(2)[errors==0]))
    if not inlier_error<ERROR:
        raise ValueError('A reliable capture violates the center bound')
    assignment = mismatch.argmin(2)
    truth = assignment[:,4]^assignment[:,8]
    np.testing.assert_array_equal(np.sort(truth),[0,1])
    result = screen(xy[None])
    diff,_,usable = rescreen(xy[None])
    np.testing.assert_array_equal(diff,result['cuts'])
    if not (usable[0] and result['unique'][0]):
        raise ValueError('Unusable prefix')
    masks = {k:int(exit_mask(candidates(diff,k),usable)[0]) for k in ('speed','clear','full')}
    if set(masks.values())!={3}:
        raise ValueError('An admissible identity was lost')
    # For each witness, verify the particular assignment that skips its fault.
    routes = []
    for row,err in zip(assignment,errors):
        skip = int(np.flatnonzero(err)[0])
        bits = np.delete(row[5:]^row[4],skip-5)
        index = 8*(skip-5)+int(bits@[4,2,1])
        if diff[0,index]!=0:
            raise ValueError('Reference path lost')
        routes.append(index)
    summary = dict(kind='analytic fixture outside all training and evaluation splits',
                   seed=SEED,times=TIMES.tolist(),width=WIDTH,radius=RADIUS,phase=PHASE,
                   signed_acceleration_segments=SEGMENTS,angle=theta.tolist(),rate=rate.tolist(),
                   bounds=envelope,angle_injection=errors.tolist(),exit_swapped=truth.tolist(),
                   retained_reference_routes=routes,masks=masks,maximum_valid_center_error=inlier_error,
                   captured_stereo_pairs=9,gray_values=int(frames[0].size),
                   differing_gray_values=int(np.count_nonzero(frames[0]!=frames[1])))
    data = dict(actual=actual,samples=seen,rotation=errors,frames=frames,centers=xy,
                valid=valid,split=split,hom=hom,jitter=jitter,times=times,truth=truth,cuts=diff)
    return summary,data


if __name__=='__main__':
    report,arrays = verify()
    npz(ROOT/'twins.npz',**arrays)
    report['sha256'] = digest(ROOT/'twins.npz')
    save(ROOT/'twins.json',report)
    print(report)
