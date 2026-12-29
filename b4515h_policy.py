"""B45.15h causal prefix measurements and time-correct decoding of a single chosen clock."""
from contextlib import contextmanager, ExitStack
from unittest.mock import patch
import numpy as np
import b4512_score as controls
import b4513_motion as motion
import b4513_profiles as profiles
import b4514_packets as packets
import b4515f_policy as speed
import b4515g_policy as turns
from b4514_evidence import measure, readings, MOMENTS
from b4515c_policy import policy
from b4515d_policy import inputs
from b4515e_policy import infer
from b4515h_spec import CONTROLLERS

METHODS=turns.METHODS
PIXELS=('counts','index','pixels','hom','polarity','width')


@contextmanager
def time_axis(stamp):
    """Bind time constants only during one serial evaluation. Restore them even on error."""
    if stamp.shape!=(9,) or (np.diff(stamp)<=0).any() or stamp[4]!=0 or stamp[-1]!=2:
        raise ValueError('Need nine increasing camera times')
    with ExitStack() as stack:
        for module in (motion,profiles,packets,speed,turns):
            stack.enter_context(patch.object(module,'TIMES',stamp))
        for module in (motion,controls):
            stack.enter_context(patch.object(module,'OBS',stamp[4:]))
        yield


def select_camera(bank,choose):
    """Extract exactly the indexed stereo frames. No state or grouping metadata passed on."""
    if set(bank)!=set(PIXELS):
        raise ValueError('Camera inputs only')
    shape=bank['counts'].shape
    if len(shape)!=4 or shape[-1]!=2 or len(choose)!=9:
        raise ValueError('Need 9 stereo pairs')
    order=np.arange(np.prod(shape)).reshape(shape)[:,:,choose].ravel()
    counts=bank['counts'].ravel().astype('i8')
    offsets=np.r_[0,np.cumsum(counts)]
    assert offsets[-1]==len(bank['index'])==len(bank['pixels'])
    size=counts[order]
    pos=np.repeat(offsets[order]-np.r_[0,np.cumsum(size[:-1])],size)+np.arange(size.sum())
    return dict(index=bank['index'][pos],pixels=bank['pixels'][pos],counts=size.reshape(-1,9,2),
                hom=np.repeat(bank['hom'],shape[1],axis=0),width=np.repeat(bank['width'][:,choose],shape[1],axis=0),
                polarity=np.repeat(bank['polarity'][:,choose],shape[1],axis=0))


def read(camera):
    if set(camera)!=set(PIXELS):
        raise ValueError('Only the chosen camera packet may enter the estimator')
    n=len(camera['counts'])
    start=0
    rows=[]
    for j in range(0,n,16):
        counts=camera['counts'][j:j+16]
        end=start+int(counts.sum())
        rows.append(measure(counts,camera['index'][start:end],camera['pixels'][start:end],camera['hom'][j:j+16]))
        start=end
    assert start==len(camera['index'])==len(camera['pixels'])
    return dict(width=camera['width'],polarity=camera['polarity'],
                **{k:np.concatenate([r[k] for r in rows]) for k in rows[0]})


def controller(prefix,meter):
    """Last four positions in the nine-slot camera API repeat entry. No post-entry frames."""
    observations=read(prefix)
    z=readings(observations,meter)[:,4,:]
    assert list(MOMENTS)==CONTROLLERS[4:12]
    p=observations['center'][:,3:5]
    v=p[:,:,1]-p[:,:,0]
    phi=np.arctan2(v[:,:,1],v[:,:,0])
    delta=(phi[:,1]-phi[:,0]+np.pi/2)%np.pi-np.pi/2
    rates=np.column_stack([z[:,8],z[:,:8],np.median(z[:,:8],axis=1),delta/.25])
    assert np.isfinite(rates).all()
    choices=1+(abs(rates)>=.40).astype('i1')
    fixed=np.tile([0,1,2],(len(rates),1)).astype('i1')
    return rates,np.column_stack([choices[:,:1],fixed,choices[:,1:]])


def decode(packet,stamp,params):
    """No trigger label, other clock, world, reply or release decision in this API."""
    pair,gate,(model,ties)=params
    with time_axis(stamp):
        measured=read(packet)
        raw=policy(measured,model,ties)
        d={k:v[:,None,None] for k,v in raw.items()}
        d.update(infer(inputs(d),pair,gate))
        d.update(speed.intervene(d['center'],d['cuts'],d['table']))
        d.update(turns.expand(d))
    return {k:v[:,0,0] for k,v in d.items()}
