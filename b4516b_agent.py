"""Synchronized timing limits and decisions. No true clocks or labels cross this interface."""
from functools import lru_cache
import numpy as np
from b4514_evidence import measure,readings
from b4516b_dp import decode_grid,force
from b4516b_duration import Duration,on_records
from b4516b_spec import PLANS,COST,ALPHA,RATE,BURST,WIDTH,JITTER


@lru_cache(None)
def models(name):
    x=[t*5000 for t in PLANS[name][1:]]
    return [Duration(x,e,WIDTH,RATE,ALPHA) for e in [0,JITTER,10000]]


def limits(y,name):
    """Per packet, compute the two exact minimum durations. No duration fitted."""
    outputs=[]
    for m in models(name):
        row=[]
        for z in y:
            f=m.infer(z)['required2']
            assert None not in f
            row.append([*f,on_records(f,BURST)])
        outputs.append(np.array(row,dtype=np.int64))
    result=np.stack(outputs,axis=1)
    assert (np.diff(result[:,:,:2],axis=1)<=0).all()
    return dict(durations2=result[:,:,:2].astype('i4'),masks=result[:,:,2].astype('u1'))


def evaluate(packet,name,lit,model):
    if set(packet)!={'hom','counts','index','pixels','polarity'}:
        raise ValueError('Use one known timing plan and nine stereo pairs')
    n=len(packet['hom'])
    if packet['counts'].shape!=(n,9,2) or packet['polarity'].shape!=(n,9):
        raise ValueError('Expected nine synchronized pairs')
    obs=measure(**{k:packet[k] for k in ('hom','counts','index','pixels')})
    obs.update(polarity=packet['polarity'],width=np.full((n,9),WIDTH/1.e6))
    velocity=readings(obs,model)
    center=obs['center'].copy()
    valid=np.isfinite(center).all((1,2,3))&np.isfinite(velocity).all((1,2))
    if not valid.all():
        # A complete invalid packet is marked as uninformative and charged in the denominator.
        # Constants keep batch axes rectangular; no output inferred from them is retained.
        center[~np.isfinite(center).all((2,3))]=np.array([[-.09,0.],[.09,0.]])
        velocity[~valid]=0.
    grid=PLANS[name]
    naive=decode_grid(center,velocity,grid,lit)
    alpha=ALPHA+RATE*JITTER*1.e-6
    d=(BURST+WIDTH+2*JITTER)//5000+1
    full=decode_grid(center,velocity,grid,lit,alpha,d)
    assert np.array_equal(naive['query'],full['query'])
    time=limits(full['axis'][:,1:],name)
    assert np.array_equal(time['masks'][:,0],naive['feasible'])
    primary=time['masks'][:,1]
    assert (primary&~full['feasible']==0).all()
    clock=force(primary,full['answer'][:,3])
    result=np.concatenate([full['answer'],clock[:,None],naive['answer'][:,[3,4]]],axis=1)
    assert result.shape==(n,len(COST),2)
    if not lit:
        assert (result[:,1:3]==result[:,:1]).all()
    preds=dict(valid=valid,center=center,rate=velocity,axis=full['axis'],query=full['query'],
               outer=full['feasible'],one=full['one'],pairwise=full['pairwise'],
               price=full['scores'],nominal_price=naive['scores'],answer=result,**time)
    for k,v in preds.items():
        if k in ('valid','center','rate','axis'):
            continue
        if k in ('outer','one','pairwise','masks'):
            v[~valid]=3
        elif k=='query':
            v[~valid]=2
        else:
            v[~valid]=0
    return preds
