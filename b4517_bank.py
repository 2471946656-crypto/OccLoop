"""B45.17. Acquire matched counterfactuals. Past Bayer data include no post-entry information."""
import sys
import numpy as np
from b4514_grid import pack,TAPS
from b4515_grid import models,FROZEN,PREVIOUS,npz,save
from b4515e_fit import ORIGINAL
from b4515g_bank import PAIR
from b4515h_bank import stack,params,PIXELS,METHODS as OLD,predict as decode
from b4515h_score import image_rows
from b4515i_bank import extract
import b4515k_bank as legacy
import b4515k_spec as old
from b4515l_policy import apply,NAMES
from b4515m_camera import config,positions,expose,NAMES as LIGHT
from b4515m_field import strengths,field
from b4516b_bank import HISTORY as PAST
from b4517_develop import ARMS,CAL,ARCHIVE as DEVFILE,TRIALS as PILOT,FIELDS
from b4517_memory import OPTIONS,balance,observe
from b4517_sensor import frames_before
from b4517_spec import (ROOT,PREV,FIT,PARENT,N,SHARD,STATES,LAWS,TYPES,CONDITIONS,ROUTE,
                        EXPOSURE,WHOLE,MAIN,SAME,METHODS,ACTIVE,CHOICES,ALL,SELECT,
                        bank,potential,digest,load)

HISTORY=tuple(ROOT.parent/k for k in (*PAST,'duration/trial'))
BOUND=ROOT/'bound.json'
same=np.testing.assert_array_equal


def design():
    models()
    def perm(k):
        return np.stack([np.random.default_rng([451710,k,b]).permutation(20) for b in range(N//20)])
    with np.load(PREVIOUS/'design.npz') as f:
        g=dict(hom=f['hom'],stamps=ALL,select=SELECT,taps=TAPS)
    g['seed']=(1471700000+100*np.arange(N//20)[:,None]+perm(1)).ravel()
    g['keep']=perm(2).ravel()<18
    def offset(s):
        rng=np.random.default_rng([451711,int(s)])
        return rng.choice([-1.,1.])*rng.uniform(.004,.008)
    g['beta']=np.array([offset(s) for s in g['seed']])
    assert len(np.unique(g['seed']))==N and (g['keep'].reshape(-1,20).sum(1)==18).all()
    g['radiometry']=np.stack([config(s) for s in g['seed']])
    g['slope']=np.stack([strengths(s) for s in g['seed']])
    g['lens']=np.array([np.random.default_rng([451712,int(s)]).integers(2) for s in g['seed']])
    assert len(HISTORY)==26
    for folder in HISTORY:
        with np.load(folder/'design.npz') as f:
            for name in f:
                if 'seed' in name.lower() and np.intersect1d(g['seed'],f[name]).size:
                    raise ValueError('Historical ID',folder,name)
    return g


def checked():
    g=design()
    with np.load(ROOT/'design.npz') as f:
        assert set(f)==set(g)
        for key,v in g.items():
            np.testing.assert_array_equal(v,f[key])
    return g


def render(g,sl,law):
    seed=g['seed'][sl]
    beta=g['beta'][sl]
    pair=[legacy.capture(int(s),law,g['hom'],b) for s,b in zip(seed,beta,strict=True)]
    data=[]
    for j,rows in enumerate(zip(*pair,strict=True)):
        rig=stack(rows)
        entry=[]
        white=[]
        for i,h in enumerate(rig['hom']):
            pos=positions(rig,i,law)
            u=field('T',g['slope'][sl][i])
            light=lambda v:expose(int(seed[i]),h,rig['polarity'][i,4],pos[None],
                                   g['radiometry'][sl][i],law.endswith('T'),v)[:,0]
            # G and T are the only two distinct entry patterns.
            entry.append(np.stack([light(None),light(u)]))
            if j==0:
                # C and J share the same pre-entry camera pose.
                white.append(np.stack([frames_before(rig,i,[v]*4,law) for v in (None,u,-u)]))
        rig['color']=np.stack(entry)
        if j==0:
            rig['white']=np.stack(white)
        data.append(rig)
    first,second=data
    add={'shift_'+k:second[k] for k in (*legacy.SPARSE,'color')}
    return dict(**first,**add,beta=beta,keep=g['keep'][sl],lens=g['lens'][sl])


def history(raw,kind):
    w=raw['white']
    if kind in FIELDS:
        return w[:,FIELDS.index(kind)]
    if kind!='H':
        raise ValueError('Unknown history')
    switch=np.arange(2)==raw['lens'][:,None]
    return np.where(switch[:,None,:,None,None],w[:,2],w[:,1])


def camera(raw,state,kind,arm):
    """Build one acquisition. The field label and the switch bit never enter inference."""
    if arm not in LIGHT or state not in STATES:
        raise ValueError('Unknown mode or camera')
    # The same raw history and entry are shared by both hidden worlds.
    source='shift_' if STATES[state][1] else ''
    gray=image_rows({name:raw[source+name] for name in legacy.SPARSE})
    n=len(gray)
    entry=raw[source+'color'][:,int(kind!='G'),LIGHT.index(arm)]
    gray[:,:,:4]=history(raw,kind).reshape(n,1,4,2,19200)
    gray[:,:,4]=entry.reshape(n,1,2,19200)
    return dict(**pack(gray.reshape(*gray.shape[:-1],120,160)),
                **{k:raw[k] for k in ('hom','width','polarity')})


def calibrated():
    if digest(CAL)!=FIT:
        raise ValueError('The development fit has changed')
    doc=load(CAL)
    assert doc['gate']['advance']==ROUTE and doc['parent']==PARENT and doc['meter']==FROZEN
    assert doc['rules']==NAMES and doc['arms']==ARMS and doc['fields']==FIELDS
    assert len(doc['sha256'])==10
    for k,v in doc['sha256'].items():
        assert digest(ROOT/k)==v
    return doc['fitted'],legacy.calibrated(PREV)


def score_columns(obs,model):
    return dict(zip(NAMES,apply(obs,model)['margins'].T,strict=True))


def schedule(x,meta,arm,locked,meter,diagnostic=None):
    """Return only causal scheduling scores and balanced images. No law or field selector."""
    balanced,gain=balance(x,meta)
    evidence,_=observe(balanced,meta,meter,diagnostic if arm=='L' else None)
    if arm=='U':
        z=score_columns(evidence['paired'],locked[0]['U'])['logit48']
        return z,gain,balanced
    if arm=='W':
        ours=score_columns(evidence['current'],locked[0]['W'])
        obs=legacy.instrument(balanced,meta,meter)
        np.testing.assert_allclose(obs['b'],evidence['current']['b'],atol=1.e-12,rtol=0.)
        hist=legacy.schedule(obs,*locked[1])
        columns=[ours['between16'],ours['logit48']]
        columns.extend(hist['margins'][:,old.ACTIVE.index(k)-3] for k in WHOLE[2:])
    elif arm=='L':
        row={k:score_columns(evidence[k],locked[0][k]) for k in OPTIONS}
        columns=[row[method][rule] for method,rule in
                 (name.rsplit('_',1) for name in [MAIN,*SAME])]
    else:
        raise ValueError('Unknown sensor code')
    margins=np.column_stack(columns)
    assert np.isfinite(margins).all() and margins.shape==(len(x),len(ACTIVE[arm])-3)
    return margins,gain,balanced


def predict(packet,arm,weights,locked):
    if set(packet)!=set(PIXELS):
        raise ValueError('Camera input only')
    x,meta=extract(packet)
    diagnostic={}
    m,g,entry=schedule(x,meta,arm,locked,weights[2][0]['meter'],diagnostic)
    if arm=='U':
        return dict(flat_margin=m,flat_gain=g)
    choices=np.column_stack([np.broadcast_to(np.arange(3,dtype='i1'),(len(x),3)),1+(m>=0).astype('i1')])
    images=image_rows(packet)
    images[:,:,:5]=entry.reshape(len(x),1,5,2,19200)
    packet={**packet,**pack(images.reshape(*images.shape[:-1],120,160))}
    answers=decode(packet,weights)
    assert METHODS==OLD
    old_choices=answers.pop('choices')
    same(old_choices[:,0],old_choices[:,1])
    return dict(**answers,**diagnostic,original=old_choices,margins=m,channel_gain=g,choices=choices)


def freeze():
    if BOUND.exists():
        raise FileExistsError('Bound outcomes')
    g=checked()
    locked=calibrated()
    weights=params()
    files=[CAL,PILOT,DEVFILE,ROOT/'design.npz']
    (ROOT/'bank').mkdir(exist_ok=True)
    for law in LAWS:
        for j in range(N//SHARD):
            path=bank(law,j)
            sl=slice(SHARD*j,SHARD*(j+1))
            if not path.exists():
                raw=render(g,sl,law)
                npz(path,**raw)
                del raw
            with np.load(path) as f:
                assert f['white'].shape==(SHARD,3,4,2,120,160)
                for key in ('seed','keep','beta','lens'):
                    same(f[key],g[key][sl])
                for prefix in ('','shift_'):
                    counts=f[prefix+'counts']
                    assert counts.shape==(SHARD,2,11,2)
                    assert counts.sum()==len(f[prefix+'index'])==len(f[prefix+'pixels'])
                    assert f[prefix+'color'].shape==(SHARD,2,3,2,120,160)
            files.append(path)
        print(law,'all entry modes acquired',flush=True)
        for code in TYPES:
            for state in STATES:
                for arm in EXPOSURE:
                    key=law+code+state+arm
                    path=potential(key)
                    if not path.exists():
                        rows=[]
                        for j in range(N//SHARD):
                            with np.load(bank(law,j)) as f:
                                packet=camera(f,state,code,arm)
                                pred=predict(packet,arm,weights,locked)
                                del packet
                                if arm=='L':
                                    control=camera(f,state,code,'U')
                                    pred.update(predict(control,'U',weights,locked))
                                    del control
                                rows.append(pred)
                        npz(path,**legacy.stack_data(rows))
                        del rows
                    with np.load(path) as f:
                        assert f['policies'].shape==(N,3,2,len(METHODS),2)
                        assert f['choices'].shape==(N,len(ACTIVE[arm]))
                        assert f['margins'].shape==(N,len(ACTIVE[arm])-3)
                        assert f['channel_gain'].shape==(N,5,2,3)
                        if arm=='L':
                            assert f['flat_margin'].shape==(N,)
                            assert f['calibration_sign'].shape==(N,2,8,3)
                    files.append(path)
                    print(key,'frozen',flush=True)
    save(BOUND,dict(meter=FROZEN,gate=ORIGINAL,pair=PAIR,legacy=PREV,clocks=CHOICES,
                    methods=METHODS,conditions=CONDITIONS,states=list(STATES),fields=TYPES,
                    sha256={p.relative_to(ROOT).as_posix():digest(p) for p in files}))


def verify():
    v=load(BOUND)
    assert v['clocks']==CHOICES and v['methods']==METHODS and v['states']==list(STATES)
    assert v['meter']==FROZEN and v['gate']==ORIGINAL and v['pair']==PAIR and v['legacy']==PREV
    assert v['conditions']==CONDITIONS and v['fields']==TYPES and len(v['sha256'])==164
    for k,h in v['sha256'].items():
        assert digest(ROOT/k)==h
    calibrated()
    return digest(BOUND)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Use assertions')
    if sys.argv[1:]==['design']:
        path=ROOT/'design.npz'
        if not path.exists():
            npz(path,**design())
        g=checked()
        print(digest(path),len(g['seed']),g['keep'].sum(),len(HISTORY))
    elif sys.argv[1:]==['freeze']:
        freeze()
        print(verify())
    else:
        raise SystemExit('Specify design or freeze')
