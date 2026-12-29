"""B45.15m matched entry exposure bank. No access to held-out utilities during scheduling."""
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
import b4515l_bank as prior
from b4515l_policy import apply,NAMES
from b4515l_edge import instrument as plain
from b4515m_develop import ARMS,CAL,DEVFILE,PILOT
from b4515m_edge import instrument,correct
from b4515m_camera import config,positions,expose,NAMES as LIGHT
from b4515m_field import strengths,field
from b4515m_spec import (ROOT,PRIOR,PREV,FIT,L_FIT,N,SHARD,STATES,LAWS,TYPES,CONDITIONS,
                         EXPOSURE,WHOLE,MAIN,SAME,METHODS,ACTIVE,CHOICES,ALL,SELECT,
                         bank,potential,digest,load)

HISTORY=(*prior.HISTORY,PRIOR)
BOUND=ROOT/'bound.json'
same=np.testing.assert_array_equal


def design():
    models()
    def perm(k):
        return np.stack([np.random.default_rng([451630,k,b]).permutation(20) for b in range(N//20)])
    with np.load(PREVIOUS/'design.npz') as f:
        g=dict(hom=f['hom'],stamps=ALL,select=SELECT,taps=TAPS)
    g['seed']=(1466600000+100*np.arange(N//20)[:,None]+perm(1)).ravel()
    g['keep']=perm(2).ravel()<18
    def offset(s):
        rng=np.random.default_rng([451632,int(s)])
        return rng.choice([-1.,1.])*rng.uniform(.004,.008)
    g['beta']=np.array([offset(s) for s in g['seed']])
    assert len(np.unique(g['seed']))==N and (g['keep'].reshape(-1,20).sum(1)==18).all()
    g['radiometry']=np.stack([config(s) for s in g['seed']])
    g['slope']=np.stack([strengths(s) for s in g['seed']])
    assert len(HISTORY)==23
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
    for j,rows in enumerate(zip(*pair)):
        rig=stack(rows)
        entry=[]
        for i,h in enumerate(rig['hom']):
            pos=positions(rig,i,law)
            light=lambda f:expose(int(seed[i]),h,rig['polarity'][i,4],pos[None],
                                   g['radiometry'][sl][i],law.endswith('T'),
                                   field(f,g['slope'][sl][i]))[:,0]
            entry.append(np.stack([light(f) for f in TYPES]))
        rig['color']=np.stack(entry)
        data.append(rig)
    first,second=data
    add={'shift_'+k:second[k] for k in (*legacy.SPARSE,'color')}
    return dict(**first,**add,beta=beta,keep=g['keep'][sl])


def camera(raw,state,kind,arm):
    """Select one raw Bayer observation. No true color gain, pose switch, or warp label."""
    if arm not in LIGHT:
        raise ValueError('Unknown mode')
    x=legacy.camera(raw,state)
    key='shift_color' if STATES[state][1] else 'color'
    gray=image_rows(x)
    entry=raw[key][:,TYPES.index(kind),LIGHT.index(arm)]
    gray[:,:,4]=entry.reshape(len(gray),1,2,19200)
    x.update(pack(gray.reshape(*gray.shape[:-1],120,160)))
    assert set(x)==set(PIXELS)
    return x


def calibrated():
    if digest(CAL)!=FIT or digest(prior.CAL)!=L_FIT:
        raise ValueError('The development fit has changed')
    doc=load(CAL)
    assert doc['advance'] and doc['parent']==L_FIT and doc['meter']==FROZEN
    assert doc['names']==NAMES and doc['arms']==ARMS
    for k,v in doc['sha256'].items():
        assert digest(ROOT/k)==v
    return doc['models'],legacy.calibrated(PREV)


def score_columns(obs,model):
    return dict(zip(NAMES,apply(obs,model)['margins'].T,strict=True))


def schedule(x,meta,arm,locked,meter):
    """Only five image pairs. Produce decisions as margins, plus the balanced entry for DP."""
    if x.shape!=(len(x),5,2,120,160) or set(meta)!={'polarity','width','hom'}:
        raise ValueError('Five image pairs and nominal metadata only')
    balanced,gain=correct(x,meta)
    if arm=='U':
        t=instrument(balanced,meta,meter)
        return score_columns(t,locked[0]['U_shared'])['logit48'],gain,balanced[:,4]
    raw=plain(x,meta,meter)
    adjusted=plain(balanced,meta,meter)
    same(raw['b'],adjusted['b'])
    raw_score=score_columns(raw,locked[0][arm+'_raw'])
    balance_score=score_columns(adjusted,locked[0][arm+'_balance'])
    if arm=='W':
        obs=legacy.instrument(balanced,meta,meter)
        same(obs['b'],raw['b'])
        hist=legacy.schedule(obs,*locked[1])
        columns=[raw_score['between16'],balance_score['between16']]
        columns.extend(hist['margins'][:,old.ACTIVE.index(k)-3] for k in WHOLE[2:])
    elif arm=='L':
        measured=instrument(balanced,meta,meter)
        same(measured['b'],adjusted['b'])
        same(measured['between'],adjusted['between'])
        common=score_columns(measured,locked[0]['L_shared'])
        columns=[common['logit48'],raw_score['logit48'],balance_score['logit48']]
        columns.extend(common[k.removeprefix('shared_')] for k in SAME[2:])
    else:
        raise ValueError('Unknown sensor code')
    margins=np.column_stack(columns)
    assert np.isfinite(margins).all() and margins.shape==(len(x),len(ACTIVE[arm])-3)
    return margins,gain,balanced[:,4]


def predict(packet,arm,weights,locked):
    if set(packet)!=set(PIXELS):
        raise ValueError('Camera input only')
    x,meta=extract(packet)
    m,g,entry=schedule(x,meta,arm,locked,weights[2][0]['meter'])
    if arm=='U':
        return dict(flat_margin=m,flat_gain=g)
    choices=np.column_stack([np.broadcast_to(np.arange(3,dtype='i1'),(len(x),3)),1+(m>=0).astype('i1')])
    images=image_rows(packet)
    images[:,:,4]=entry.reshape(len(x),1,2,19200)
    packet={**packet,**pack(images.reshape(*images.shape[:-1],120,160))}
    answers=decode(packet,weights)
    assert METHODS==OLD
    old_choices=answers.pop('choices')
    same(old_choices[:,0],old_choices[:,1])
    return dict(**answers,original=old_choices,margins=m,channel_gain=g,choices=choices)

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
                for key in ('seed','keep','beta'):
                    same(f[key],g[key][sl])
                for prefix in ('','shift_'):
                    counts=f[prefix+'counts']
                    assert counts.shape==(SHARD,2,11,2)
                    assert counts.sum()==len(f[prefix+'index'])==len(f[prefix+'pixels'])
                    assert f[prefix+'color'].shape==(SHARD,3,3,2,120,160)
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
                        assert f['channel_gain'].shape==(N,2,3)
                        if arm=='L':
                            assert f['flat_margin'].shape==(N,)
                    files.append(path)
                    print(key,'frozen',flush=True)
    save(BOUND,dict(meter=FROZEN,gate=ORIGINAL,pair=PAIR,legacy=PREV,clocks=CHOICES,
                    methods=METHODS,conditions=CONDITIONS,states=list(STATES),fields=TYPES,
                    sha256={p.relative_to(ROOT).as_posix():digest(p) for p in files}))


def verify():
    v=load(BOUND)
    assert v['clocks']==CHOICES and v['methods']==METHODS and v['states']==list(STATES)
    assert v['meter']==FROZEN and v['gate']==ORIGINAL and v['pair']==PAIR and v['legacy']==PREV
    assert v['conditions']==CONDITIONS and v['fields']==TYPES and len(v['sha256'])==148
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
