"""B45.17a fresh paired V003 exposures, then frozen pre-reply decisions.

Only this producer can create the camera and conditional-output files.
It never computes identity labels or compares errors.
"""
import argparse
from time import perf_counter
import numpy as np
from b4514_grid import TAPS,pack,unpack
from b4514_bank import integrate
from b4515i_bank import bodies
from b4515k_bank import capture
from b4515m_camera import config,positions,expose
from b4515m_field import strengths,field
from b4517_sensor import frames_before
from b4515h_bank import params
from b4515h_policy import decode,METHODS
import b4517_bank as earlier
from b4517a_core import (ROOT,REFERENCE,REPO,PLAN,RECOVER,ORDER,AXIS,N,SIZE,BLOCKS,LAWS,CODES,
                         FILES,digest,save,dump,load,path,api,same,setup,design_ids,bound)

HISTORY=(*earlier.HISTORY,REFERENCE)
GEOMETRY=['seed','hom','parameters','envelope','width','polarity','actual','rotation','target','jitter']
PREREQ=['b45/reference/recover.py','b45/arrow/design.npz','b45/arrow/model.json',
        'b45/arrow/ties.json','b45/gain/model.json','b45/value/model.json',
        'b4517a_core.py','b4517a_capture.py']


def make_grid(seed,keep):
    def beta(s):
        r=np.random.default_rng([451711,int(s)])
        return r.choice([-1.,1.])*r.uniform(.004,.008)
    with np.load(REPO/'b45/arrow/design.npz') as f:
        hom=f['hom']
    return dict(seed=seed,keep=keep,hom=hom,select=ORDER,times=AXIS,taps=TAPS,
                beta=np.array([beta(s) for s in seed]),slope=np.stack([strengths(s) for s in seed]),
                radiometry=np.stack([config(s) for s in seed]))


def prepare():
    assert len(HISTORY)==27 and digest(ROOT/'plan.md')==PLAN and earlier.LIGHT[0]=='L'
    api()
    params()
    seeds,keep=design_ids()
    sources={}
    for folder in HISTORY:
        file=(folder/'design.npz').resolve()
        sizes={}
        with np.load(file) as f:
            for key in f:
                if 'seed' in key.lower():
                    assert not np.intersect1d(f[key],seeds).size,(file,key)
                    sizes[key]=f[key].size
        # The archival real-trajectory design contains only two boolean inclusion masks.
        if not sizes:
            assert file.parent.name=='trios'
            with np.load(file) as f:
                assert set(f)=={'d1','d2'} and all(v.dtype.kind=='b' for v in f.values())
        sources[file.relative_to(REPO).as_posix()]=dict(sha256=digest(file),fields=sizes)
    assert len(sources)==27
    grid=make_grid(seeds,keep)
    place=ROOT/'design.npz'
    if not place.exists():
        save(place,**grid)
    with np.load(place) as f:
        for k,want in grid.items():
            same(want,f[k])
    dump(ROOT/'setup.json',dict(plan=PLAN,recover=RECOVER,grid=digest(place),history=sources,
         codes=CODES,shards=BLOCKS,policies=METHODS,protocol='B45.17a',
         prerequisites={k:digest(REPO/k) for k in PREREQ}))
    (ROOT/'bank').mkdir(exist_ok=True)
    setup()
    print('B4517A_DESIGN',len(sources),len(seeds),int(keep.sum()),digest(place))


def reversed_tail(r,law):
    # Keep every pose, exposure duration, tap and noise field. The commanded sign
    # is NOT edited. Only the executed linear weights of the post-entry slots flip.
    t=AXIS[:,None]+r['width'][:,None]*TAPS/8
    xyz=bodies(t,law,r['parameters'],r['rotation'])[0]+r['jitter'][None,:,None,None]
    ids=np.tile(np.arange(9),(3,1))
    ids[:,6]=[6,9,10]
    poses=np.concatenate([xyz[:,s] for s in ids])
    actual=r['polarity'][:9].copy()
    actual[5:]*=-1
    y=integrate(int(r['seed']),r['hom'],poses,actual,law.endswith('T'))[1]
    a=y.reshape(3,2,9,2,120,160)
    normal=unpack(r)
    same(a[0,:,:5],normal[:,:5])
    for i in (1,2):
        same(a[i,:,np.arange(9)!=6],a[0,:,np.arange(9)!=6])
    reverse=np.concatenate([a[0,:,5:],a[1,:,6:7],a[2,:,6:7]],axis=1)
    return np.stack([normal[:,5:],reverse])


def render(grid,law):
    data={k:[] for k in GEOMETRY}
    whites,entries,tails=[],[],[]
    for i,s in enumerate(grid['seed']):
        rigs=capture(int(s),law,grid['hom'],grid['beta'][i])
        for k in GEOMETRY:
            data[k].append(rigs[0][k])
        shift=field('T',grid['slope'][i])
        one={k:np.asarray(rigs[0][k])[None] for k in GEOMETRY}
        whites.append(frames_before(one,0,[shift]*4,law))
        xyz=positions(one,0,law)
        entries.append(np.stack([expose(int(s),r['hom'],r['polarity'][4],xyz[None],
                              grid['radiometry'][i],law.endswith('T'),shift)[0,0] for r in rigs]))
        tails.append(np.stack([reversed_tail(r,law) for r in rigs]))
    body={k:np.stack(v) for k,v in data.items()}
    # Tail axes are group, camera state, sign bank, world, source slot, camera, row, col.
    gray=np.stack(tails)
    assert gray.shape==(len(whites),2,2,2,6,2,120,160)
    return dict(**body,white=np.stack(whites),entry=np.stack(entries),**pack(gray),
                beta=grid['beta'],keep=grid['keep'])


def choose(frozen,gray,h,w,p):
    assert gray.shape==(len(h),5,2,120,160) and w.shape==p.shape==(len(h),5)
    z=frozen._plan(gray,h,w,p,'memory_logit48')
    assert np.isin(z[0],(1,2)).all()
    return z[0].astype('i1'),z[1],frozen._normalize(gray,h)


def complete(gray,hom,width,polarity,times,weights):
    # Strict camera-only boundary. No physical flip mask, status or other time grid.
    n=len(gray)
    assert gray.shape==(n,9,2,120,160) and gray.dtype==np.uint8
    assert width.shape==polarity.shape==(n,9) and hom.shape==(n,2,3,3)
    assert times.shape==(9,) and (np.diff(times)>0).all()
    camera=dict(**pack(gray),hom=hom,width=width,polarity=polarity)
    return decode(camera,times,weights)


def predict(raw,weights,frozen):
    n=len(raw['white'])
    clock=np.zeros((n,2),'i1')
    margin=np.zeros((n,2))
    output={}
    visited=np.zeros((n,2,5,2),bool)
    # Prefix calculation cannot access the sparse suffix, even via an array view.
    tails=unpack(raw)
    for rig in range(2):
        first=np.concatenate([raw['white'],raw['entry'][:,rig:rig+1]],axis=1)
        clock[:,rig],margin[:,rig],balanced=choose(frozen,first,raw['hom'],
                                                    raw['width'][:,:5],raw['polarity'][:,:5])
        for t in (1,2):
            rows=np.flatnonzero(clock[:,rig]==t)
            if not len(rows):
                continue
            slots=ORDER[t]
            jobs=np.indices((len(rows),5,2)).reshape(3,-1)
            group,condition,world=rows[jobs[0]],jobs[1],jobs[2]
            for start in range(0,len(group),64):
                s=slice(start,start+64)
                r,c,w=group[s],condition[s],world[s]
                pix=np.empty((len(r),9,2,120,160),'u1')
                pix[:,:5]=balanced[r]
                for z,k in enumerate(slots[5:]):
                    flag=(c==z+1).astype(int)
                    pix[:,5+z]=tails[r,rig,flag,w,k-5]
                result=complete(pix,raw['hom'][r],raw['width'][r][:,slots],
                                raw['polarity'][r][:,slots],AXIS[slots],weights)
                assert not visited[r,rig,c,w].any()
                for name,v in result.items():
                    if name not in output:
                        output[name]=np.empty((*visited.shape,*v.shape[1:]),v.dtype)
                    output[name][r,rig,c,w]=v
                visited[r,rig,c,w]=True
    assert visited.all()
    assert output['policies'].shape==(n,2,5,2,111,2)
    for m in CODES.values():
        assert np.isin(output['policies'][...,METHODS.index(m),:],(0,1)).all()
    return dict(clock=clock,margin=margin,**output)


def subset(grid,sl):
    return {k:(v[sl] if k in ('seed','keep','beta','slope','radiometry') else v)
            for k,v in grid.items()}


def freeze(laws,first,stop):
    if (ROOT/'bound.json').exists():
        raise FileExistsError('Predictions are sealed')
    cfg,grid=setup()
    assert cfg['policies']==METHODS and 0<=first<stop<=BLOCKS
    weights=params()
    frozen=api()
    for law in laws:
        for k in range(first,stop):
            a,b=path(law,k),path(law,k,True)
            start=perf_counter()
            if b.exists() and not a.exists():
                raise FileNotFoundError(a)
            mini=subset(grid,slice(k*SIZE,(k+1)*SIZE))
            if not a.exists():
                save(a,**render(mini,law))
            block=load(a)
            for key in ('seed','keep','beta'):
                same(block[key],mini[key])
            assert block['counts'].shape==(SIZE,2,2,2,6,2)
            if not b.exists():
                save(b,**predict(block,weights,frozen))
            with np.load(b) as f:
                assert f['clock'].shape==(SIZE,2) and f['policies'].shape==(SIZE,2,5,2,111,2)
            print('B4517A_SHARD',law,k,a.stat().st_size,b.stat().st_size,round(perf_counter()-start,3),flush=True)


def seal():
    cfg,grid=setup()
    files=[ROOT/k for k in FILES]
    for law in LAWS:
        for k in range(BLOCKS):
            a,b=path(law,k),path(law,k,True)
            with np.load(a) as raw,np.load(b) as out:
                same(raw['seed'],grid['seed'][k*SIZE:(k+1)*SIZE])
                same(raw['keep'],grid['keep'][k*SIZE:(k+1)*SIZE])
                assert out['clock'].shape==(SIZE,2) and out['policies'].shape==(SIZE,2,5,2,111,2)
                same(out['clock'],1+(out['margin']>=0))
            files+=[a,b]
    assert len(files)==163
    dump(ROOT/'bound.json',dict(codes=CODES,raw_count=80,out_count=80,rows_per_law=N,
         files={f.relative_to(ROOT).as_posix():digest(f) for f in files}))
    print('B4517A_LOCKED',bound()[0])


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','freeze','seal','check'])
    p.add_argument('--law',choices=LAWS)
    p.add_argument('--first',type=int,default=0)
    p.add_argument('--stop',type=int,default=BLOCKS)
    args=p.parse_args()
    if args.action=='prepare':
        prepare()
    elif args.action=='freeze':
        freeze((args.law,) if args.law else LAWS,args.first,args.stop)
    elif args.action=='seal':
        seal()
    else:
        print('B4517A_FROZEN',bound()[0])
