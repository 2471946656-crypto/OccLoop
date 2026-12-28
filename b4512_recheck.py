"""Reread every image pair, redo paths, verify exclusions and constructive links."""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
import platform

import cv2
import numpy as np
from b41_bank import extract
from b455_fault import check
from b4512_grid import ROOT, LAWS, BLOCKS, OBS, TIMES, ERROR, V, file
from b4512_verify import integers, strict_exclusion, feasible_link, linked, primal


def exact_controls(x):
    """Clear all denominators. Each camera position is an exact dyadic rational."""
    _,ints = integers(x.flat)
    z = np.array(ints,dtype=object).reshape(x.shape)
    tick = np.array([0,3,4,5,8])
    unit,lcm = 12,60
    multiple = 25*unit**2*lcm

    def costs(keep):
        dt = np.diff(tick[keep])
        length = dt[1:]+dt[:-1]
        assert (unit%dt==0).all() and (lcm%length==0).all()
        totals = []
        for bits in product((0,1),repeat=len(keep)-1):
            ids = np.array([[b,1-b] for b in (0,)+bits])
            steps = np.diff(z[:,keep[:,None],ids],axis=1)
            base = ((steps*steps).sum((2,3))*(4*multiple//dt).astype(object)).sum(1)
            changes = np.diff(steps*(unit//dt)[None,:,None,None].astype(object),axis=1)
            extra = ((changes*changes).sum((2,3))*(128*lcm//length).astype(object)).sum(1)
            totals.append(np.stack([base,base+extra],axis=1))
        return np.stack(totals).reshape(-1,2,len(z),2).min(0)

    full = costs(np.arange(5))
    trimmed = np.minimum.reduce([costs(np.delete(np.arange(5),j)) for j in (1,2,3)])
    d = z[:,:,1]-z[:,:,0]
    def flip(i,j):
        return (d[:,i]*d[:,j]).sum(1)<0
    vote = sum((flip(0,j)^flip(j,4)).astype(int) for j in (1,2,3))>=2
    seq = np.logical_xor.reduce([flip(j,j+1) for j in range(4)])
    return np.column_stack([seq,full.argmin(0)[:,1],trimmed.argmin(0),vote]), (
        full[0,:,1]==full[1,:,1]).sum(), (trimmed[0]==trimmed[1]).sum(0)


def direct_assignments(x,t,v,e,reasons,weights,stats):
    """Enumerate both objects. Check every surviving assignment and every cut."""
    masks = np.zeros((len(x),4),'u1')
    for omit in range(1,4):
        keep = np.delete(np.arange(5),omit)
        stamp = t[keep]
        paths = []
        for p in product((0,1),repeat=3):
            ids = np.array([[k,1-k] for k in (0,)+p])
            paths.append(x[:,keep[:,None],ids].transpose(0,2,1,3))
        y = np.stack(paths,axis=1)
        c = slice((omit-1)*8,omit*8)
        cut,w = reasons[:,c],weights[:,c]
        expected = (np.abs(cut)[:,:,None]>[3,6,10,11])|(cut[:,:,None]==0)
        computed = primal(y.reshape(-1,4,2),stamp,np.repeat(v,16),e)
        actual = computed.reshape(len(x),8,2,4).all(2)
        stats['path_comparisons'] += len(x)*8
        stats['path_mismatches'] += int(np.any(actual!=expected,axis=2).sum())
        masks |= actual[:,::2].any(1).astype('u1')+2*actual[:,1::2].any(1).astype('u1')
        for i,j in zip(*np.nonzero(cut)):
            k = int(cut[i,j]<0)
            stats['negative_witnesses'] += 1
            if not strict_exclusion(y[i,j,k],stamp,v[i],e,int(cut[i,j]),w[i,j]):
                stats['unverified_exclusions'] += 1
        i,j = np.nonzero(cut==0)
        if len(i):
            # Slightly smaller measurement disks to find interior certificates.
            # Check each with the original, unchanged bounds in integer arithmetic.
            tracks = y[i,j].reshape(-1,4,2)
            speeds = np.repeat(v[i],2)
            where,links = linked(tracks,stamp,speeds,max(0.,e-1.e-9))
            stats['positive_track_witnesses'] += len(tracks)
            stats['unverified_links'] += sum(1 for z,s,g,ok in zip(tracks,speeds,links,where)
                                             if not ok or not feasible_link(z,stamp,s,e,g))
    return masks


def xy_distance(a,b):
    return np.hypot(*(a-b).transpose(3,0,1,2))


def turn(a,b):
    return np.sum((a[:,0]-a[:,1])*(b[:,0]-b[:,1]),axis=-1)<0


def camera_check(f,law,j,design,stats):
    assert np.array_equal(f['seed'],design[law+'_seed'][j])
    assert np.array_equal(f['keep'],design[law+'_keep'][j]) and f['keep'].sum()==18
    frames,hom = f['frames'],f['hom']
    pairs = [extract(pair,h,2) for pair,h in zip(frames,hom)]
    centers,seen = map(np.stack,zip(*pairs))
    stats['stereo_pairs'] += len(frames)*12
    stats['failed_both_cameras'] += int((~seen.any(2)).sum())
    stats['one_camera'] += int((seen.sum(2)==1).sum())
    assert np.array_equal(seen,f['valid'])
    np.testing.assert_allclose(centers,f['restored'],rtol=0,atol=2.e-14)
    r = f['radius'][:,None]
    v,v0 = f['peak'][:,None],f['approach'][:,None]
    assert ((v>=.14)&(v<=V)&(r>=.083)&(r<=.18)).all()
    assert ((f['width']>=.02)&(f['width']<=.046)).all()
    jitter = np.linalg.norm(f['jitter'],axis=-1)
    assert ((jitter>=.003)&(jitter<=.012)).all()
    assert ((abs(f['fault'])>=.6)&(abs(f['fault'])<=1.4)).all()
    if law=='R':
        assert (v==v0).all() and (f['turn']==3).all()
    else:
        assert ((v0>=.04)&(v0<=.10)).all() and ((f['turn']>=.76)&(f['turn']<=1.24)).all()
    # Alternate expression for the antiderivative of the trapezoidal velocity.
    def g(x):
        return 2.5*(np.maximum(x+.1,0)**2-np.maximum(x-.1,0)**2)
    d = v0*TIMES+(v-v0)*g(TIMES)-2*v*g(TIMES-f['turn'][:,None])
    angle = f['phase'][:,None]+f['sign'][:,None]*d/r
    vector = np.exp(1j*angle)*r
    xy = np.stack([vector.real,vector.imag],-1)
    true = f['center'][:,None,None,:]+np.stack([xy,-xy],axis=2)
    np.testing.assert_allclose(true,f['actual'],rtol=0,atol=3.e-14)
    np.testing.assert_allclose(f['sensed'][:,:9,1]-f['jitter'][:,:,None],true,rtol=0,atol=3.e-14)
    first = centers[:,4:9]
    cases = [first]
    for stale in (False,True):
        for k in (1,2,3):
            alt = first.copy()
            alt[:,k] = first[:,k-1] if stale else centers[:,8+k]
            cases.append(alt)
    return centers[:,:5],np.stack(cases,axis=1).reshape(-1,5,2,2),np.repeat(true[:,4:],7,axis=0)


def old_mask(row,v):
    ans = check(row,OBS,float(v),bad=1,error=ERROR)
    if ans['status']=='unique':
        return 1+int(ans['exit_to_entry'][0])
    return {'ambiguous':3,'infeasible':0}[ans['status']]


def audit_block(f,out,law,j,design,stats):
    prefix,x,true = camera_check(f,law,j,design,stats)
    def col(k):
        z = out[k][j*20:j*20+20]
        return z.reshape(-1,*z.shape[2:])
    assert np.array_equal(out['keep'][j*20:j*20+20],f['keep'])
    assert np.array_equal(out['seed'][j*20:j*20+20],f['seed'])
    valid = np.isfinite(x).all((1,2,3))
    assert np.array_equal(valid,col('valid'))
    steps = []
    for a,b in zip(prefix.transpose(1,0,2,3)[:-1],prefix.transpose(1,0,2,3)[1:]):
        dest = np.where(turn(a,b)[:,None,None],b[:,::-1],b)
        steps.append(np.linalg.norm(a-dest,axis=2).max(1)*4)
    speed = np.repeat(np.max(steps,axis=0),7)
    np.testing.assert_allclose(speed,col('cap')[:,1],rtol=0,atol=3.e-15)
    assert np.all(col('cap')[:,0]==V)
    enter = turn(x[:,0],true[:,0])
    exit_ = turn(x[:,-1],true[:,-1])
    truth = (enter^exit_).astype(int)
    lost = ~np.isfinite(x[:,[0,4]]).all((1,2,3))
    ties = (((x[:,[0,4],0]-x[:,[0,4],1])*
            (true[:,[0,4],0]-true[:,[0,4],1])).sum(2)==0).any(1)
    truth[lost|ties] = -1
    assert np.array_equal(truth,col('truth'))
    assert np.array_equal(ties,col('tied')) and np.array_equal(lost,col('lost'))
    a,b = xy_distance(x,true).max(2),xy_distance(x,true[:,:,::-1]).max(2)
    np.testing.assert_allclose(np.minimum(a,b),col('local_error'),atol=2.e-15,rtol=0)
    inside = (np.minimum(a,b)<=ERROR)
    local = (inside[:,0]&inside[:,4]&(inside[:,1:4].sum(1)>=2)&(truth>=0))
    assert np.array_equal(local,col('paths').any(1))
    ctrl = np.full((len(x),5),-1)
    if valid.any():
        pred,t0,t1 = exact_controls(x[valid])
        ctrl[valid] = pred
        stats['forced_records'] += len(pred)
        stats['integer_paths'] += len(pred)*40
        stats['dp_exact_ties'] += int(t0)
        stats['trim_velocity_exact_ties'] += int(t1[0])
        stats['trim_dp_exact_ties'] += int(t1[1])
    for k,name in enumerate(['seq','dp','trim_velocity','trim_dp','vote']):
        stats[name+'_diff'] += int(np.sum(ctrl[:,k]!=col('controls')[:,k]))
    for c in (0,1):
        caps = col('cap')[:,c]
        speed_ok = caps>=np.repeat(f['peak'],7)
        assert np.array_equal(speed_ok,col('speed_ok')[:,c])
        assert np.array_equal(valid&local&speed_ok,col('premises')[:,c])
        avail = valid&np.isfinite(caps)
        masks = np.full((len(x),4),4)
        if avail.any():
            masks[avail] = direct_assignments(x[avail],OBS,caps[avail],ERROR,
                                col('reasons')[avail,c],col('weights')[avail,c],stats)
            old = [old_mask(z,v) for z,v in zip(x[avail],caps[avail])]
            stats['old_checks'] += len(old)
            stats['old_disagreements'] += int(np.sum(old!=masks[avail,0]))
        stats['mask_disagreements'] += int((masks!=col('masks')[:,c]).sum())
        forced = np.where((masks==1)|(masks==2),masks-1,col('controls')[:,3:4])
        assert np.array_equal(forced,col('forced')[:,c])


def check_counts(data,report):
    """Reconstruct every published subset and gains directly from stored decisions."""
    for part,keep in [('release',data['keep']),('all',np.ones_like(data['keep']))]:
        for name,table in report[part].items():
            ids = [list(data['cases']).index(s) for s in table['cases']]
            y = data['truth'][keep][:,ids]
            dp = data['controls'][keep][:,ids,3]
            fail = (dp!=y)|(y<0)
            assert table['n']==y.size and table['groups']==len(y)
            for k,key in enumerate(['sequential','dp','trim_speed','trim_dp','vote']):
                x = data['controls'][keep][:,ids,k]
                err = (x!=y)|(y<0)
                row = table['controls'][key]
                assert err.sum(0).tolist()==row['by_case'] and err.any(1).sum()==row['any']
            for c,mode in enumerate(['declared','prefix']):
                a = table[mode]
                pre = data['premises'][keep][:,ids,c]
                z = data['masks'][keep][:,ids,c]
                correct = (z==y[:,:,None]+1)&(y[:,:,None]>=0)
                assert pre.sum()==a['premises']
                for k,key in enumerate(['adjacent','pairs','triples','joint']):
                    b = a['rules'][key]
                    decision = z[:,:,k]
                    errors = np.isin(decision,[1,2])&~correct[:,:,k]&(y>=0)
                    for scope,filter_ in [('total',np.ones_like(pre)),('qualified',pre),('outside',~pre)]:
                        assert (filter_&correct[:,:,k]).sum()==b[scope]['correct']
                        assert (filter_&errors).sum()==b[scope]['wrong']
                        assert (filter_&(decision==3)).sum()==b[scope]['ambiguous']
                        assert (filter_&(decision==0)).sum()==b[scope]['empty']
                    forced = data['forced'][keep][:,ids,c,k]
                    wrong = (forced!=y)|(y<0)
                    assert wrong.any(1).sum()==b['forced']['any']
                    assert wrong.sum(0).tolist()==b['forced']['by_case']
                    assert (wrong&~fail).sum()==b['forced']['harmed']
                    assert (~wrong&fail).sum()==b['forced']['helped']
                    if k<3:
                        gain = pre&correct[:,:,3]&~correct[:,:,k]
                        assert gain.sum()==a['gain'][key]['cases']
                        assert data['seed'][keep][gain.any(1)].tolist()==a['gain'][key]['group_ids']


def main():
    with np.load(ROOT/'design.npz') as f:
        design = dict(f)
    assert np.array_equal(design['times'],TIMES) and np.array_equal(OBS,[0,.75,1,1.25,2])
    assert ERROR==.020 and V==.16
    report = json.loads((ROOT/'results.json').read_text())
    audits = {}
    for law in LAWS:
        with np.load(ROOT/f'{law}.npz') as f:
            out = dict(f)
        stats = Counter(unverified_exclusions=0,unverified_links=0)
        for j in range(BLOCKS):
            with np.load(file(law,j)) as f:
                audit_block(dict(f),out,law,j,design,stats)
        check_counts(dict(**out,cases=design['cases']),report['studies'][law])
        print(law,stats,flush=True)
        audits[law] = dict(stats)
    files = [ROOT/'design.npz',ROOT/'results.json']+[ROOT/f'{law}.npz' for law in LAWS]
    files += [file(law,j) for law in LAWS for j in range(BLOCKS)]
    manifest = {p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest() for p in files}
    result = dict(python=platform.python_version(),numpy=np.__version__,opencv=cv2.__version__,
                  audits=audits,sha256=manifest)
    (ROOT/'recheck.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8',newline='\n')


if __name__=='__main__':
    main()
