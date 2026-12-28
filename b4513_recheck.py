"""Independent camera, path, identity and paired-outcome audit of locked B45.13."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import platform

import cv2
import numpy as np
from b4512_recheck import exact_controls
from b4513_reference import rescreen,recompute,T,BITS

ROOT = Path('b45/turns')
LAWS = 'RBUXS'
RULES = [1,3,5,9,23,11,13,31]


def read_centers(images,hom):
    """Recompute the per-camera centers. Use a dot product for stereo matching."""
    raw = np.full((len(images),2,2),np.nan)
    valid = np.zeros((len(images),2),bool)
    for i,frames in enumerate(images):
        q = []
        for j,(im,h) in enumerate(zip(frames,hom)):
            _,_,features,center = cv2.connectedComponentsWithStats((im>54).astype('u1'))
            z = center[1:][features[1:,4]>4]
            if len(z)==2:
                valid[i,j] = True
                p = np.column_stack([z,np.ones(2)])@np.linalg.inv(h).T
                q.append(p[:,:2]/p[:,2,None])
        if not q:
            for im,h in zip(frames,hom):
                y,x = np.nonzero(im>54)
                if len(x)<10:
                    continue
                p = np.column_stack([x,y,np.ones(len(x))])@np.linalg.inv(h).T
                z = p[:,:2]/p[:,2,None]
                centered = z-z.mean(0)
                axis = np.linalg.svd(centered,full_matrices=False)[2][0]
                label = (centered@axis>0).astype(int)
                for _ in range(8):
                    if min(label.sum(),len(x)-label.sum())<5:
                        break
                    centers = np.array([z[label==bit].mean(0) for bit in (0,1)])
                    new = ((z[:,None]-centers)**2).sum(-1).argmin(1)
                    if np.array_equal(new,label):
                        q.append(centers)
                        break
                    label = new
        if q:
            a = q[0]
            if len(q)>1:
                b = q[1]
                a = (a+(b[::-1] if (a[1]-a[0])@(b[1]-b[0])<0 else b))*.5
            raw[i] = a[np.argsort(a[:,0])]
    return raw,valid


def truth_geometry(f,law):
    """Separate complex representation and integrated trapezoidal velocity."""
    v,r,sign = (f[k][:,None] for k in ('speed','radius','sign'))
    t = T[None]
    orient = np.exp(1j*f['phase'][:,None])
    if law=='X':
        p = sign*v*(t-f['turn'][:,None])+1j*r
    elif law=='U':
        w,nu,offset,a = [f[k][:,None] for k in ('weight','freq','offset','aspect')]
        arc = w*t+(1-w)*2/nu*np.sin(.5*nu*t)*np.cos(.5*nu*t+offset)
        phi = f['orbit'][:,None]+sign*v*arc/(a*r)
        p = r*(np.cos(phi)+1j*a*np.sin(phi))
    else:
        def g(x,h):
            return (np.maximum(x+h,0)**2-np.maximum(x-h,0)**2)/(4*h)
        v0 = f['approach'][:,None]
        travel = t*v0+(v-v0)*g(t,.24)-2*v*g(t-f['turn'][:,None],f['half'][:,None])
        p = r*np.exp(1j*sign*travel/r)
    p = orient*p
    xy = np.stack([p.real,p.imag],axis=-1)
    center = f['center'][:,None]+f['drift'][:,None]*T[None,:,None]
    actual = np.stack([center+xy,center-xy],axis=2)
    np.testing.assert_allclose(actual,f['actual'],rtol=0,atol=4.e-14)
    np.testing.assert_allclose(f['sensed'][:,:9,1]-f['jitter'][:,:,None],actual,rtol=0,atol=4.e-14)
    assert np.max(np.linalg.norm(f['drift'],axis=1))<=.007
    assert (r>=.09).all() and (r<=.165).all() and (v>=.136).all() and (v<=.150).all()
    assert np.allclose(np.linalg.norm(f['body'],axis=1),.07)
    assert ((f['width']>=.020)&(f['width']<=.046)).all()
    assert ((abs(f['fault'])>=.60)&(abs(f['fault'])<=1.40)).all()
    if law=='U':
        assert (a>=1.05).all() and (a<=1.13).all()
        assert (w>=.45).all() and (w<=.77).all() and (nu<=1.75).all()
    if law=='B':
        assert (f['turn']>=.83).all() and (f['turn']<=1.17).all()
        assert (v0>=.04).all() and (v0<=.10).all() and (f['half']==.54).all()
    if law in ('R','S'):
        assert (v0==v).all()
        assert (f['half']==(.04 if law=='S' else .54)).all()
    return actual


def cases(x):
    result = [x[:,:9]]
    for stale in (0,1):
        for j in (5,6,7):
            b = x[:,:9].copy()
            b[:,j] = x[:,j-1 if stale else j+4]
            result.append(b)
    return np.stack(result,axis=1).reshape(-1,9,2,2)


def reference(raw,actual):
    a = np.repeat(actual,7,axis=0)
    c = ((raw[:,:,1]-raw[:,:,0])*(a[:,:,1]-a[:,:,0])).sum(2)
    assert np.isfinite(c).all() and (c[:,[4,8]]!=0).all()
    entry = c[:,4]<0
    answer = entry^(c[:,8]<0)
    paths = []
    for skip in (5,6,7):
        keep = np.delete(np.arange(4,9),skip-4)
        for bits in BITS:
            obs = raw[:,keep].copy()
            for j,bit in enumerate(bits):
                flip = entry^bool(bit)
                obs[flip,j] = obs[flip,j,::-1]
            fits = np.linalg.norm(obs-a[:,keep],axis=3).max((1,2))<=.02
            paths.append(fits&(answer==bits[3]))
    error = np.minimum(np.linalg.norm(raw-a,axis=3).max(2),
                       np.linalg.norm(raw-a[:,:,::-1],axis=3).max(2))
    paths = np.array(paths).T&(error[:,:4].max(1)<=.020)[:,None]
    ignored = np.tile([0,1,2,3,1,2,3],len(actual))
    intended = paths&((ignored[:,None]==0)|(np.arange(24)//8==ignored[:,None]-1))
    valid = ignored>0
    error[valid,ignored[valid]+4] = 0.
    return answer.astype(int),paths,intended,error.max(1)


def check_block(f,law,report,model,data,cnt):
    computed = [read_centers(x,h) for x,h in zip(f['frames'],f['hom'])]
    centers,views = map(np.stack,zip(*computed))
    np.testing.assert_array_equal(views,f['valid'])
    np.testing.assert_array_equal(~views.any(2),f['split'])
    err = abs(centers-f['restored'])
    assert np.isfinite(err).all() and err.max()<5.e-13
    cnt['max_camera_disagreement'] = max(cnt['max_camera_disagreement'],float(err.max()))
    cnt['one_view'] += int((views.sum(2)==1).sum())
    cnt['split_by_shape'] += int(f['split'].sum())
    cnt['stereo_pairs'] += int(views.shape[0]*views.shape[1])
    actual = truth_geometry(f,law)
    raw = cases(centers)
    y,ref,used,worst = reference(raw,actual)
    np.testing.assert_array_equal(y,data['truth'])
    np.testing.assert_array_equal(ref,data['reference'])
    np.testing.assert_array_equal(used,data['intended'])
    np.testing.assert_allclose(worst,data['max_error'],atol=5.e-13,rtol=0)
    expected = np.array([1,1,law!='S',1,law!='S'],bool)
    assert (data['limits']==expected).all()
    # Use the exact stored binary64 coordinates to compare the integer DP.
    exact = cases(f['restored'])[:,4:]
    controls,tie1,tie2 = exact_controls(exact)
    cnt['old_path_energies'] += 40*len(raw)
    cnt['old_control_diffs'] += int((controls!=data['controls']).sum())
    cnt['old_optimal_ties'] += int(tie1+tie2.sum())
    codes,features,ok = rescreen(raw)
    np.testing.assert_array_equal(ok,data['valid']&data['prefix']&data['unique'])
    cnt['admission_diffs'] += int((codes!=data['cuts']).sum())
    cnt['assignments'] += int(codes.size)
    cnt['pass_speed'] += int(((codes&1)==0).sum())
    cnt['max_feature_disagreement'] = max(cnt['max_feature_disagreement'],
                                         float(np.max(abs(features-data['features']))))
    masks = []
    for bits in RULES:
        allow = (codes&bits)==0
        m = allow.reshape(len(raw),3,4,2).any((1,2))
        masks.append(np.where(ok,m[:,0].astype(int)+2*m[:,1].astype(int),4))
    cnt['mask_diffs'] += int((np.stack(masks,axis=1)!=data['masks']).sum())
    ans,routes = recompute(features,codes,report,model,controls)
    cnt['answer_diffs'] += int((ans!=data['answers']).sum())
    cnt['route_diffs'] += int((routes!=data['routes']).sum())
    cnt['outputs'] += int(ans.size)


def exact_p(delta):
    """Integer sign-flip enumeration with dynamic accumulation of multiplicities."""
    ways = Counter({0:1})
    for d in delta:
        if d:
            new = Counter()
            for x,n in ways.items():
                new[x+int(d)] += n
                new[x-int(d)] += n
            ways = new
    extreme = sum(n for x,n in ways.items() if abs(x)>=abs(sum(delta)))
    return extreme/sum(ways.values())


def audit_counts(law,d,report):
    released = d['keep'][:,0]
    assert (released.reshape(-1,20).sum(1)==18).all()
    assert np.all(d['keep']==released[:,None])
    for tag,sel in [('release',released),('all',np.ones(len(released),bool))]:
        for name,columns in report['subsets'].items():
            table = report['studies'][law][tag][name]
            y = d['truth'][sel][:,columns]
            a = d['answers'][sel][:,columns]
            mm = d['masks'][sel][:,columns]
            errs = (a!=y[:,:,None])|(y[:,:,None]<0)
            assert y.size==table['cases'] and len(y)==table['groups']
            for k,method in enumerate(report['methods']):
                m = table['methods'][method]
                e = errs[:,:,k]
                assert e.sum(0).tolist()==m['by_case'] and e.sum()==m['failures']
                assert (e.sum(1)>0).sum()==m['affected']
                for ref,field in [('dp_speed','speed'),('matched_full','matched')]:
                    other = errs[:,:,report['methods'].index(ref)]
                    assert (other&~e).sum()==m['helped_vs_'+field]
                    assert (~other&e).sum()==m['harmed_vs_'+field]
            for k,key in enumerate(report['screens']):
                m = table['screens'][key]
                z = mm[:,:,k]
                excluded = ((z&(1<<y))==0)&(z!=4)
                assert (z==y+1).sum()==m['correct'] and (z==0).sum()==m['empty']
                assert (z==3).sum()==m['ambiguous'] and excluded.sum()==m['eliminated']
                assert excluded.any(1).sum()==m['eliminated_groups']
                lost = d['reference'][sel][:,columns]&((d['cuts'][sel][:,columns]&RULES[k])!=0)
                assert lost.sum()==m['lost_paths']
    return (d['answers'][released,:4]!=d['truth'][released,:4,None]).astype(int)


def main():
    if not __debug__:
        raise RuntimeError('Run without -O to enable all audits')
    cv2.setNumThreads(1)
    report = json.loads((ROOT/'results.json').read_text())
    model = json.loads((ROOT/'model.json').read_text())
    with np.load(ROOT/'design.npz') as f:
        design = dict(f)
    all_seeds = np.concatenate([v for k,v in design.items() if k.endswith('_seed')])
    assert len(np.unique(all_seeds))==len(all_seeds)==4560
    assert np.array_equal(design['time'],T)
    audits = {}
    errors = []
    for law in LAWS:
        cnt = Counter()
        with np.load(ROOT/f'{law}.npz') as f:
            data = dict(f)
        for j in range(9):
            start = slice(j*80,(j+1)*80)
            with np.load(ROOT/'bank'/f'test_{law}_{j:02d}.npz') as f:
                bank = dict(f)
            for item in ('seed','keep'):
                actual = design[f'test_{law}_{item}'][start]
                assert np.array_equal(bank[item],actual)
                assert (data[item][start]==actual[:,None]).all()
            subset = {k:v[start].reshape(-1,*v.shape[2:]) for k,v in data.items()}
            check_block(bank,law,report,model,subset,cnt)
        err = audit_counts(law,data,report)
        if law!='S':
            errors.append(err)
        audits[law] = dict(cnt)
        print(law,dict(cnt),flush=True)
    e = np.concatenate(errors)
    pairs = {}
    for ref,key in [('dp_speed','speed_rank'),('matched_full','matched_rank')]:
        a = e[:,:,report['methods'].index(ref)]
        b = e[:,:,report['methods'].index('rank_full')]
        delta = (a-b).sum(1)
        p = exact_p(delta)
        info = report['paired']['nominal']['primary'][key]
        assert p==info['p'] and delta.sum()==info['net']
        pairs[ref] = dict(p=p,net=int(delta.sum()),discordant=int(np.count_nonzero(delta)))
    for law in LAWS[:-1]:
        row = report['gates']['safety'][law]['full']
        p,k,n = row['upper_rate'],row['eliminated_groups'],row['groups']
        tail = sum(math.comb(n,j)*p**j*(1-p)**(n-j) for j in range(k+1))
        assert abs(tail-.0125)<1.e-10
    public = sorted(ROOT.glob('*.npz'))+sorted((ROOT/'bank').glob('*.npz'))
    public += [ROOT/'model.json',ROOT/'results.json']
    hashes = {p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest() for p in public}
    result = dict(python=platform.python_version(),opencv=cv2.__version__,numpy=np.__version__,
                  cameras_and_paths=audits,exact_primary=pairs,sha256=hashes)
    (ROOT/'recheck.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8',newline='\n')


if __name__=='__main__':
    main()
