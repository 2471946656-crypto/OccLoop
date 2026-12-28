"""Independent B45.14 numerical checks from the sparse camera packets.

No imports of B45.14 model, acquisition or scoring code. Use alternative
complex-coordinate direction, trajectory, feature and least-squares formulas.
"""
from collections import Counter
from decimal import Decimal, localcontext
from hashlib import sha256
from pathlib import Path
import json
import math
import numpy as np
from b4512_recheck import exact_controls
from b4513_reference import rescreen,T,BITS
from b4513_guard_audit import check_profiles

ROOT = Path('b45/arrow')
ARMS = ['flat','ramp','offset']
LAWS = 'TQRBUXSJL'
METHODS = ['trimmed','old_reversal','selected_position','analytic','classical_direction',
           'shared_direction','learned','erased','reversed','skip_meter']
ORDER = np.r_[np.arange(0,24,2),np.arange(1,24,2)]


def file_hash(p):
    return sha256(p.read_bytes()).hexdigest()


def truth(bank,law):
    """Reconstruct physical trajectories with an independent integral."""
    p = bank['parameters'].T
    t = T[None,:,None]+bank['width'][:,:,None]*np.linspace(-.5,.5,9)
    bound = bank['envelope']
    assert (bound[:,0]<=.16).all() and (bound[:,1]>=.14).all()
    assert (bound[:,3]<=1.70).all()
    assert ((bound[:,2]<=.4)==(law not in 'SJL')).all()
    assert ((bound[:,4]<=3.20)==(law not in 'SJL')).all()
    assert ((bank['width']>=.020)&(bank['width']<=.044)).all()
    assert np.isin(bank['polarity'],[-1,1]).all()
    hit = bank['rotation']!=0
    assert not hit[:,:,:5].any() and not hit[:,:,8].any()
    assert np.all((abs(bank['rotation'][hit])>=.6)&(abs(bank['rotation'][hit])<=1.4))
    if law in 'TQ':
        assert (hit.sum(2)==1).all() and (hit.argmax(2).sum(1)==13).all()
        d,r,phi,mx,my,v,k,last,s1,s2 = p
        np.testing.assert_array_equal(s1,-s2)
        assert (bank['width']<=2*d[:,None]).all()
        span = .75-2*d
        q = span**2/(np.sqrt(span**2+.75**2)+.75)
        mid = d+(span-q)/2
        pieces = [(d,mid,-v/q),(mid,.75-d,v/q),(.75+d,.95+d,k),(1.25+d,2-d,-last)]
        theta = np.zeros_like(t)
        rate = np.zeros_like(v)
        for begin,end,a in pieces:
            theta += .5*a[:,None,None]*(np.square(np.maximum(t-begin[:,None,None],0))-
                                         np.square(np.maximum(t-end[:,None,None],0)))
            for w in (rate,rate+a*(end-begin)):
                assert (abs(w)<=1.7).all() and (abs(a)<=3.2).all()
                assert (r*np.hypot(a,w*w)<=.4).all() and (r*abs(w)<=.16).all()
            rate += a*(end-begin)
        assert (2*r>=.14).all()
        np.testing.assert_allclose(theta[:,-1,4],np.pi/2,atol=1.e-14,rtol=0)
        a = phi[:,None,None,None]+theta[:,None]*np.stack([s1,s2],1)[:,:,None,None]
        z = r[:,None,None,None]*np.exp(1j*a)
        center = (mx+1j*my)[:,None,None,None]
        shot = z*np.exp(1j*bank['rotation'][:,:,:,None])
        reflected = shot[:,1,:,::-1].copy()
        reflected[:,-1] *= -1
        np.testing.assert_allclose(shot[:,0],reflected,atol=2.e-15,rtol=0)
    else:
        assert (hit[:,0].sum(1)<=1).all()
        np.testing.assert_array_equal(bank['slot'],np.where(hit[:,0].any(1),hit[:,0].argmax(1)-4,0))
        (r,phi,v,start,sign,turn,half,aspect,mix,freq,offset,orbit,
         mx,my,dx,dy,outgoing) = p[:,:,None,None]
        if law in 'JL':
            start = v   # the original sampling template's approach field is inactive
        center = mx+1j*my+(dx+1j*dy)*t
        assert np.all(np.hypot(dx,dy)+v<=.16) and np.all(2*r>=.14)
        if law=='U':
            arc = v*(mix*t+2*(1-mix)*np.sin(freq*t/2)*np.cos(freq*t/2+offset)/freq)
            angle = orbit+sign*arc/(r*aspect)
            z = r*(np.cos(angle)+1j*aspect*np.sin(angle))
        elif law=='X':
            z = sign*v*(t-turn)+1j*r
        else:
            def primitive(t0,w):
                u = np.maximum(0,t-t0+w)
                return (np.minimum(u,2*w)**2)/(4*w)+np.maximum(u-2*w,0)
            arc = start*t+(v-start)*primitive(0,.24)-(v+outgoing)*primitive(turn,half)
            z = r*np.exp(1j*sign*arc/r)
        z = (z*np.exp(1j*phi))[:,None]
        center = center[:,None]
    centers = np.stack([center+z,center-z],axis=-1)
    physical = np.stack([centers.real,centers.imag],axis=-1)[:,:,:,4]
    np.testing.assert_allclose(physical,bank['actual'],atol=1.e-14,rtol=0)
    measured_rate = np.angle(z[:,:,:,-1]/z[:,:,:,0])/bank['width'][:,None]
    np.testing.assert_allclose(measured_rate,bank['target'],atol=2.e-12,rtol=0)
    return centers


def camera(counts,index,pixels,hom):
    """Use principal eigenvectors and the complex argument of squared axis ratios."""
    n = counts.size
    rows = np.repeat(np.arange(n),counts.ravel())
    h = np.linalg.inv(hom.reshape(-1,3,3))
    cam = rows//18*2+rows%2
    pos = np.stack([index%160,index//160,np.ones_like(index)],1)
    q = np.einsum('ijk,ik->ij',h[cam],pos)
    xy = q[:,:2]/q[:,2,None]
    area = abs(np.linalg.det(h)[cam]/q[:,2]**3)
    light = np.clip(pixels.astype('f8')-7.,0,None)
    a = light*area
    def avg(x,label,w,k):
        value = np.bincount(label,w*x,minlength=k)
        return value/np.bincount(label,w,minlength=k).clip(min=1.e-14)
    mu = np.stack([avg(u,rows,a,n) for u in xy.T],1)
    offset = xy-mu[rows]
    cov = np.stack([np.bincount(rows,a*x*y,minlength=n)
                    for x in offset.T for y in offset.T],1).reshape(n,2,2)
    vec = np.linalg.eigh(cov)[1][:,:,1]
    label = 2*rows+((offset*vec[rows]).sum(1)>0)
    def two(w):
        return np.stack([avg(u,label,w,2*n) for u in xy.T],1).reshape(n,2,2)
    for _ in range(2):
        pts = two(a)[rows]
        label = 2*rows+np.square(xy[:,None,:]-pts).sum(-1).argmin(1)
    coords = two(a).reshape(-1,2,2,2)
    left,right = coords[:,0],coords[:,1].copy()
    swap = np.square(left-right).sum((1,2))>np.square(left-right[:,::-1]).sum((1,2))
    right[swap] = right[swap,::-1]
    flat = .5*(left+right)
    order = np.argsort(flat[:,:,0],axis=1)
    center = flat[np.arange(len(flat))[:,None],order]
    bright = avg(light,rows,a,n)
    t = light/bright[rows]
    differences = []
    for w in [t,t**.5,t*t,(t-.15).clip(min=0),t.clip(max=.8),t>.55,
              ((t-.15)/.60).clip(0,1),((t-.45)/.55).clip(0,1)]:
        position = two(w*area)
        delta = position[:,1]-position[:,0]
        vector = (delta[:,0]+1j*delta[:,1]).reshape(-1,2)
        differences.append(.5*np.angle((vector[:,0]/vector[:,1])**2))
    diff = np.array(differences).T
    info = np.column_stack([np.linalg.norm(center[:,1]-center[:,0],axis=1),
                            bright.reshape(-1,2).mean(1),abs(bright[::2]-bright[1::2]),
                            diff.std(1),counts.reshape(-1,2).mean(1)])
    return center.reshape(-1,9,2,2),diff.reshape(-1,9,8),info.reshape(-1,9,5)


def gauges(diff,info,width,polarity,model):
    f = (diff*8/(3*width[...,None])).clip(-6,6)
    quality = np.concatenate([width[...,None],info],axis=-1)
    z = ((quality-[.032,.22,150,25,.02,110])/[.012,.08,35,30,.015,35]).clip(-3,3)
    coef = np.asarray(model['meter']['coefficient']).reshape(9,8)
    u = (f*coef[0]+np.tanh(f)*coef[1]+np.tanh(f/4)*coef[2]).sum(-1)
    for j in range(6):
        u += z[:,:,j]*(f*coef[3+j]).sum(-1)
    value = np.concatenate([f,u[:,:,None]],axis=-1)
    return np.clip(value*polarity[:,:,None],-2,2)


def labels(x,actual,rotation):
    sign = ((actual[:,:,1]-actual[:,:,0])*(x[:,:,1]-x[:,:,0])).sum(2)
    assert np.isfinite(sign).all() and (sign[:,[4,8]]!=0).all()
    enter = sign[:,4]<0
    y = (enter^(sign[:,8]<0)).astype(int)
    err = np.linalg.norm(x-np.where((sign<0)[:,:,None,None],actual[:,:,::-1],actual),axis=-1).max(2)
    lost = np.where(rotation==0,err,0).max(1)
    true_paths = []
    which = np.where((rotation!=0).any(1),abs(rotation).argmax(1)-4,0)
    for j in (1,2,3):
        use = np.delete(np.arange(4,9),j)
        for bits in BITS:
            z = np.where((enter[:,None]^bits.astype(bool))[:,:,None,None],x[:,use,::-1],x[:,use])
            match = np.linalg.norm(z-actual[:,use],axis=-1).max((1,2))<=.02
            true_paths.append(match&(err[:,:4].max(1)<=.02)&(y==bits[-1]))
    ref = np.array(true_paths).T
    good = ref & ((which[:,None]==0)|(which[:,None]==np.arange(24)//8+1))
    return y,ref,good,lost


def basis_motion(x,rows,cols):
    # No angle at a corrupted location is used to form position-based velocity.
    axis = x[rows,4:,1]-x[rows,4:,0]
    z = axis[:,:,0]+1j*axis[:,:,1]
    local = np.zeros((len(rows),4))
    total = np.empty(len(rows))
    for skip in (1,2,3):
        s = cols//8+1==skip
        ids = np.delete(np.arange(5),skip)
        t = T[ids+4]
        p = z[s][:,ids]*np.where(BITS[cols[s]%8],-1,1)
        a = np.unwrap(np.angle(p),axis=1)
        total[s] = (a[:,3]-a[:,0])/2
        for j,right in enumerate(T[5:]):
            incident = (t[:-1]<=right)&(right<=t[1:])
            local[s,j] = (np.diff(a,axis=1)/np.diff(t))[:,incident].mean(1)
    return local,total


def replay(x,codes,features,g,model):
    """Recreate the two DP grids and the frozen linear models independently."""
    extra,scale = check_profiles(x,codes)
    valid = (codes&3)==0
    rows,cols = np.nonzero(valid)
    feat = np.concatenate([features[rows,cols],extra[rows,cols]],axis=1)
    local,turn = basis_motion(x,rows,cols)
    weights = scale[rows]
    def geo(config):
        pos,variant,gain = config
        mix = .5*(pos//6)
        lam = [.08,0,.02,.32,1.28,None][pos%6]
        def physical(j):
            return feat[:,j+1] if lam is None else feat[:,j]+lam*feat[:,j+1]
        base = (1-mix)*physical(0)+mix*physical(2)
        if not variant:
            return base
        term = weights*feat[:,16+variant]
        return term if gain is None else base+gain*term
    def pick(value):
        a = np.full(valid.shape,np.inf)
        a[rows,cols] = value
        # Exit and then path index are the two tie breakers.
        return ORDER[a[:,ORDER].argmin(1)]
    def ledger(signals,omit):
        a = signals[rows,5:].copy()
        keep = np.ones_like(a)
        if omit:
            keep[np.arange(len(rows)),cols//8] = 0.
        return a*keep,keep
    def dp(base,config):
        i,q,omit,kind,gain,_ = config
        if q<0:
            return geo(base[i])
        a,keep = ledger(g[:,:,q],omit)
        def mean(m):
            return (m*keep).sum(1)/keep.sum(1)
        if kind==0:
            e = mean((a-local)**2)
        elif kind==1:
            e = mean(np.hypot(1,a-local)-1)
        elif kind==2:
            e = -mean(np.tanh(a)*np.tanh(local))
        elif kind==3:
            e = (mean(a)-turn)**2
        else:
            e = -mean(a)*np.sign(turn)
        return weights*e if gain is None else geo(base[i])+gain*weights*e
    def learned(tag,sign):
        m = model[tag]
        assert m['mode']=='linear'
        omit = tag=='skip_meter'
        a,keep = ledger(g[:,:,-1]*sign,omit)
        simple,_ = ledger(g[:,:,0]*sign,omit)
        conf = (1.+(g[rows,5:,:8]*sign).std(2))**-1
        mu = a.sum(1)/keep.sum(1)
        n = turn[:,None]
        d = (a-local)*keep
        v = np.column_stack([feat,a*local,a*np.sign(n),a*n,np.tanh(a)*np.tanh(local),
                         a*np.sign(n)*conf,simple*np.sign(n),abs(d),d*d,
                         mu*turn,mu*np.sign(turn),(mu-turn)**2,(a*conf).sum(1)*np.sign(turn)])
        norm = np.clip((v-m['mean'])/m['scale'],-5,5)
        return (norm*m['weights'][0]).sum(1)
    # Every released and unreleased input must have a retained path for
    # the direct reconstruction. Invalid records would require a fallback audit.
    assert valid.any(1).all()
    choices = [pick(geo([9,1,1000.])),pick(geo(model['geo']['best'])),
               pick(-g[rows,5:,0].sum(1)*np.sign(turn))]
    choices += [pick(dp(model[tag]['bases'],model[tag]['selected'])) for tag in ('classical','shared')]
    choices += [pick(learned('learned',s)) for s in (1,0,-1)]
    choices += [pick(learned('skip_meter',1))]
    routes = np.column_stack(choices)
    trimmed = exact_controls(x[:,4:])[0][:,3]
    out = np.column_stack([trimmed,routes%2])
    return out,routes,dp,pick


def test_shard(bank,stored,law,model,ties,held,count):
    truth(bank,law)
    n,arms,worlds = bank['counts'].shape[:3]
    assert n==80 and arms==3 and worlds==(2 if law in 'TQ' else 1)
    assert int(bank['counts'].sum())==len(bank['pixels'])==len(bank['index'])
    assert np.all(bank['pixels']>0) and bank['index'].max()<160*120
    packet_count = arms*worlds
    c = bank['counts'].reshape(-1,9,2)
    h = np.repeat(bank['hom'],packet_count,axis=0)
    end = 0
    chunks = []
    for begin in range(0,len(c),24):
        part = c[begin:begin+24]
        stop = end+int(part.sum())
        chunks.append(camera(part,bank['index'][end:stop],bank['pixels'][end:stop],h[begin:begin+24]))
        end = stop
    x,diff,info = [np.concatenate(r) for r in zip(*chunks)]
    for key,now in [('center',x),('diff',diff),('info',info)]:
        np.testing.assert_allclose(now,stored[key],rtol=0,atol=1.e-11)
        count['max_'+key] = max(count['max_'+key],float(abs(now-stored[key]).max()))
    count['integrated_images'] += int(c.size)
    count['readings'] += int(c.size//2)
    assert (stored['arm']==np.tile(np.repeat([0,1,2],worlds),n)).all()
    assert (stored['world']==np.tile(np.arange(worlds),n*arms)).all()
    width = np.repeat(bank['width'],packet_count,axis=0)
    cmd = np.repeat(bank['polarity'],packet_count,axis=0)
    cmd[stored['arm']==0] = 0
    g = gauges(diff,info,width,cmd,model)
    np.testing.assert_allclose(g,stored['reading'],rtol=0,atol=1.e-10)
    count['max_meter'] = max(count['max_meter'],float(abs(g-stored['reading']).max()))
    def repeated(k):
        value = bank[k]
        return np.repeat(value[:,None],arms,axis=1).reshape(n*packet_count,*value.shape[2:])
    y,ref,good,worst = labels(x,repeated('actual'),repeated('rotation'))
    np.testing.assert_array_equal(stored['target'],repeated('target'))
    np.testing.assert_array_equal(stored['truth'],y)
    np.testing.assert_array_equal(stored['true_paths'],ref)
    np.testing.assert_array_equal(stored['intended'],good)
    np.testing.assert_allclose(stored['max_error'],worst,rtol=0,atol=2.e-13)
    if worlds==2:
        # Compare actual sparse pixel streams, not hashes or summary rows.
        assert np.all((y.reshape(n,3,2)[:,0].sum(1)==1))
        assert (bank['counts'][:,0,0]==bank['counts'][:,0,1]).all()
        lengths = bank['counts'].sum((3,4))
        start = 0
        for length in lengths:
            mid = start+int(length[0,0])
            for key in ('index','pixels'):
                assert np.array_equal(bank[key][start:mid],bank[key][mid:mid+mid-start])
            start += int(length.sum())
    # Use archived binary64 centers at the next boundary, after numerical checks above.
    x = stored['center']
    codes,features,available = rescreen(x)
    np.testing.assert_array_equal(available,stored['available'])
    np.testing.assert_array_equal(codes,stored['cuts'])
    valid = (codes&3)==0
    mask = valid[:,::2].any(1).astype(int)+2*valid[:,1::2].any(1)
    np.testing.assert_array_equal(mask,stored['mask'])
    count['screened'] += int(codes.size)
    count['retained'] += int(valid.sum())
    outputs,routes,dp,pick = replay(x,codes,features,stored['reading'],model)
    count['answers'] += int(outputs.size)
    count['answer_diffs'] += int((outputs!=stored['answers']).sum())
    count['route_diffs'] += int((routes!=stored['routes']).sum())
    alt = np.column_stack([pick(dp(ties['bases'],q))%2 for q in ties['ties']])
    cols = [alt[:,ties['fitted'][0]]]
    for part in ('classic','fitted'):
        table = alt[:,ties[part]]
        # Add a single first-winner vote to settle ties only.
        votes = table.sum(1)+.5*table[:,0]
        cols.append(votes>.5*table.shape[1])
    independent = np.column_stack([alt,*cols])[stored['arm']==1]
    count['tie_answers'] += int(independent.size)
    count['tie_diffs'] += int((independent!=held.reshape(independent.shape)).sum())
    return outputs


def exact_tail(d):
    """Count combinations of the numbers of positive one- and two-error carriers."""
    n1,n2 = [int((abs(d)==j).sum()) for j in (1,2)]
    assert n1+n2==np.count_nonzero(d)
    a,b = [[math.comb(n,k) for k in range(n+1)] for n in (n1,n2)]
    cut = abs(int(d.sum()))
    ways = sum(x*y for i,x in enumerate(a) for j,y in enumerate(b)
               if abs(2*i-n1+4*j-2*n2)>=cut)
    with localcontext() as ctx:
        ctx.prec = 18
        return str(ways),str(Decimal(ways)/Decimal(2**(n1+n2)))


def counts(data,law,report,tied,table):
    y = data['truth']
    mistakes = data['answers']!=y[:,:,:,None]
    keep = data['keep'][:,0,0]
    assert (keep.reshape(-1,20).sum(1)==18).all()
    assert np.all(data['keep']==keep[:,None,None])
    assert np.all(y>=0)
    if law in 'TQ':
        assert (mistakes[:,0].sum(1)==1).all()
    for subset,s in [('release',keep),('all',np.ones(len(keep),bool))]:
        expected = report['scores'][law][subset]
        mask = data['mask'][s].astype(int)
        eliminated = (mask&(1<<y[s]))==0
        bad = eliminated.any((1,2))
        safety = expected['safety']
        assert bad.sum()==safety['lost_groups']
        assert eliminated.sum()==safety['false_exclusions']
        assert (mask==0).sum()==safety['empty']
        assert (mask==3).sum()==safety['ambiguous']
        assert (mask==1+y[s]).sum()==safety['correct']
        assert (mask==4).sum()==safety['missing']
        assert np.sum(data['true_paths'][s])==safety['reference_paths']
        assert np.sum(data['true_paths'][s]&((data['cuts'][s]&3)>0))==safety['lost_paths']
        if not bad.any():
            assert abs((1-safety['upper'])**len(mask)-.05/9)<1.e-12
        for arm,name in enumerate(ARMS):
            ledger = expected['arms'][name]
            assert ledger['n']==y[s,arm].size
            for j,method in enumerate(METHODS):
                slot = ledger['methods'][method]
                err = mistakes[s,arm,:,j]
                assert err.sum()==slot['errors'] and err.any(1).sum()==slot['affected']
            v = data['target'][s,arm,:,5:]
            measured = data['reading'][s,arm,:,5:]
            match = np.sign(v[:,:,:,None]*measured)[abs(v)>=.25]
            hit = ((match>0).sum(0)+.5*(match==0).sum(0))/len(match)
            np.testing.assert_allclose(hit,ledger['direction']['sign_credit'],rtol=0,atol=1.e-14)
        scores = (tied[s]!=y[s,1,:,None]).sum((0,1))
        np.testing.assert_array_equal(scores,table[law][subset])
    return mistakes[keep].astype(int)


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    def read(name):
        return json.loads((ROOT/(name+'.json')).read_text(encoding='utf-8'))
    model,report,ties,tied_report = [read(n) for n in ('model','results','ties','tied_scores')]
    assert report['methods']==METHODS and report['arms']==ARMS
    assert file_hash(ROOT/'model.json')==report['model']==ties['model']
    assert file_hash(ROOT/'ties.json')==tied_report['config']
    for k,v in model['sha256'].items():
        assert file_hash(ROOT/k)==v
    with np.load(ROOT/'design.npz') as f:
        design = dict(f)
    seeds = np.concatenate([v for k,v in design.items() if k.endswith('_seed')])
    assert len(np.unique(seeds))==len(seeds)==8160
    for old in ['b45/turns/design.npz','b45/turns/guard/design.npz']:
        with np.load(old) as f:
            past = np.concatenate([f[k] for k in f.files if k.endswith('_seed')])
            assert len(np.intersect1d(seeds,past))==0
    np.testing.assert_array_equal(design['time'],T)
    np.testing.assert_allclose(design['mass'].sum(1),4.5)
    np.testing.assert_allclose(design['mass']@np.arange(-4,5)/4.5,[0.,1.5,1.5],atol=1.e-14)
    checks,errors = {},{}
    for law in LAWS:
        with np.load(ROOT/(law+'.npz')) as f:
            data = dict(f)
        with np.load(ROOT/'tied_answers.npz') as f:
            held = f[law]
        stats = Counter()
        for j in range(8):
            s = slice(80*j,80*j+80)
            with np.load(ROOT/'bank'/f'test_{law}_{j:02d}.npz') as f:
                bank = dict(f)
            for key in ('seed','slot','keep'):
                np.testing.assert_array_equal(bank[key],design[f'test_{law}_{key}'][s])
            for key in ('seed','keep'):
                assert np.all(data[key][s]==bank[key][:,None,None])
            stored = {key:arr[s].reshape(-1,*arr.shape[3:]) for key,arr in data.items()}
            test_shard(bank,stored,law,model,ties,held[s],stats)
        checks[law] = dict(stats)
        errors[law] = counts(data,law,report,held,tied_report['scores'])
        print(law,stats['answers'],stats['answer_diffs'],stats['route_diffs'],stats['tie_diffs'],flush=True)
    verify = {}
    for key,arm,method in [('centered',0,'learned'),('classical',1,'classical_direction'),
                            ('shared',1,'shared_direction'),('matched_time',2,'learned'),('erase',1,'erased')]:
        e = np.concatenate([errors[k] for k in 'TQ'])
        delta = e[:,arm,:,METHODS.index(method)]-e[:,1,:,METHODS.index('learned')]
        tails,p = exact_tail(delta.sum(1))
        ref = report['paired']['TQ'][key]
        assert tails==ref['tail'] and p==ref['p']
        assert delta.sum()==ref['net'] and (delta>0).sum()==ref['helped'] and (delta<0).sum()==ref['harmed']
        verify[key] = dict(net=int(delta.sum()),p=p)
    files = sorted((ROOT/'bank').glob('*.npz'))+sorted(ROOT.glob('*.npz'))
    files += [ROOT/f'{n}.json' for n in ('model','results','ties','tied_scores')]
    sums = {key:sum(v[key] for v in checks.values()) for key in
            ('integrated_images','readings','screened','retained','answers','answer_diffs',
             'route_diffs','tie_answers','tie_diffs')}
    print(sums)
    record = dict(laws=checks,totals=sums,primary=verify,
                  sha256={p.relative_to(ROOT).as_posix():file_hash(p) for p in files})
    (ROOT/'recheck.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n',
                                    encoding='utf-8',newline='\n')


if __name__=='__main__':
    main()
