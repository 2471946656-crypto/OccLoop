"""Independent numerical replay of the supplement, including off-grid fits."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import math
import cv2
import numpy as np
from b4512_recheck import exact_controls
from b4513_recheck import read_centers,cases,truth_geometry,reference,exact_p
from b4513_reference import T,BITS,rescreen,route_prefix,recompute

MAIN = Path('b45/turns')
ROOT = MAIN/'guard'


def least_squares(theta,t):
    """Solve full matrix least squares on each region of the unknown knot."""
    one = np.ones_like(t)
    def solve(basis):
        x = np.column_stack(basis)
        beta = np.linalg.lstsq(x,theta.T,rcond=None)[0]
        residual = np.linalg.norm(x@beta-theta.T,axis=0)**2/len(t)
        return beta,residual

    _,line = solve([one,t])
    reflected,free = line.copy(),line.copy()
    for knot in t[1:-1]:
        left = np.minimum(0,t-knot)
        right = np.maximum(0,t-knot)
        reflected = np.minimum(reflected,solve([one,left-right])[1])
        free = np.minimum(free,solve([one,left,right])[1])
    for j in range(1,len(t)):
        part = (np.arange(len(t))<j).astype(float)
        for mode in (0,1):
            if mode and min(j,len(t)-j)==1:
                continue
            slopes = [part*t,(1-part)*t] if mode else [(2*part-1)*t]
            c,value = solve([part,1-part]+slopes)
            dv = c[2]-c[3] if mode else 2*c[2]
            root = np.divide(c[1]-c[0],dv,out=np.full_like(dv,np.inf),where=abs(dv)>1.e-14)
            valid = np.where((root>=t[j-1])&(root<=t[j]),value,np.inf)
            if mode:
                free = np.minimum(free,valid)
            else:
                reflected = np.minimum(reflected,valid)
    matrix = np.column_stack([line,reflected,free])
    return np.column_stack([matrix,np.sqrt(matrix)])


def check_profiles(raw,codes):
    before,_ = route_prefix(raw[:,:5])
    a = raw[:,:,0]-raw[:,:,1]
    angle = np.arctan2(a[:,:,1],a[:,:,0])
    extra = np.zeros((len(raw),24,6))
    for j in range(3):
        ids = np.delete(np.arange(9),j+5)
        rows,b = np.nonzero((codes[:,j*8:j*8+8]&3)==0)
        if not len(rows):
            continue
        pos = angle[rows][:,ids]+np.pi*np.c_[before[rows],BITS[b]]
        theta = np.unwrap(pos,axis=1)
        values = least_squares(theta,T[ids])
        extra[rows,8*j+b] = values
    return extra,.5*np.mean(np.linalg.norm(a[:,:5],axis=-1),axis=1)**2


def truth_special(f,law):
    v,h,r,w = (f[k][:,None] for k in ('speed','half','radius','outgoing'))
    start = f['turn'][:,None]-h
    q = (T-start).clip(min=0)
    integral = np.minimum(q,2*h)**2/(4*h)+np.maximum(q-2*h,0)
    phase = f['phase'][:,None]+f['sign'][:,None]*(v*T-(v+w)*integral)/r
    z = r*np.exp(1j*phase)
    p = np.stack([z.real,z.imag],axis=-1)
    center = f['center'][:,None]+T[None,:,None]*f['drift'][:,None]
    actual = np.stack([center+p,center-p],axis=2)
    assert (v+np.linalg.norm(f['drift'],axis=1)[:,None]<=.16).all() and (w<=v).all()
    assert (2*r>=.14).all() and (v/r<=1.7).all()
    assert ((v+w)/(2*h)>.40).all() and ((v+w)/(2*h*r)>3.2).all()
    if law=='L':
        assert (r==.094).all() and (h==.004).all() and (f['turn']==0).all()
        assert (v==w).all() and (v==.094*1.69).all()
    else:
        assert ((w>=.055)&(w<=.135)&(h>=.045)&(h<=.115)).all()
        assert ((f['turn']>=.04)&(f['turn']<=1.83)).all()
    np.testing.assert_allclose(actual,f['actual'],rtol=0,atol=2.e-14)
    np.testing.assert_allclose(actual+f['jitter'][:,:,None],f['sensed'][:,:9,1],rtol=0,atol=2.e-14)
    return actual


def protected_choices(x,extras,scale,codes,model,old,meta,control):
    base,_ = recompute(x,codes,meta,old,control)
    answers = [base[:,meta['methods'].index(k)] for k in
               ('trim_dp','dp_clear','matched_full','rank_clear','rank_full')]
    valid = (codes&3)==0
    columns = []
    for mode in ('classic','profile_dp','profile_rank'):
        if mode=='profile_rank':
            coef = model['ranker']
            z = np.concatenate([x,extras],axis=2)
            score = (z/coef['scale']*coef['beta']).sum(2)
        else:
            index,q,gain = model['selection'][mode]['options']
            mix,cost = model['selection']['grid'][index]
            motion = x[:,:,:2]+mix*(x[:,:,2:4]-x[:,:,:2])
            score = motion[:,:,1] if cost is None else motion[:,:,0]+cost*motion[:,:,1]
            if q:
                penalty = extras[:,:,q]*scale[:,None]
                score = penalty if gain is None else score+gain*penalty
        z = np.where(valid,score,np.inf)
        options = np.r_[np.arange(0,24,2),np.arange(1,24,2)]
        pick = np.where(valid.any(1),options[z[:,options].argmin(1)],-1)
        columns.append(pick)
        answers.append(np.where(pick>=0,pick%2,base[:,meta['methods'].index('dp_speed')]))
    return np.column_stack(answers),np.column_stack(columns)


def inspect_block(f,a,law,old,meta,model,stats):
    parsed = [read_centers(img,h) for img,h in zip(f['frames'],f['hom'])]
    centers,seen = map(np.stack,zip(*parsed))
    np.testing.assert_array_equal(seen,f['valid'])
    np.testing.assert_allclose(centers,f['restored'],atol=5.e-13,rtol=0)
    np.testing.assert_array_equal(~seen.any(2),f['split'])
    stats['stereo_pairs'] += int(seen.size//2)
    stats['one_view'] += int((seen.sum(2)==1).sum())
    stats['split_by_shape'] += int(f['split'].sum())
    actual = truth_special(f,law) if law in 'JL' else truth_geometry(f,law)
    raw = cases(centers)
    y,ref,intended,worst = reference(raw,actual)
    np.testing.assert_array_equal(y,a['truth'])
    np.testing.assert_array_equal(ref,a['reference'])
    np.testing.assert_array_equal(intended,a['intended'])
    np.testing.assert_allclose(worst,a['max_error'],rtol=0,atol=8.e-13)
    assert (a['limits']==[1,1,law not in 'SJL',1,law not in 'SJL']).all()
    codes,x,usable = rescreen(raw)
    assert usable.all()
    controls,_,_ = exact_controls(cases(f['restored'])[:,4:])
    stats['assignments'] += int(codes.size)
    stats['admission_diffs'] += int((codes!=a['cuts']).sum())
    for i,code in enumerate((3,31)):
        ok = (codes&code)==0
        mask = ok[:,::2].any(1).astype(int)+2*ok[:,1::2].any(1)
        stats['mask_diffs'] += int((a['masks'][:,i]!=mask).sum())
    extras,scale = check_profiles(raw,codes)
    stats['profiles'] += int(((codes&3)==0).sum())
    stats['max_profile_disagreement'] = max(stats['max_profile_disagreement'],
                                             float(np.max(abs(extras-a['extra']))))
    np.testing.assert_allclose(scale,a['scale'],atol=1.e-13,rtol=0)
    pred,paths = protected_choices(x,extras,scale,codes,model,old,meta,controls)
    stats['answers'] += int(pred.size)
    stats['answer_diffs'] += int((pred!=a['answers']).sum())
    stats['route_diffs'] += int((paths!=a['routes']).sum())


def counts(a,law,report):
    keep = a['keep'][:,0]
    assert np.all(a['keep']==keep[:,None]) and (keep.reshape(-1,20).sum(1)==18).all()
    y = a['truth']
    assert (y>=0).all()
    errors = a['answers']!=y[:,:,None]
    for tag,idx in [('release',keep),('all',np.ones_like(keep))]:
        for which,use in report['subsets'].items():
            z = report['score'][law][tag][which]
            assert z['n']==int(idx.sum())*len(use)
            for i,name in enumerate(report['methods']):
                e = errors[idx][:,use,i]
                row = z['methods'][name]
                assert e.sum()==row['errors'] and e.any(1).sum()==row['affected']
                assert e.sum(0).tolist()==row['by_case']
            for i,key in enumerate(('clear','full')):
                m = a['masks'][idx][:,use,i]
                truth = y[idx][:,use]
                cut = (m&(1<<truth))==0
                row = z[key]
                assert cut.sum()==row['false_exclusions']
                assert cut.any(1).sum()==row['groups_lost']
                assert (m==0).sum()==row['empty']
                assert (m==truth+1).sum()==row['correct']
                assert np.sum(cut&(m>0))==row['wrong']
                lost = a['reference'][idx][:,use]&((a['cuts'][idx][:,use]&(3,31)[i])!=0)
                assert lost.sum()==row['lost_paths']
                p,n,k = row['upper_rate'],int(idx.sum()),row['groups_lost']
                if key=='clear' and k==0:
                    assert abs((1-p)**n-(.05 if law=='L' else .05/6))<1.e-11
    return errors[keep].astype(int)


def main():
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    cv2.setNumThreads(1)
    old,meta,model,report = [json.loads(p.read_text()) for p in
        [MAIN/'model.json',MAIN/'results.json',ROOT/'model.json',ROOT/'results.json']]
    with np.load(ROOT/'design.npz') as f:
        design = dict(f)
    with np.load(MAIN/'design.npz') as f:
        together = np.concatenate([d[k] for d in (design,f) for k in d.keys() if k.endswith('_seed')])
    assert len(together)==len(np.unique(together))==9120
    audits,errors = {},{}
    for law in 'RBUXSJL':
        stats = Counter()
        with np.load(ROOT/f'{law}.npz') as f:
            data = dict(f)
        for j in range(3 if law=='L' else 8):
            s = slice(80*j,80*(j+1))
            with np.load(ROOT/'bank'/f'test_{law}_{j:02d}.npz') as f:
                bank = dict(f)
            for name in ('seed','keep'):
                value = design[f'test_{law}_{name}'][s]
                np.testing.assert_array_equal(value,bank[name])
                assert (data[name][s]==value[:,None]).all()
            a = {k:v[s].reshape(-1,*v.shape[2:]) for k,v in data.items()}
            inspect_block(bank,a,law,old,meta,model,stats)
        audits[law] = dict(stats)
        errors[law] = counts(data,law,report)
        print(law,dict(stats),flush=True)
    checks = {}
    stress = np.concatenate([errors[k][:,:4] for k in 'SJ'])
    for key,l,r in [('profile_vs_classic',5,6),('rank_vs_profile',6,7)]:
        d = (stress[:,:,l]-stress[:,:,r]).sum(1)
        p = exact_p(d)
        expected = report['paired']['shock']['primary'][key]
        assert int(d.sum())==expected['net'] and math.isclose(p,expected['p'],rel_tol=1.e-12)
        checks[key] = dict(net=int(d.sum()),p=p)
    public = sorted(ROOT.glob('*.npz'))+sorted((ROOT/'bank').glob('*.npz'))
    public += [ROOT/'model.json',ROOT/'results.json']
    manifest = {p.relative_to(ROOT).as_posix():sha256(p.read_bytes()).hexdigest() for p in public}
    (ROOT/'recheck.json').write_text(json.dumps(dict(laws=audits,exact=checks,sha256=manifest),
                                          indent=2)+'\n',encoding='utf-8',newline='\n')


if __name__=='__main__':
    main()
