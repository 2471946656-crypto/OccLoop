"""Post-hoc comparison at the identical number of vetoes per flow and image version.
Conditional on the release set and realized count; this is an offline diagnostic only.
"""
import json
import numpy as np
from recount import ROOT,SEEDS,bootstrap


def bound(p,switched,groups):
    if switched:
        p=p.reshape(4,24).sum(0)
    q = p[bootstrap(len(p),groups)].sum(1)
    return [float(p.sum()),*np.percentile(q,[1.25,98.75]).tolist()]


def score(d,prior,part,moved,groups):
    steps = np.arange(80)[None,:]
    def pick(arr):
        return arr[part,steps] if moved else arr[part]
    use = pick(d['common'])[:,:,None]
    y = pick(d['truth'])[:,:,None]
    base = pick(d['anisodp'])
    report = {}
    for k in SEEDS:
        f,g = pick(d[k]),pick(d['guard_'+k])
        score = pick(prior['gain_original_'+k])
        margin = np.take_along_axis(score,f[...,None],axis=3)[...,0]
        eligible = use&(f!=base)
        assert (margin[eligible]>0).all()
        block = use&(f!=g)
        assert not (block&~eligible).any()
        n = eligible.sum(1)
        quota = block.sum(1)
        benefit = (base==y).astype(int)-(f==y)
        observed = (block*benefit).sum((1,2))
        expected = ((benefit*eligible).sum(1)*quota/n.clip(min=1)).sum(1)
        order = np.where(eligible,margin,np.inf).argsort(axis=1,kind='stable')
        smallest = order.argsort(axis=1)<quota[:,None,:]
        assert not (smallest&~eligible).any()
        np.testing.assert_array_equal(smallest.sum(1),quota)
        risk = (smallest*benefit).sum((1,2))
        report[k] = dict(veto=int(quota.sum()),net=int(observed.sum()),
                         uniform_expectation=float(expected.sum()),smallest_gain_net=int(risk.sum()),
                         minus_uniform=bound(observed-expected,moved,groups),
                         minus_smallest=bound(observed-risk,moved,groups))
    return report


def all_rows():
    out = {}
    with np.load(ROOT.parent/'design.npz') as f:
        rotate = f['switched']
    for key in ('stable','switched'):
        with np.load(ROOT/(key+'.npz')) as d,np.load(ROOT.parent/'contrast'/(key+'.npz')) as prior:
            for k in ('common','truth','seed','anisodp'):
                np.testing.assert_array_equal(d[k],prior[k])
            for k in SEEDS:
                np.testing.assert_array_equal(d[k],prior['original_'+k])
            if key=='stable':
                out['new'] = score(d,prior,slice(96),False,4)
                out['repeat'] = score(d,prior,slice(96,None),False,4)
            else:
                out[key] = score(d,prior,rotate,True,1)
    return out


if __name__=='__main__':
    data = all_rows()
    out=ROOT/'quota.json'
    if out.exists():
        assert json.loads(out.read_text(encoding='utf-8'))==data
    else:
        out.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    for k,results in data.items():
        print(k,results['axis'])
