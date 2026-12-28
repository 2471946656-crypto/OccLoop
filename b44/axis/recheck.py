"""Recount final B44-DP comparisons with NumPy only, without importing the research pipeline."""
from pathlib import Path
from fractions import Fraction
import json
import argparse
import numpy as np

ROOT = Path(__file__).resolve().parent


def tail(delta):
    """Exact sign-randomization tails under independent whole-cluster exchanges, including ties.

    Encode a subset-sum histogram as one integer. A bin is wider than the number of bits
    needed for all possible subsets. Shifts and additions cannot carry into another bin.
    """
    values = [int(x) for x in delta if x]
    size = len(values)
    if size==0:
        return Fraction(1),Fraction(1)
    width = size+1
    total = sum(abs(x) for x in values)
    positive = sum(x for x in values if x>0)
    # Coefficients of product(1 + z**|delta_i|) are integer assignment counts.
    bins = 1
    for x in values:
        bins += bins << (abs(x)*width)
    # Sum a range of packed integer coefficients by reduction modulo base-1.
    # The number of assignments never reaches base-1 for a nonempty set.
    den = 1<<size
    mask = (1<<width)-1
    right = (bins>>(positive*width))%mask
    left = (bins>>((total-positive)*width))%mask
    return Fraction(right,den),Fraction(left,den)


def adjust(raw):
    adjusted,prev = {},Fraction(0)
    for i,key in enumerate(sorted(raw,key=raw.get)):
        prev = max(prev,min(Fraction(1),raw[key]*(len(raw)-i)))
        adjusted[key] = prev
    return adjusted


def paired(d,ids,left,right,blocks):
    use = d['common'][ids]
    label = d['truth'][ids,:,None]
    a,b = d[left][ids],d[right][ids]
    for value in [a,b]:
        np.testing.assert_array_equal(value==-1,~d['ok'][ids])
    good_a,good_b = a==label,b==label
    gained = good_a&~good_b&use[:,:,None]
    lost = ~good_a&good_b&use[:,:,None]
    delta = gained.sum((1,2))-lost.sum((1,2))
    if blocks:
        delta = sum(np.split(delta,4))
    return (dict(errors=int((~good_a)[use].sum()),ref_errors=int((~good_b)[use].sum()),
                 gained=int(gained.sum()),lost=int(lost.sum()),net=int(delta.sum()),
                 persistent=int((~good_a).all(2)[use].sum()),ref_persistent=int((~good_b).all(2)[use].sum())),
            delta)


def check(name,d,ids,definition):
    recorded = definition[name]
    switched = name=='switched'
    tests = {}
    main,ablate,insert = (definition[k] for k in ('primary','ablations','replication'))
    for family,pairs,original in [('primary',{k:('axis',k) for k in main},'primary'),
                                  ('ablations',{k:('axis',k) for k in ablate},'ablation'),
                                  ('insertion',{k:(k,v) for k,v in insert.items()},'insertion_tests')]:
        results,raw,reverse = {},{},{}
        for k,(candidate,ref) in pairs.items():
            report,delta = paired(d,ids,candidate,ref,switched)
            measured = recorded['metrics']
            source = measured[k] if family!='insertion' else recorded['replication'][k]
            assert report['net']==source['saved'][0]
            assert report['errors']==measured[candidate]['errors']
            assert report['persistent']==measured[candidate]['persistent']
            assert report['ref_errors']==measured[ref]['errors']
            assert report['ref_persistent']==measured[ref]['persistent']
            assert report['gained']==source['rescue'] and report['lost']==source['harm']
            assert report['net']==report['ref_errors']-report['errors']
            raw[k],reverse[k] = tail(delta)
            report.update(candidate=candidate,reference=ref,nonzero=int(np.count_nonzero(delta)),
                          exact_numerator=raw[k].numerator,exact_denominator=raw[k].denominator,
                          p=float(raw[k]),prespecified_holm=recorded[original][k]['holm'])
            results[k] = report
        adj = adjust(raw)
        rev = adjust(reverse)
        for k,a in results.items():
            a['holm'] = float(adj[k])
            a['reverse_holm_exploratory'] = float(rev[k])
        tests[family] = dict(comparisons=results,
                            changed_005=[k for k,a in results.items() if
                                         (a['holm']<.05)!=(a['prespecified_holm']<.05)],
                            below_005=sum(a['holm']<.05 for a in results.values()))
    return tests


def run():
    stats = json.loads((ROOT/'results.json').read_text(encoding='utf-8'))
    selected = ['truth','common','seed','ok','axis',*stats['primary'],*stats['ablations']]
    with np.load(ROOT/'stable.npz',allow_pickle=False) as f:
        d = {k:f[k] for k in selected}
    assert (d['common'].sum(1)==72).all()
    with np.load(ROOT/'design.npz',allow_pickle=False) as f:
        for k in ('seed','common'):
            np.testing.assert_array_equal(d[k],f[k])
        np.testing.assert_array_equal(np.sort(f['switched'],axis=0),np.broadcast_to(np.arange(96)[:,None],(96,80)))
    out = {'new':check('new',d,slice(0,96),stats),'repeat':check('repeat',d,slice(96,128),stats)}
    with np.load(ROOT/'switched.npz',allow_pickle=False) as f:
        other = {k:f[k] for k in selected}
    for k in ('truth','common','seed','ok','anisodp','dp','fitted','prior_pool'):
        np.testing.assert_array_equal(other[k],d[k][:96])
    out['switched'] = check('switched',other,slice(0,96),stats)
    return out


def self_test():
    from itertools import product
    for values in ([0],[-7,2,0],[5,-1,5,-2],[-8,-1,-9,3,3],[7,1,0,0,4,2]):
        actual = sum(values)
        null = [sum(a*b for a,b in zip(s,values)) for s in product((-1,1),repeat=len(values))]
        right = Fraction(sum(x>=actual for x in null),len(null))
        left = Fraction(sum(x<=actual for x in null),len(null))
        assert tail(values)==(right,left)
    assert tail([1]*96)==(Fraction(1,2**96),Fraction(1))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--record',action='store_true',help='Write the secondary exact statistics')
    args = parser.parse_args()
    self_test()
    report = run()
    target = ROOT/'exact.json'
    if args.record:
        target.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    else:
        assert json.loads(target.read_text(encoding='utf-8'))==report
    for tag,tests in report.items():
        values = tests['primary']['comparisons']['anisodp']
        print(tag,values['errors'],values['ref_errors'],values['net'],values['holm'],
              values['reverse_holm_exploratory'],flush=True)
        for key,test in tests.items():
            print('   ',key,test['below_005'],test['changed_005'])
