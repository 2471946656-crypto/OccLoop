"""Post-score accounting of four-map decisions using the frozen outcomes. No policy calls."""
from pathlib import Path
from hashlib import sha256
from io import StringIO
import sys
import json
import csv
import numpy as np

ROOT = Path(__file__).resolve().parent/'b45'/'value'
SOURCE = '47f63dc319b14a9567eb6c0581d5c500ed1dc6c3ce0f698e328a42b344e1deed'
TAGS = ('same_fixed','same_bit','opposite_fixed','opposite_bit','pair_only_bit','other_only_bit')
REFS = ('local','gate','blind','mixed','anchor')


def item(root, name, key):
    p = root/name
    assert sha256(p.read_bytes()).hexdigest() == key
    return p


def group_rows(score, manifest, law, codes):
    potential = f'{law}_potential.npz'
    labels = f'{law}_labels.npz'
    source = item(ROOT,potential,manifest['sha256'][potential])
    target = item(ROOT,labels,score['labels'][labels])
    with np.load(source) as f, np.load(target) as y:
        z = {k:f[k] for k in ('table','choice','gain','moments','address')}
        for k in ('truth','keep','reply','decisions','physical'):
            z[k] = y[k]
        rates = f['reading'][..., 5:, 8]
        z['read_sign'] = np.sign(np.take_along_axis(rates, z['address'][...,None], -1)[...,0])
    d = {k:v[z['keep']] for k,v in z.items() if k!='keep'}
    n = np.array([int(k).bit_count() for k in codes])
    assert len(d['table']) == 576
    correct_sign = d['read_sign']*(1-2*d['reply'])
    wrong = d['decisions'] != d['truth'][...,None,None]
    signal = d['table'][...,0] != d['table'][...,1]
    assert np.array_equal(signal,wrong[...,0]!=wrong[...,1])
    flags = dict(direction_correct=correct_sign==d['physical'], direction_wrong=correct_sign!=d['physical'])
    # Report transparent packet-level totals for each release stratum.
    masses = np.array([12,3,2,0,0] if law in 'TQ' else [36,9])[n]
    data = dict(wrong=wrong, signal=signal, predicted=d['gain'], **flags)
    def pick(w):
        weight = np.broadcast_to(w[None,:,None], wrong.shape[:3])
        active = weight>0
        return dict(w=weight[active], **{k:v[active] for k,v in data.items()})
    return {law+str(j):pick((n==j).astype(int)) for j in np.unique(n)}, pick(masses)


def gap(row, methods, other, expected):
    base = methods.index(other)
    w = row['w']
    mine = row['wrong'][:,0,:]
    theirs = row['wrong'][:,base,:]
    a, b = row['signal'][:,0], row['signal'][:,base]
    identical = mine[:,0]==theirs[:,0]
    subsets = [~a&~b&identical, a&b&identical, ~a&~b&~identical, a&b&~identical, a&~b, ~a&b]
    assert np.all(np.sum(subsets, axis=0)==1)
    def details(mask):
        t = w*mask
        fixed = t @ (theirs & ~mine)
        harmed = t @ (~theirs & mine)
        diff = harmed-fixed
        return dict(mass=int(t.sum()), honest=int(diff[0]), inverted=int(diff[1]),
                    errors_added20=int(diff @ [19,1]), corrected20=int(fixed @ [19,1]),
                    harmed20=int(harmed @ [19,1]), correct_sign_mass=int(t @ row['direction_correct']))
    cells = {name:details(x) for name,x in zip(TAGS,subsets)}
    total = details(np.ones(len(w),bool))
    assert all(sum(t[key] for t in cells.values())==value for key,value in total.items())
    assert total['errors_added20'] == expected['pair']['units20']-expected[other]['units20']
    for j, k in enumerate(('honest','inverted')):
        assert total[k]==expected['pair'][k]-expected[other][k]
    return dict(total=total,cells=cells)


def interpret(row, methods, score):
    out = {name:gap(row, methods, name, score['methods']) for name in REFS}
    n = score['mass']
    assert n == row['w'].sum()
    used = row['signal'][:,0]
    assert np.sum(row['w'][used]) == score['bit_mass']
    np.testing.assert_allclose(row['predicted'] @ row['w'], score['predicted_gain'], atol=2e-10)
    realized = -out['blind']['total']['errors_added20']
    assert realized==score['realized_gain']['units20']
    return dict(mass=n, bit_mass=score['bit_mass'], predicted_points=100*score['predicted_gain']/n,
                realized_points=5*realized/n, compare=out)


def account(score):
    lock = json.loads(item(ROOT, 'bound.json', score['bound']).read_bytes())
    by_count, full, out = {}, {}, {}
    with np.load(item(ROOT, 'design.npz', lock['sha256']['design.npz'])) as grid:
        for k in 'TQRJL':
            part, full[k] = group_rows(score,lock,k,grid[k+'_patterns'])
            by_count.update(part)
    for k, row in by_count.items():
        table = score['scores'][k[0]]['release']['flips'][k[1]]
        out[k] = interpret(row,score['methods'],table)
    for key, labels in [('primary','QL'),('secondary','TRJ')]:
        combined = {k:np.concatenate([full[l][k] for l in labels]) for k in full['T']}
        out[key] = interpret(combined,score['methods'],score[key])
    return dict(score=SOURCE, rows=out)


def groups(score):
    for name in ('primary','secondary','unfiltered','secondary_unfiltered'):
        yield name, score[name]['groups'], score[name]
    for law in 'TQRJL':
        for label, block in score['scores'][law].items():
            for k,row in block['flips'].items():
                yield law+k+'_'+label, block['groups'], row


def tables(score):
    rates, effects = StringIO(), StringIO()
    wr = csv.writer(rates, lineterminator='\n')
    fe = csv.writer(effects, lineterminator='\n')
    wr.writerow(['stratum','groups','mass','method','wrong_honest','wrong_inverted','expected_wrong_q5',
                 *(f'pct_q{q}' for q in score['q_percent'])])
    fe.writerow(['stratum','groups','mass','mask','contrast','fix_honest','harm_honest','fix_inverted',
                 'harm_inverted','gain_weight_q5','gain_points_q5','interaction_points_q5',
                 'direct_sham_minus_real_points','anchor_sham_minus_real_points'])
    for name,count,row in groups(score):
        n = row['mass']
        for method,v in row['methods'].items():
            wr.writerow([name,count,n,method,v['honest'],v['inverted'],f"{v['units20']/20:.2f}",
                         *(f"{p:.8f}" for p in v['percent'])])
        for tag,z in row['factors'].items():
            sham = z['sham_minus_real20']
            for k, edge in z['edges'].items():
                fix = edge['fix']
                harm = edge['harm']
                fe.writerow([name,count,n,tag,k,fix[0],harm[0],fix[1],harm[1],f"{edge['units20']/20:.2f}",
                             *(f"{v*5/n:.8f}" for v in [edge['units20'],z['interaction20'],sham['D1'],sham['A1']])])
    assert len(rates.getvalue().splitlines())==1117
    assert len(effects.getvalue().splitlines())==541
    return {'errors.csv':rates.getvalue(), 'factors.csv':effects.getvalue()}


def main():
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise RuntimeError('Keep assertions enabled, pass --write only to export')
    score = json.loads(item(ROOT,'results.json',SOURCE).read_bytes())
    detail = account(score)
    files = dict(tables(score), **{'maps.json':json.dumps(detail,indent=2,allow_nan=False)+'\n'})
    for k, doc in files.items():
        path = ROOT/k
        if sys.argv[1:]:
            path.write_text(doc,encoding='utf-8',newline='\n')
        assert path.read_text(encoding='utf-8')==doc
    for name in ('primary','L0','L1','Q0','Q1','Q2'):
        row = detail['rows'][name]
        print(name,'extra error points vs local', {k:round(v['errors_added20']*5/row['mass'],5)
                                                 for k,v in row['compare']['local']['cells'].items()})
    print('Verified 1116 method rows, 540 edge rows and 18 map partitions')


if __name__=='__main__':
    main()
