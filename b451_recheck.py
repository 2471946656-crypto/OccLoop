"""Check the paired pixels, branch masks and matched H comparison from the published arrays."""
import json
import numpy as np
from b451_grid import BASE,FOLDS,file,PAIRS,STAMPS,P
from b451_bank import trajectory

def bank_audit():
    tally = dict(paired_clean=0,unchanged_outer=0,unchanged_inside=0,changed_inside=0,
                 checked_paths=0,truth_warnings=0)
    for j in range(FOLDS['T']):
        with np.load(file('T',j)) as f:
            reference = f['frames']
            ids = f['side']
            truth = f['truth']
        for name in 'TJHS':
            with np.load(file(name,j)) as f:
                if name in 'THJ':
                    np.testing.assert_array_equal(f['truth'],truth)
                if name in 'HJ':
                    raw = f['frames']
                    np.testing.assert_array_equal(reference[:,:10],raw[:,:10])
                    tally['unchanged_outer'] += len(raw)*10
                if name=='H':
                    changed = (raw[:,10:]!=reference[:,10:]).any((-1,-2,-3))
                    expected = np.tile(np.arange(6)//3,2)[None,:]==ids[:,None]
                    np.testing.assert_array_equal(changed,expected)
                    tally['unchanged_inside'] += int((~changed).sum())
                    tally['changed_inside'] += int(changed.sum())
                    tally['paired_clean'] += len(raw)
                p = f['motion']
                coords = trajectory(p,name=='S',STAMPS)
                np.testing.assert_allclose(coords,f['actual'],atol=1.e-12)
                assert (f['limits'][:,0]>=.15).all() and (f['limits'][:,1]<=.57).all()
                det = f['restored'][:,[4,5]]
                closest = np.linalg.norm(det[:,:,:,None]-coords[:,[4,5],None,:],axis=-1).argmin(3)
                for k,warning in enumerate(f['uncertain']):
                    if not warning:
                        arrival,exit_ = closest[k]
                        np.testing.assert_array_equal(arrival[P[f['truth'][k]]],exit_)
                    else:
                        tally['truth_warnings'] += 1
                tally['checked_paths'] += len(p)
    return tally


def masks():
    stats = json.loads((BASE/'results.json').read_text(encoding='utf8'))
    sup = json.loads((BASE/'supplement.json').read_text(encoding='utf8'))
    num = 0
    with np.load(BASE/'frozen.npz') as cfg:
        for d in 'TJHS':
            with np.load(BASE/f'{d}.npz') as f,np.load(BASE/f'guard_{d}.npz') as g:
                selected = np.flatnonzero(f['keep'])
                truth = f['truth'][selected]
                for k in ['dp','physical','learned',*['guard_'+name for name in g.files]]:
                    if k.startswith('guard_'):
                        code = k[6:]
                        m = g[code][selected]
                        reference = sup[d][code]['menu']
                    else:
                        m = f[k][selected,:,1:7]<=cfg[k+'_single']
                        reference = stats[d]['released'][k]['menu']['union']
                    # Independent loop over menu choices. No prediction or reporting helpers.
                    absent = np.zeros(len(selected),bool)
                    singleton = wrong = failures = 0
                    for i,j in PAIRS:
                        u = np.maximum(m[:,:,i],m[:,:,j])
                        miss = ~u[np.arange(len(u)),:,truth]
                        absent |= miss.any(1)
                        failures += int(miss.sum())
                        one = u.sum(2)==1
                        singleton += int(one.sum())
                        wrong += int((one&miss).sum())
                    assert (reference['carriers'],reference['single'],reference['false_single'],
                            reference['excluded'])==(int(absent.sum()),singleton,wrong,failures)
                    num += len(selected)*2*len(PAIRS)
    return num


if __name__=='__main__':
    audit = bank_audit()
    audit.update(released_union_decisions=masks())
    print(audit)
    (BASE/'recheck.json').write_text(json.dumps(audit,indent=1)+'\n',encoding='utf8')
