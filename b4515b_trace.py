"""Post-test diagnostic of sign errors and readout sensitivity. No new inference."""
import json
from pathlib import Path
from hashlib import sha256
import numpy as np

ROOT = Path('b45/readback')


def path_signs(law, mask, flag, honest, estimate, truth_sign, rate, flips):
    """Read frozen paths, not model weights. Angles are measured, labels only for audit."""
    with np.load(ROOT / (law + '_potential.npz')) as f:
        x = f['center'][mask][honest]
        visible = (f['cuts'][mask][honest] & 3) == 0
        chosen = np.take_along_axis(f['routes'][mask][honest][:, 0, :],
                                    flag[honest][:, None].astype(int), axis=1)[:, 0]
    with np.load(ROOT / (law + '_labels.npz')) as f:
        compatible = f['true_paths'][mask][honest]
        correct = f['truth'][mask][honest]
    k = np.broadcast_to(flips[None, :, None], honest.shape)[honest]
    active = np.ptp(np.sign(rate[honest]), axis=-1) > 0
    z = x[:, 4:, 1] - x[:, 4:, 0]
    axis = z[..., 0] + 1j*z[..., 1]
    net = []
    for path in range(24):
        slots = np.delete(np.arange(5), 1 + path//8)
        sign = np.array([1, *[(-1)**((path >> j) & 1) for j in (2, 1, 0)]])
        p = axis[:, slots]*sign
        net.append(np.angle(p[:, 1:] / p[:, :-1]).sum(1))
    net = np.stack(net, axis=1)
    favored = np.sign(net) == estimate[honest, None]
    true_exit = np.arange(24)[None, :] % 2 == correct[:, None]
    row = np.arange(len(k))
    assert not true_exit[row, chosen].any() and visible[row, chosen].all()
    assert compatible.any(1).all() and not (compatible & ~visible).any()
    has_true = (favored & visible & true_exit).any(1)
    has_ref = (favored & compatible).any(1)
    has_wrong = favored[row, chosen]
    assert not (active & has_true & ~has_wrong).any()
    verified = estimate[honest] == truth_sign[honest]
    out = {}
    for count in np.unique(flips):
        use = k == count
        enabled = use & active
        valid = enabled & verified
        out[str(count)] = dict(errors=int(use.sum()), inactive=int((use & ~active).sum()),
            active_sign_mismatch=int((enabled & ~verified).sum()),
            active_sign_match=int(valid.sum()),
            reference_and_chosen_agree=int((valid & has_ref & has_wrong).sum()),
            both_exits_agree=int((valid & has_true & has_wrong).sum()),
            only_wrong_agrees=int((valid & ~has_true & has_wrong).sum()),
            neither_agrees=int((valid & ~has_true & ~has_wrong).sum()))
    return out


def trace(law):
    with np.load(ROOT / (law + '_labels.npz')) as f:
        mask = f['keep']
        y = f['truth'][mask]
        flag = f['reply'][mask, :, :, 0]
        answer = f['decisions'][mask, :, :, 0]
        ids = f['seed']
    with np.load(ROOT / (law + '_potential.npz')) as f:
        q = f['address'][mask, :, :, 0]
        rate = f['reading'][mask, :, :, 5:, -1]
    target = []
    for j in range(8):
        with np.load(ROOT / 'bank' / f'{law}_{j:02d}.npz') as f:
            np.testing.assert_array_equal(ids[j*80:(j+1)*80], f['seed'])
            target.append(f['target'][:, :, 5:])
    real = np.concatenate(target)[mask]
    a, b, c = np.indices(q.shape)
    truth_sign = np.sign(real[a, c, q])
    estimated_sign = np.sign(rate[a, b, c, q]) * (1 - 2 * flag.astype(int))
    with np.load(ROOT / 'design.npz') as f:
        flips = np.array([int(m).bit_count() for m in f[law + '_patterns']])
    honest = answer[..., 0] != y
    inverted = answer[..., 1] != y
    switches = honest ^ inverted
    result = {}
    for k in np.unique(flips):
        s = np.broadcast_to((flips == k)[None, :, None], y.shape)
        def n(event):
            return int((s & event).sum())
        cases = {}
        for name, event in [('wrong_both', honest & inverted), ('right_both', ~honest & ~inverted),
                            ('wrong_if_honest', switches & honest), ('wrong_if_inverted', switches & inverted)]:
            nonzero = (truth_sign != 0) & (estimated_sign != 0)
            cases[name] = dict(count=n(event),
                correct_sign=n(event & nonzero & (estimated_sign == truth_sign)),
                opposite_sign=n(event & nonzero & (estimated_sign != truth_sign)),
                zero=n(event & ~nonzero))
        assert sum(c['count'] for c in cases.values()) == s.sum()
        entry = dict(n=int(s.sum()), signs=cases,
                     expected20=20*cases['wrong_both']['count'] + 19*cases['wrong_if_honest']['count']
                                + cases['wrong_if_inverted']['count'])
        result[str(k)] = entry
    return result, path_signs(law, mask, flag, honest, estimated_sign, truth_sign, rate, flips)


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    src = (ROOT / 'results.json').read_bytes()
    original = json.loads(src)
    assert original['methods'][0] == 'query'
    out, path_results = {}, {}
    for law in 'TQRJL':
        rows, path_results[law] = trace(law)
        for count, row in rows.items():
            ref = original['scores'][law]['release']['flips'][count]['methods']['query']
            c = row['signs']
            assert row['expected20'] == ref['units20']
            assert c['wrong_both']['count'] + c['wrong_if_honest']['count'] == ref['honest']
            assert c['wrong_both']['count'] + c['wrong_if_inverted']['count'] == ref['inverted']
        out[law] = rows
        for k in (['0', '1', '2'] if law in 'TQ' else ['0', '1']):
            print(law, k, 'count/correct direction/reversed/zero',
                  [list(v.values()) for v in rows[k]['signs'].values()])
    record = dict(source=sha256(src).hexdigest(), scope='Post hoc, released rows, no selection',
                  policy='query', laws=out, path_signs=path_results)
    (ROOT / 'trace.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8', newline='\n')


if __name__ == '__main__':
    main()
