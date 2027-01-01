"""Empirical timing lower bounds with only the paid prefix visible.

The oracle knows counts and labels offline. At run time a single action is
imposed on all rows with identical six-pair input, even across shutter modes,
rigs, motion laws, worlds, fault types, and image degradations. The unrestricted
reader is also required to observe the same paid images and queried bit.
No thresholds, trained model or deployable action table are produced.
"""
import argparse
import numpy as np
from b4518_core import load, same
from b4519_check import symbols
from b4519_witness import true_link
from b4519d_design import verify, HERE, paths, CASE, LAWS, ROWS, CLOCKS, HEADS
from b4519d_score import table

READERS = ['G', 'B', 'M6', 'M8', 'V', 'Rnet', 'Solo', 'Joint']
I, R, M, ARM, L, H, W = CASE


def rows(src, block, token, prefix):
    out = load(block)
    truth = true_link(src, out, ROWS)
    kept = src['keep'][I]
    ids = out['key'][out['lookup']]
    images = token[ids, [0, 1]].transpose(1, 0, 2, 3).reshape(len(I), 2, 8)
    same(images[:, 0, :2], images[:, 1, :2])
    key = np.column_stack([I, prefix[I, R], images[:, 0, :2]])
    execution = (M[:, None] == 1) & (src['flip'][I, None] == out['address']+1)
    score = np.concatenate([out['policies'], np.repeat(np.concatenate(
        [out['extra'], out['added']], axis=2)[..., None], 2, axis=3), out['joint']], axis=2)
    ans = score[:, :, [HEADS.index(s) for s in READERS]]
    err = ans != truth[:, None, None, None]
    given = np.where(execution[..., None], err[..., 1], err[..., 0])
    changed = np.where(execution[..., None], err[..., 0], err[..., 1])
    costs = 19*given+changed
    return [x[kept] for x in (key, images[:, :, 2:], execution, out['address'], ans, truth,
                              out['timings'], costs)]


def classes(data):
    uniq, first, code = np.unique(data, axis=0, return_index=True, return_inverse=True)
    same(uniq, data[first])
    return first, code.ravel()


def minimum(prefix, tail, bit, address, answers, label):
    first, cell = classes(np.column_stack([prefix, tail]))
    same(address, address[first][cell])
    same(answers, answers[first][cell])
    # For each answer, charge the minority mass. Count
    # together both truth values of the queried shutter state at 5% bit noise.
    count = np.bincount(4*cell+2*label+bit, minlength=4*len(first)).reshape(-1, 2, 2)
    weighted = count@np.array([[19, 1], [1, 19]])
    loss = weighted.min(1).sum(1)
    alternative = np.zeros(len(first), 'i8')
    for reply in (0, 1):
        mass = np.where(bit == reply, 19, 1)
        signed = np.bincount(cell, weights=np.where(label, mass, -mass))
        total = np.bincount(cell, weights=mass)
        alternative += ((total-abs(signed))/2).astype('i8')
    same(loss, alternative)
    accum = np.zeros((int(prefix.max())+1, 4), 'i8')
    np.add.at(accum, prefix[first], np.column_stack([loss, np.ones(len(first), int),
              (count.sum(2).min(1) > 0), (count.sum(1).min(1) > 0)]))
    return accum


def shard(j, data, headers, result):
    bank = [load(paths(law, j)[0]) for law in LAWS]
    planes = symbols(bank)
    groups = np.arange(40*j, 40*j+40)
    items = []
    tags = [dict() for _ in groups]
    for law, raw, codes in zip(LAWS, bank, planes, strict=True):
        # Metadata for all eleven possible slots is fixed within each seed.
        for key in ['seed', 'keep', 'hom', 'width', 'polarity']:
            same(raw[key], bank[0][key])
        ids = np.empty((40, 2), int)
        for i, idx in enumerate(groups):
            signature = raw['hom'][i].tobytes(), raw['width'][i, :6].tobytes()
            assert headers.setdefault(signature, idx) == idx
            for r in range(2):
                key = raw['white'][i].tobytes(), raw['entry'][i, r].tobytes()
                ids[i, r] = tags[i].setdefault(key, len(tags[i]))
        for f in paths(law, j)[1:]:
            items.append(rows(raw, f, codes, ids))
    key, tail, bit, address, answers, label, clock, costs = (
        np.concatenate(parts) for parts in zip(*items, strict=True))
    first, code = classes(key)
    same(clock, clock[first][code])
    choices = clock[first]
    observed = np.zeros((len(first), 2, len(READERS)), 'i8')
    np.add.at(observed, code, costs)
    order = np.argsort(code)
    begin = np.r_[0, np.flatnonzero(np.diff(code[order]))+1]
    same(observed, np.add.reduceat(costs[order].astype('i8'), begin, axis=0))
    loose = np.stack([minimum(code, tail[:, k], bit[:, k], address[:, k], answers[:, k], label)
                      for k in (0, 1)], 1)
    assert (loose[:, :, :1] <= observed).all()
    for i in np.flatnonzero(bank[0]['keep']):
        idx = groups[i]
        pos = np.flatnonzero(key[first, 0] == i)
        chosen = choices[pos]
        n = int((key[:, 0] == i).sum())
        assert n == 4096
        free = loose[pos, :, 0]
        optimistic = costs[key[:, 0] == i].min(1).sum(0)
        counts = data['loss'][idx].sum((0, 1, 2))
        for h, name in enumerate(['Pixel', *READERS]):
            matrix = observed[pos, :, h-1] if h else free
            best = int(matrix.min(1).sum())
            actual = matrix[np.arange(len(pos))[:, None], chosen].sum(0)
            if h:
                same(actual, counts[:, HEADS.index(name)])
                assert optimistic[h-1] <= best
            else:
                assert (actual >= data['bounds'][idx, ..., 3].sum(0)*20).all()
            assert best <= actual.min()
            a = chosen[:, 5]
            new = matrix[np.arange(len(a)), a]
            old = matrix[np.arange(len(a)), 1-a]
            result.append(dict(seed=int(data['seed'][idx]), reader=name, n=n, prefixes=len(pos),
                          earlier_classes=loose[pos, 0, 1].sum(), later_classes=loose[pos, 1, 1].sum(),
                          mixed_label_classes=loose[pos, :, 2].sum(),
                          mixed_status_classes=loose[pos, :, 3].sum(),
                          row_min20=int(optimistic[h-1]) if h else '',
                          prefix_min20=best, prefix_would_help=(old < new).sum(),
                          prefix_equal=(old == new).sum(), prefix_would_hurt=(old > new).sum(),
                          **{name+'20':int(value) for name, value in zip(CLOCKS, actual, strict=True)}))


def run(lock):
    verify(lock)
    data = load(HERE/'groups.npz')
    result, headers = [], {}
    for j in (0, 1):
        shard(j, data, headers, result)
    assert len(headers) == 80 and len(result) == 72*9
    table('ceiling', result)
    print('JOINT_PREFIX', len(result), sum(row['prefixes'] for row in result if row['reader'] == 'Pixel'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    run(ap.parse_args().lock)
