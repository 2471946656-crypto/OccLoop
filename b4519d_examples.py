"""Chronological replay and first-match examples, both helpful and harmful."""
import argparse
from itertools import product
import numpy as np
from b4518_core import dump, save, load, same
from b4519_witness import true_link
from b4519c_examples import packet
from b4519d_design import verify, HERE, CASE, ROWS, LAWS, SHARDS, paths, CLOCKS
from b4519d_policy import HEADS
from b4519d_live import replay, STRATA


def check(raw, out, row, method):
    k = int(out['timings'][row, CLOCKS.index(method)])
    inp = packet(raw, out, row, k)
    short = {s:(v if s == 'hom' else v[:6]) for s, v in inp.items()}
    before = replay(short, 0, method)
    assert before['clock'] == CLOCKS[k] and 'answer' not in before
    verified = []
    for reply in (0, 1):
        result = replay(inp, reply, method)
        assert result['clock'] == before['clock'] and result['layer'] == STRATA[out['layer'][row, k]]
        np.testing.assert_allclose(result['phase_hazard_common'], out['likelihood'][row], atol=1.e-7)
        info = result['answer']
        assert info['query_seconds'] == inp['times'][5+out['address'][row, k]]
        assert sum(1 << x for x in info['retained']) == out['mask'][row, k]
        assert info['alarm'] == out['alarm'][row, k]
        expected = np.r_[out['policies'][row, k, 2:5, reply], out['extra'][row, k, [2, 7]],
                         out['added'][row, k], out['joint'][row, k, :, reply]]
        names = ['H', 'K', 'J', 'V', 'Rnet', 'D', 'Mix', *HEADS]
        same([info['forced'][s] for s in names], expected)
        np.testing.assert_allclose([info['log_ratios'][s] for s in HEADS[1:]],
                                   out['ratio'][row, k, :, reply], rtol=0., atol=1.e-7)
        verified.append(info)
    return inp, dict(clock=before['clock'], method=method, state_bytes=result['state_bytes'],
                     layer=result['layer'], replies=verified)


def keep(tag, raw, out, row, j, law, block, y):
    inp, data = check(raw, out, row, 'A6')
    path = HERE/(tag+'.npz')
    if not path.exists():
        save(path, **inp)
    combined = load(path)
    assert set(combined) == set(inp)
    for s in inp:
        same(inp[s], combined[s])
    i, rig, mode, arm, l, r, w = map(int, CASE[:, row])
    ordinal = int(out['address'][row, out['timings'][row, 5]])
    status = int(mode == 1 and raw['flip'][i] == ordinal+1)
    return dict(shard=j, law=law, short=int(raw['short'][i]), row=int(row), seed=int(raw['seed'][i]),
                block=block, source=('OO', 'PP', 'OP', 'PO')[2*block+arm], rig=rig, mode=mode,
                left='abde'[l], right='abde'[r], world=w, label=int(y[row]), status=status, **data)


def run(lock):
    verify(lock)
    i, rig, mode, arm, left, right, world = CASE
    cases = {}
    count = clashes = 0
    for j, law in product(range(SHARDS), LAWS):
        src, *answers = paths(law, j)
        raw = load(src)
        for block, file in enumerate(answers):
            out = load(file)
            y = true_link(raw, out, ROWS)
            a = out['timings'][:, 5]
            old = out['extra'][ROWS, a, 2] != y
            valid = raw['keep'][i]
            clash = out['layer'][ROWS, a] == 2
            query = out['address'][ROWS, a]
            actual = ((mode == 1) & (raw['flip'][i] == query+1)).astype(int)
            ok = out['joint'][ROWS, a, -1, actual] == y
            inv = out['joint'][ROWS, a, -1, 1-actual] == y
            for source in (0, 1):
                use = valid & (arm == source)
                rng = np.random.default_rng([451931, j, LAWS.index(law), block, source])
                row = rng.choice(ROWS[use])
                for method in ['A6', 'I', 'D6']:
                    check(raw, out, row, method)
                    count += 1
                if (use & clash).any():
                    check(raw, out, rng.choice(ROWS[use & clash]), 'A6')
                    clashes += 1
            for tag, chosen in [('rescued', old & ok), ('damaged', ~old & ~ok),
                                ('depends', ok & ~inv), ('misled', ~ok & inv),
                                ('remains', old & ~ok & ~inv)]:
                match = valid & clash & chosen
                if tag not in cases and match.any():
                    cases[tag] = keep(tag, raw, out, np.flatnonzero(match)[0], j, law, block, y)
    assert count == 192
    dump(HERE/'stream.json', dict(lock=lock, random=count, conflict=clashes, cases=cases))
    print('JOINT_LIVE', count, clashes, list(cases))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--lock', required=True)
    run(ap.parse_args().lock)
