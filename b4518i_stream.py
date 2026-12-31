"""Replay one camera-only packet per B45.18 correction group, without identity labels."""
import argparse
import json
from collections import Counter
from itertools import product

import numpy as np

from b4518_core import ROOT, REPO, LAWS, BRIDGE, TIMES, SLOTS, digest, dump, save, same, load
from b4518_runtime import camera
from b45.timing import stable


HERE = ROOT/'repair'


def main(lock, write):
    assert __debug__ and lock == digest(HERE/'bound.json')
    for path, h in json.loads((HERE/'bound.json').read_bytes()).items():
        assert digest(REPO/path) == h
    seeds = load(HERE/'design.npz')['seed']
    selected = []
    for x in seeds:
        rng = np.random.default_rng([451813, x])
        selected.append([int(rng.integers(k)) for k in [4, 2, 2, 2, 8, 2]])
    result = Counter()
    found = {}
    seen = set()
    for block, idx, panel in product(range(10), range(4), range(2)):
        start, end = block*40, (block+1)*40
        stem = f'{LAWS[idx]}_{block:02d}_{"NQ"[panel]}'
        raw, pred = [load(HERE/f'{stem}_{kind}.npz') for kind in ('raw', 'out')]
        same(seeds[start:end], raw['seed'])
        for j, (law, tag, rig, mode, event, world) in enumerate(selected[start:end]):
            if (law, tag) != (idx, panel):
                continue
            index = start+j
            assert index not in seen
            seen.add(index)
            key = (j, rig, mode, event, world)
            clock = int(pred['extra'][key][0])
            slot = int(BRIDGE[clock])
            packet = camera(raw, *key, slot)
            agent = stable.Stream(packet['hom'])
            for number, row in enumerate(zip(packet['gray'], packet['width'], packet['polarity'],
                                             packet['times'], strict=True)):
                assert row[-1] == agent.expected_seconds
                value = agent.push(*row)
                if number == 5:
                    request = value
                    assert value['clock'] == ('014', '034')[clock]
                    same(value['remaining_seconds'], packet['times'][6:])
                    assert value['fallback'] == pred['fallback'][key]
                    assert value['original_clock'] == ('014', '034')[pred['choice'][key][2]]
                    np.testing.assert_allclose(value['limits'], pred['limits'][key], rtol=0., atol=1.e-7)
                elif number < 8:
                    assert value is None
            assert agent.expected_seconds is None
            address = pred['address'][key][clock]
            assert value.seconds == TIMES[SLOTS[slot][5+address]]
            assert sum(1 << b for b in value.candidates) == pred['mask'][key][clock]
            for bit in range(2):
                answer = value.resolve(bit)
                for number, name in [(0, 'G'), (4, 'H')]:
                    assert answer['forced_'+name] == pred['policies'][key][clock, number, bit]
                    result['conditional'] += 1
            result['groups'] += 1
            result[request['clock']] += 1
            fallback = request['fallback']
            result['fallback'] += int(fallback)
            status = None
            if fallback and request['clock'] != request['original_clock']:
                status = 'return'
            elif not fallback and pred['choice'][key][4] != clock:
                status = 'override'
            if status:
                result[status] += 1
                if status not in found:
                    target = HERE/f'example_{status}.npz'
                    if write and not target.exists():
                        save(target, **packet)
                    saved = load(target)
                    assert set(saved) == set(packet)
                    for k, v in packet.items():
                        same(v, saved[k])
                    found[status] = dict(index=index, stem=stem, slot=list(key), digest=digest(target),
                                         clock=request['clock'], fallback=fallback)
    assert len(seen) == result['groups'] == 400 and result['conditional'] == 1600
    record = dict(manifest=lock, checked=dict(result), examples=found,
                  missing=sorted({'return', 'override'}-set(found)))
    path = HERE/'online.json'
    if write:
        dump(path, record)
    assert json.loads(path.read_bytes()) == record
    print('REPAIR_STREAM', json.dumps(record), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='First creation of the examples only')
    parser.add_argument('--lock', required=True)
    args = parser.parse_args()
    main(args.lock, args.write)
