"""B45.18 split owner. Train, save conditional decisions, then seal. Never score test identities."""
import argparse
import json
from time import perf_counter
import numpy as np
from b4515h_bank import params
from b4517a_core import api
import b4518_schedule as schedule
import b4518_read as readout
from b4518_core import (ROOT, SIZE, LAWS, parts, path, scene, check, require,
                        same, dump, seal, save, digest)


def train():
    check()
    if (ROOT/'model.json').exists():
        raise FileExistsError('Training already completed')
    weights, engine = params(), api()
    meter = weights[-1][0]['meter']
    timing, start = [], perf_counter()
    x = np.empty((480*4*2*2*8*2*10, 38), 'f4')
    y = np.empty(len(x), 'i1')
    cursor = 0
    for law, j in parts('fit'):
        raw = scene('fit', law, j)
        state, past, suffix = schedule.measure_all(raw, meter, engine)
        observed = schedule.lookup(raw, state, past, suffix)
        timing.append(schedule.examples(raw, law, observed))
        a, b = readout.examples(raw, state, past, suffix, meter)
        x[cursor:cursor+len(a)] = a
        y[cursor:cursor+len(b)] = b
        cursor += len(a)
        print('FIT', law, j, cursor, round(perf_counter()-start, 2), flush=True)
    assert cursor == len(x)
    models = schedule.fit_clocks(timing)
    print('PIVOTAL', models['pivotal'], models['late'], models['Rule'], flush=True)
    readers = readout.fit(x, y)
    dump(ROOT/'model.json', dict(timing=models, reader=readers,
         input_hashes={path('fit', l, j).name:digest(path('fit', l, j)) for l, j in parts('fit')}))
    print('FITTED', digest(ROOT/'model.json'), round(perf_counter()-start, 2), flush=True)


def predict(raw, weights, engine, spec):
    state, past, suffix = schedule.measure_all(raw, weights[-1][0]['meter'], engine)
    x = schedule.lookup(raw, state, past, suffix)
    clock, logit = schedule.clocks(x, spec['timing'])
    decoded = readout.evaluate(raw, state, past, suffix, weights, spec['reader'])
    sh = (SIZE, 2, 2, 9, 2)
    # Index by group, rig, execution, physical intervention, world, static slate, etc.
    rows = {k:v.reshape(*sh, *v.shape[1:]) for k, v in dict(clock=clock, logit=logit, **decoded).items()}
    return dict(state=state, prefix=past['center'], tail=suffix['center'], **rows)


def validate(data):
    sh = (SIZE, 2, 2, 9, 2)
    assert data['clock'].shape == (*sh, 7)
    assert data['policies'].shape == (*sh, 10, 5, 2)
    assert data['cuts'].shape == (*sh, 10, 24)
    assert data['address'].shape == data['mask'].shape == data['available'].shape == (*sh, 10)
    assert np.isin(data['policies'], (0, 1)).all()
    assert np.isin(data['address'], range(4)).all()
    assert np.isin(data['clock'], range(10)).all()
    for j in [1, 3, 4]:
        same(data['policies'][..., j, 0], data['policies'][..., j, 1])


def freeze(split, start=0, stop=None, law=None):
    check()
    if split == 'test':
        require('train')
    if (ROOT/('bound.json' if split == 'test' else 'train.json')).exists():
        raise FileExistsError('Already sealed')
    spec = json.loads((ROOT/'model.json').read_bytes())
    weights, engine = params(), api()
    for l, j in parts(split):
        if (law is not None and l != law) or j < start or (stop is not None and j >= stop):
            continue
        begin = perf_counter()
        a, b = path(split, l, j), path(split, l, j, 'out')
        if not b.exists():
            raw = scene(split, l, j)
            pred = predict(raw, weights, engine, spec)
            validate(pred)
            save(b, **pred)
        with np.load(b, allow_pickle=False) as f:
            validate(f)
        print('PREDICT', split, l, j, a.stat().st_size, b.stat().st_size,
              round(perf_counter()-begin, 2), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=['fit', 'dev', 'test', 'train-lock', 'test-lock'])
    ap.add_argument('--law', choices=LAWS)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--stop', type=int)
    args = ap.parse_args()
    if args.action == 'fit':
        train()
    elif args.action in ('dev', 'test'):
        freeze(args.action, args.start, args.stop, args.law)
    else:
        seal('train' if args.action == 'train-lock' else 'bound')
