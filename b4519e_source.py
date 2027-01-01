"""Design, common camera adapter and group separation for B45.19e."""
import json
import numpy as np
from b4518_core import ROOT, REPO, digest, same, load
import b4519d_design as previous
from b4519e_motion import LAWS, FIT, render

HERE = ROOT/'riskshift'
PLAN = '84b581209a0e845be804a419b2e2cfa2a921a5571a8b49758709d1c3bcef9125'
PRIOR = '1b7aa8227acfa47399d609d65207dd0acb6090e08e3d2347104dd460accd9d1e'
CASE, ROWS = previous.CASE, previous.ROWS
SPLITS = {'fit':(1484200000, 13, 6), 'dev':(1484700000, 14, 2), 'test':(1485200000, 15, 4)}
HISTORY = ['probe', 'repair', 'pause', 'dual', 'exchange', 'risk', 'role', 'trust', 'joint']


def design(split):
    first, label, shards = SPLITS[split]
    def order(tag):
        return np.stack([np.random.default_rng([tag, label, j]).permutation(20)
                         for j in range(2*shards)])
    seed = (first+100*np.arange(2*shards)[:, None]+order(451801)).ravel()
    keep = (order(451802) < 18).ravel()
    flip = np.array([np.random.default_rng([451803, i]).integers(1, 5) for i in seed], 'i1')
    def half(tag):
        flag = np.zeros(len(seed), bool)
        for j, b in enumerate(np.arange(len(seed)).reshape(-1, 20)):
            ids = np.random.default_rng([tag, label, j]).permutation(b[keep[b]])
            flag[ids[:9]] = True
            flag[b[~keep[b]][0]] = True
        return flag
    common = half(451805)
    degraded = (np.arange(len(seed))//40 % 2).astype(bool)
    assert (keep.reshape(-1, 20).sum(1) == 18).all()
    assert ((keep & common).reshape(-1, 20).sum(1) == 9).all()
    result = dict(seed=seed, keep=keep, flip=flip, common=common, degraded=degraded)
    if split != 'test':
        result['short'] = half(451804)
    return result


def setup():
    if not __debug__ or digest(HERE/'plan.md') != PLAN or digest(previous.HERE/'bound.json') != PRIOR:
        raise ValueError('Protocol and prior seal must match')
    for src, h in json.loads((previous.HERE/'bound.json').read_bytes()).items():
        if src.endswith(('.py', '.md', '.json', 'design.npz')):
            assert digest(REPO/src) == h, src
    grid, last, role, spec = previous.design()
    origins = [grid[s+'_seed'] for s in SPLITS]+[load(ROOT/d/'design.npz')['seed'] for d in HISTORY]
    same(origins[-1], last['seed'])
    current = np.concatenate([design(s)['seed'] for s in SPLITS])
    assert len(np.unique(np.r_[*origins, current])) == 4200+480
    for name in json.loads((ROOT/'setup.json').read_bytes())['history']:
        with np.load(REPO/name, allow_pickle=False) as f:
            for key in f.files:
                if 'seed' in key.lower():
                    assert not np.isin(current, f[key]).any()
    return grid, role, spec


def part(split, j, law):
    assert 0 <= j < SPLITS[split][2]
    sub = {k:v[j*40:j*40+40] for k, v in design(split).items()}
    if split == 'test':
        assert law in LAWS
        sub['short'] = np.full(40, bool(int(law[1])))
    else:
        assert law in list(FIT)
    return sub


def images(split, j, law, grid):
    raw = render(part(split, j, law), law, grid)
    raw.update(previous.images(raw))
    return raw


def prefix(raw, out):
    """Only the optical measurements available through 0.375 s."""
    i, rig = CASE[:2]
    a, b = out['lookup'][:, :, 0]
    same(a, b)
    ids = out['key'][a]
    return (out['turn'], out['state'][i, rig, 2], raw['entrance'][i, rig],
            raw['planes'][ids, [0, 1]], raw['polarity'][i, 5])
