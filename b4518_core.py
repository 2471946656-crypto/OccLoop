"""B45.18 protocol, immutable shards and split identifiers. No sensor or model imports."""
from itertools import combinations
import json
import numpy as np
from b4517a_core import REPO, REFERENCE, digest, dump, save, load, same

ROOT = REPO/'b45'/'timing'
PLAN = '76acd5cd9eea81e09cbbf24a411d45197162f77ecc860cb15234e9e6532449b3'
SIZE = 40
SPLITS = {'fit': 480, 'dev': 240, 'test': 960}
LAWS = ('F', 'D', 'FT', 'DT')
RIGS = ('C', 'J')
ARMS = ('R', 'M', 'O')
TIMES = np.array([-8, -6, -4, -2, 0, 3, 6, 8, 10, 13, 16])/8
TRIGGERS = np.array([0, 1, 3, 4])
EVENT = np.array([0, 1, 3, 4, 0, 1, 3, 4, -1])
STATIC = [''.join(str(v) for v in comb) for comb in combinations(range(5), 3)]
SLOTS = np.array([[0, 1, 2, 3, 4, *(5+int(x) for x in k), 10] for k in STATIC])
CLOCKS = STATIC + ['Old', 'Memory', 'Fisher', 'Rule', 'Prefix', 'Phase', 'C']
READERS = ['G', 'B', 'P', 'K', 'H']
OLD = ['one_guard_dp', 'one_blind', 'one_pair']
BRIDGE = np.array([STATIC.index(k) for k in ['014', '034']])
PRIOR = np.array([STATIC.index(k) for k in ['013', '134']])
FILE = ('plan.md', 'setup.json', 'design.npz')
FIXED = ('model.json', 'develop.json', 'compare.json')
assert len(CLOCKS) == 17 and len(STATIC) == 10


def design_ids(split):
    s = list(SPLITS).index(split)
    count = SPLITS[split]//20

    def order(key):
        return np.stack([np.random.default_rng([key, s, b]).permutation(20)
                         for b in range(count)])

    seed = (1471800000 + 1000000*s + 100*np.arange(count)[:, None] + order(451801)).ravel()
    keep = (order(451802) < 18).ravel()
    flip = np.array([np.random.default_rng([451803, u]).integers(1, 5) for u in seed], 'i1')
    assert (keep.reshape(-1, 20).sum(1) == 18).all() and len(seed) == SPLITS[split]
    return seed, keep, flip


def parts(split):
    return [(law, j) for law in LAWS for j in range(SPLITS[split]//SIZE)]


def path(split, law, j, kind='raw'):
    if (law, j) not in parts(split) or kind not in ('raw', 'out'):
        raise ValueError((law, j, kind))
    return ROOT/split/f'{law}_{j:02d}_{kind}.npz'


def group(split, j):
    assert 0 <= j < SPLITS[split]//SIZE
    seed, keep, flip = design_ids(split)
    s = slice(j*SIZE, (j+1)*SIZE)
    return dict(seed=seed[s], keep=keep[s], flip=flip[s])


def scene(split, law, j):
    raw = load(path(split, law, j))
    for k, want in group(split, j).items():
        same(raw[k], want)
    assert raw['link'].shape == (SIZE, 2, 2, 6, 6)
    assert raw['length'].sum() == len(raw['counts'])
    assert raw['counts'].sum() == len(raw['index']) == len(raw['pixels'])
    assert raw['counts'].shape[1:] == (2,)
    return raw


def check():
    if not __debug__:
        raise RuntimeError('Assertions required')
    spec = json.loads((ROOT/'setup.json').read_bytes())
    assert spec['plan'] == PLAN == digest(ROOT/'plan.md')
    assert spec['design'] == digest(ROOT/'design.npz') and spec['splits'] == SPLITS
    grid = load(ROOT/'design.npz')
    same(grid['slots'], SLOTS)
    same(grid['times'], TIMES)
    for split in SPLITS:
        for key, expected in zip(('seed', 'keep', 'flip'), design_ids(split), strict=True):
            same(grid[split+'_'+key], expected)
    for p, h in spec['frozen'].items():
        assert digest(REPO/p) == h, p
    return grid


def manifest(stage):
    if stage not in ('train', 'bound'):
        raise ValueError(stage)
    names = [ROOT/n for n in (*FILE, *FIXED)]
    work = ('fit', 'dev')
    if stage == 'bound':
        names.append(ROOT/'train.json')
        work = ('test',)
    for split in work:
        for law, j in parts(split):
            names.append(path(split, law, j))
            if split != 'fit':
                names.append(path(split, law, j, 'out'))
    scripts = ['core', 'camera', 'schedule', 'read', 'run', 'score']
    names += [REPO/f'b4518_{item}.py' for item in scripts]
    return {p.relative_to(REPO).as_posix(): digest(p) for p in names}


def require(stage):
    check()
    if stage == 'bound':
        require('train')
    where = ROOT/(stage+'.json')
    data = json.loads(where.read_bytes())
    assert data == manifest(stage)
    return digest(where)


def seal(stage):
    target = ROOT/(stage+'.json')
    if stage == 'bound':
        require('train')
    check()
    dump(target, manifest(stage))
    print('SEALED', stage, require(stage))


def roster():
    """Group axes for a single law. No hidden data is supplied to policies."""
    return np.indices((SIZE, 2, 2, 9, 2), dtype=np.int32).reshape(5, -1)


def feed(link, flip, i, rig, mode, event, world, order):
    """Take physical frames. Returned indices are only used for addressing images."""
    # Slots 5:9 are chronological. The reversal position is an execution ordinal.
    post = np.asarray(order)[5:]-5
    state = (mode[:, None] == 1) & (flip[i, None] == np.arange(1, 5))
    variant = np.where(event[:, None] == 8, 4 + world[:, None],
                       np.where(post == EVENT[event, None], 2 + event[:, None]//4, world[:, None]))
    return link[i[:, None], rig[:, None], state.astype(int), variant, post]


def events(arm):
    k = ARMS.index(arm)
    return slice(k*4, min(9, (k+1)*4))
