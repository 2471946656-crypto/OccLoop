"""B45.18 public paired-world camera samples. No decoding or identity scoring."""
import argparse
from time import perf_counter
import numpy as np
from b4514_bank import inverse_points, setup, unit
from b4514_grid import TAPS, pack, unpack
from b4515i_bank import bodies, RATE, H, DELTA
from b4515k_bank import rotate
from b4515m_camera import config, positions, expose
from b4515m_field import strengths, field
from b4517_sensor import frames_before
from b4517a_capture import HISTORY, PREREQ, ROOT as EXECUTION, api, params
from b4518_core import (ROOT, REPO, REFERENCE, SIZE, SPLITS, LAWS, PLAN, TIMES, SLOTS,
                        TRIGGERS, design_ids, group, check, path, scene, parts,
                        same, save, digest, dump, require)


def prepare():
    assert __debug__ and digest(ROOT/'plan.md') == PLAN
    params()
    api()
    with np.load(REPO/'b45/arrow/design.npz') as f:
        grid = dict(hom=f['hom'], slots=SLOTS, times=TIMES, taps=TAPS, triggers=TRIGGERS)
    for split in SPLITS:
        for tag, value in zip(('seed', 'keep', 'flip'), design_ids(split), strict=True):
            grid[split+'_'+tag] = value
    ids = np.concatenate([grid[split+'_seed'] for split in SPLITS])
    assert len(np.unique(ids)) == sum(SPLITS.values())
    prior = {}
    for folder in (*HISTORY, EXECUTION):
        src = (folder/'design.npz').resolve()
        fields = {}
        with np.load(src) as f:
            for k in f:
                if 'seed' in k.lower():
                    assert np.intersect1d(ids, f[k]).size == 0, (src, k)
                    fields[k] = f[k].size
            if not fields:
                assert folder.name == 'trios' and set(f) == {'d1', 'd2'}
                assert all(v.dtype.kind == 'b' for v in f.values())
        prior[src.relative_to(REPO).as_posix()] = dict(sha256=digest(src), sizes=fields)
    assert len(prior) == 28
    p = ROOT/'design.npz'
    if not p.exists():
        save(p, **grid)
    with np.load(p) as f:
        for k, v in grid.items():
            same(f[k], v)
    base = [*PREREQ, 'b45/reference/calibration.json', 'b4517_memory.py',
            'b4517_sensor.py', 'b4515i_bank.py', 'b4515m_camera.py', 'b4515m_field.py',
            'b4515k_bank.py', 'b4514_bank.py', 'b4514_packets.py', 'b4514_evidence.py',
            'b4515h_policy.py', 'b4515g_policy.py', 'b4515e_policy.py', 'b4515c_policy.py']
    dump(ROOT/'setup.json', dict(plan=PLAN, design=digest(p), history=prior,
                                splits=SPLITS, frozen={f:digest(REPO/f) for f in base}))
    check()
    print('B4518_DESIGN', len(ids), len(prior), sum(sum(v['sizes'].values()) for v in prior.values()),
          digest(p), flush=True)


def geometry(seed, law, base):
    """Original F/D motion and prefix noise. Distinct physical times have their own noise."""
    g = np.random.default_rng([451581, seed])
    r, phi = g.uniform(.09, .093), g.uniform(-np.pi, np.pi)
    sign, first = g.choice([-1, 1], 2)
    u, v = g.uniform(.80, 1.10), g.uniform(.65, 1.05)
    mean = g.uniform(-.055, .055, 2)
    drift = g.uniform(0, .002)*unit(g.uniform(-np.pi, np.pi))
    par = np.array([r, phi, sign, first, u, v, *mean, *drift])
    limits = np.array([r*RATE+np.linalg.norm(drift), 2*r,
                       r*np.hypot(RATE/H, RATE**2), RATE, RATE/H])
    assert limits[0] <= .16 and limits[1] >= .14 and RATE <= 1.70
    sensor = np.random.default_rng([451405, seed])
    width = np.r_[sensor.uniform(.020, .022, 9)[:5], np.full(6, .021)]
    offset = sensor.uniform(.003, .012, (9, 1))*unit(sensor.uniform(-np.pi, np.pi, 9))
    tail = np.random.default_rng([451805, seed])
    post = tail.uniform(.003, .012, (6, 1))*unit(tail.uniform(-np.pi, np.pi, 6))
    jitter = np.vstack([offset[:5], post])
    polarity = np.r_[sensor.choice([-1, 1], 9)[:5], tail.choice([-1, 1], 6)]
    hom = setup(seed, 2, True, base)[0]
    rng = np.random.default_rng([451711, seed])
    beta = rng.choice([-1., 1.])*rng.uniform(.004, .008)
    # Common continuous trajectory is never overwritten by a replacement.
    t = TIMES[:, None]+width[:, None]*TAPS/8
    clean = bodies(t, law, par, np.zeros((2, 11)))[0]
    # Keep the old diagnostic with the original displaced pair and no new impostor.
    early = law.startswith('F')
    h = 1 if early else 3
    peak = RATE*((.75 if early else .25)-2*DELTA-H)
    rotation = np.zeros((2, 11))
    rotation[:, h+5] = sign*((0. if early else 1.)-np.array([first, -first])*peak)
    old = bodies(t, law, par, rotation)[0]
    # Six sources: two true worlds, one random, one neutral, two old worlds.
    poses = np.concatenate([clean[:, 5:], clean[[0, 0], 5:], old[:, 5:]])
    random = np.random.default_rng([451806, seed])
    ghosts = np.stack([random.uniform(-np.pi/2, np.pi/2, 4),
                       random.uniform(-1.4, 1.4, 4)], axis=-1)
    for j, (alpha, speed) in zip(TRIGGERS, ghosts, strict=True):
        stamp = t[j+5]
        base_center = mean+stamp[:, None]*drift
        delta = r*unit(phi+alpha+speed*(stamp-TIMES[j+5]))
        poses[2, j] = base_center[:, None]+np.stack([delta, -delta], axis=1)
        other = 'D' if j < 2 else 'F'
        poses[3, j] = bodies(stamp[None], other, par, np.zeros((2, 1)))[0][0, 0]
    sensed = poses+jitter[None, 5:, None, None]
    return dict(hom=hom, parameters=par, envelope=limits, jitter=jitter, width=width,
                polarity=polarity, beta=beta, actual=clean[:, :, 4], legacy=h,
                ghosts=ghosts, slope=strengths(seed), radiometry=config(seed)), sensed


def integrate(seed, hom, poses, polarity, degraded):
    """Both ramp directions at each physical time, sharing a noise field across worlds."""
    assert poses.shape == (6, 6, 9, 2, 2)
    y, x = np.indices((120, 160))
    out = np.zeros((2, 6, 6, 2, 120, 160), 'u1')
    for cam, h in enumerate(hom):
        u, v, area = inverse_points(x, y, np.linalg.inv(h))
        span = np.sqrt(area)*(1.65 if degraded else 1.22)
        for j in range(6):
            p = poses[:, j]
            lo = p.min((0, 1, 2))-.07-span.max()
            hi = p.max((0, 1, 2))+.07+span.max()
            a, b = np.nonzero((u >= lo[0]) & (v >= lo[1]) & (u <= hi[0]) & (v <= hi[1]))
            dx, dy = u[a, b]-p[..., 0, None], v[a, b]-p[..., 1, None]
            distance = np.sqrt(dx*dx+dy*dy).min(2)
            c = np.clip(.5+(.07-distance)/span[a, b], 0., 1.)
            if degraded:
                c = c*c*(3-2*c)
            raw = np.rint(c*65535).astype('i8')
            mass = 40*raw.sum(1)
            moment = (1-2*cam)*9*polarity[j]*(raw*TAPS[None, :, None]).sum(1)
            signal = np.stack([mass+moment, mass-moment])/(360.*65535.)
            g = np.random.default_rng([451406, seed, 5+j, cam])
            light = g.uniform(120, 218) if degraded else g.uniform(145, 202)
            stripes = np.cos(.42*b+.21*a+g.uniform(0, 2*np.pi))
            gain = light*(1+(.25 if degraded else .12)*stripes**5)
            noise = g.normal(0, 7.5 if degraded else 4., (120, 160))[a, b]
            gray = np.where(signal > 0, np.rint(signal*gain+noise), 0.)
            out[:, :, j, cam][:, :, a, b] = gray.clip(0, 255).astype('u1')
    return out


def capture(seed, law, base):
    data, poses = geometry(seed, law, base)
    one = {k:np.asarray(v)[None] for k, v in dict(seed=seed, **data).items()}
    shift = field('T', data['slope'])
    data['white'] = frames_before(one, 0, [shift]*4, law)
    xyz = positions(one, 0, law)
    rigs = [data['hom'], rotate(data['hom'], data['beta'])]
    data['entry'] = np.stack([expose(seed, h, data['polarity'][4], xyz[None],
                                    data['radiometry'], law.endswith('T'), shift)[0, 0] for h in rigs])
    frames = np.stack([integrate(seed, h, poses, data['polarity'][5:], law.endswith('T'))
                       for h in rigs])
    # Exact byte equality including both cameras, never perceptual hashes.
    link = np.empty(frames.shape[:4], 'i4')
    ids, groups = {}, []
    for point in np.ndindex(link.shape):
        im = frames[point]
        target = ids.setdefault(im.tobytes(), len(ids))
        if target == len(groups):
            groups.append(im)
        link[point] = target
    images = np.stack(groups)
    same(images[link], frames)
    return dict(**data, link=link, length=len(images)), pack(images)


def render(item, law, grid):
    rows, shots = [], []
    start = 0
    for seed in item['seed']:
        row, pixels = capture(int(seed), law, grid['hom'])
        row['link'] += start
        start += row['length']
        rows.append(row)
        shots.append(pixels)
    data = {k:np.stack([v[k] for v in rows]) for k in rows[0]}
    raw = {k:np.concatenate([f[k] for f in shots]) for k in shots[0]}
    assert start == len(raw['counts'])
    return dict(**item, **data, **raw)


def run(split, law=None, start=0, stop=None):
    grid = check()
    if split == 'test':
        require('train')
    lock = ROOT/('bound.json' if split == 'test' else 'train.json')
    if lock.exists():
        raise FileExistsError('This split has already been sealed')
    (ROOT/split).mkdir(exist_ok=True)
    for name, j in parts(split):
        if (law is not None and law != name) or j < start or (stop is not None and j >= stop):
            continue
        begin = perf_counter()
        p = path(split, name, j)
        if not p.exists():
            save(p, **render(group(split, j), name, grid))
        a = scene(split, name, j)
        print('CAMERA', split, name, j, len(a['counts']), p.stat().st_size,
              round(perf_counter()-begin, 2), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('split', choices=['prepare', *SPLITS])
    ap.add_argument('--law', choices=LAWS)
    ap.add_argument('--start', type=int, default=0)
    ap.add_argument('--stop', type=int)
    args = ap.parse_args()
    if args.split == 'prepare':
        prepare()
    else:
        run(args.split, args.law, args.start, args.stop)
