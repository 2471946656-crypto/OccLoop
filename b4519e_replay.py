"""Independent B45.19e pixel, schedule and risk replay. Uses only pre-19e software."""
import numpy as np
from b4518_core import same
import b4518_optics as optics
import b4519b_check as role
import b4519c_check as prior
from b4519c_check import I, R, M, L, H, ROW
from b4519d_optics import mod

RATE = np.pi/1.864
CLOCKS = prior.CLOCKS+['Mean', 'Peak', 'Gap', 'Pair', 'Pooled', 'Open', 'Shield']


def phases(t, law, short, u, v):
    rise = role.rise
    if law.startswith('F'):
        x, pause = t, .54
        p = .54*v
        q = (.983*v-.368*p)/.615
        assert ((t <= 1.38) | (t >= 1.39)).all()
        common = np.where(t <= 1.38, p*rise(t-1.012), .983*v-q*(2-t))
    else:
        x, pause = t-1, .46
        p = {'D':.05+1.4*u, 'N':1.52+.12*np.sin((u-.8)*np.pi/.15),
             'K':np.pi/(1.896 if short else 1.864)}[law[0]]
        r = 1.39-.15*np.cos((u-.8)*np.pi/.15) if law[0] == 'N' else p
        assert 0 < r <= RATE
        q = (.983*u-.278*p-.145*r)/.543
        assert ((t <= .290) | (t >= .300)).all()
        assert ((t <= .435) | (t >= .445)).all()
        common = np.select([t <= .290, t <= .435], [p*rise(t-.012), .278*p+r*(t-.295)],
                           default=.983*u-q*rise(.988-t))
    gap = .016 if short else 0.
    stop = pause+gap/2
    resume = pause-gap/2
    first = np.where(x <= pause/2, rise(x-.012), stop-.034-rise(stop-x-.012))
    second = np.where(x <= (1+pause)/2, rise(x-resume-.012), 1-resume-.034-rise(1-x-.012))
    rate = np.pi/(2*(.932+gap))
    assert .012-gap/2 > 0 and 0 < min(p, q) <= max(p, q) <= RATE and 0 < rate <= RATE
    return common, (first+second)*rate


def trajectory(raw, i, law):
    """Rebuild both clean worlds and the two perturbed banks in complex form."""
    r, angle, sign, first, u, v, mx, my, dx, dy = raw['parameters'][i]
    rate = np.pi/1.864
    assert 2*r >= .14 and rate*r+abs(dx+1j*dy) <= .16
    assert u*(1+.017*1.5/.16) < rate and 6*.017*u/.16**2 < 100*rate
    optics.close([r*rate+abs(dx+1j*dy), 2*r, r*np.hypot(100*rate, rate**2),
                  rate, 100*rate], raw['envelope'][i], 1.e-12)
    t = optics.TIME[:, None]+raw['width'][i, :, None]*optics.TICKS
    tau = np.clip((-.04-t)/.16, 0., 1.)
    prev = -u*(role.rise(-.012-t)+.017*tau**2*(3-2*tau))
    advance, split = phases(t, law, raw['short'][i], u, v)
    optics.close(split[-1], np.pi/2)
    center = mx+1j*my+t*(dx+1j*dy)
    direction = np.array([first, -first])[:, None, None]
    pointer = r*np.exp(1j*(angle+sign*(prev+advance+direction*split)))
    observed = raw['actual'][i]
    optics.close(observed[..., 0]+1j*observed[..., 1],
                 np.stack([center+pointer, center-pointer], -1)[:, :, 4])
    rng = np.random.default_rng([451908, int(raw['seed'][i])])
    offsets = rng.choice([-1., 1.], 8)*rng.uniform(.008, .105, 8)
    if raw['common'][i]:
        offsets[4:] = offsets[:4]
    same(offsets.reshape(2, 4), raw['offset'][i])
    branches = [pointer]
    for delta in np.split(offsets, 2):
        altered = pointer.copy()
        for j, value in zip([5, 6, 8, 9], delta, strict=True):
            altered[:, j] *= np.exp(1j*value)
        branches.append(altered)
    z = np.concatenate(branches)
    moved = center+(raw['jitter'][i, :, 0]+1j*raw['jitter'][i, :, 1])[:, None]
    return np.stack([moved+z, moved-z], -1)


def encode(x):
    idx = np.zeros(len(x), int)
    for v, edges in zip(x.T, [[4, 8, 12, 20, 35], [6, 15, 35], [50, 90, 120], [8]], strict=True):
        idx *= len(edges)+1
        for edge in edges:
            idx += v >= 1000*edge
    return idx


def metric(raw, out, b, spec, photo):
    entry, planes = photo
    link = prior.sources(b, raw, prior.risk.CASE, prior.review.SCHEDULES[0])[0]
    origin = entry[I, R]
    frame = planes[link[:, 0], [0, 1]]
    a = origin@np.r_[1., spec['still']]
    w = spec['moving']
    u = mod(frame@np.r_[1., w[:-1]]-a)*np.sign(out['state'][I, R, 2:3])
    limit = .358*RATE
    slow = .358*np.pi/1.896
    delta = w[-1]*(.021*3/16)*np.clip(u.sum(1)/.716, .72, RATE)*raw['polarity'][I, 5]
    values = []
    for sign in [-1, 1]:
        x = u[:, 0]+sign*delta
        y = u[:, 1]-sign*delta
        best = np.clip((x+y)/2, .358*.72, limit)
        g = np.maximum(abs(x-best), abs(y-best))
        dx = abs(x-x.clip(slow, limit))
        dy = abs(y-y.clip(slow, limit))
        values.append([g, np.minimum(dx, dy), np.maximum(dx, dy),
                       (np.minimum(x, y)-limit).clip(min=0.)])
    return np.rint(np.min(values, axis=0).T*1000000).astype(int)


def timing(out, x, rule):
    same(out['residual'], x)
    idx = encode(x)
    same(out['cell'], idx)
    selected = rule['selected']
    turn = out['turn']
    z = np.min(turn, 1) >= 0
    speeds = .72+np.arange(65)*(RATE-.72)/64
    score = np.ones((len(I), len(speeds)))
    for eye in turn.T:
        score *= 50/(np.pi*(1+(50*(eye[:, None]-.358*speeds))**2))
    danger = out['likelihood'][:, 1]  # independently checked in prior.check_timing
    compare = [2*score.mean(1) > danger, 2*score.max(1) > danger]
    def active(name):
        p = selected[name]
        return ((x[:, 0] >= p['tau']*1000) & (x[:, 1] >= p['delta']*1000)
                & (x[:, 2] <= 120000))
    limit = active('Shield')
    cnt = np.array(rule['events'])
    margin = cnt[..., 1]-selected['Shield']['penalty']*cnt[..., 2]
    r, s = [(margin[0]+margin[t])[idx] for t in (1, 2)]
    avoid = (r <= 0) | (s <= 0)
    rows = compare+[~active('Gap'), ~active('Pair'), ~limit | (r+s <= 0), avoid, ~limit | avoid]
    result = (np.array(rows).T & z[:, None]).astype(int)
    same(result, out['added_times'])
    return result


def inspect_block(raw, out, truth, clocks, stats):
    # Independently address each bit instead of reversing conditional arrays.
    outcomes = []
    for k in range(2):
        good = ((M > 0) & (raw['flip'][I] == out['address'][:, k]+1)).astype(int)
        pair = []
        for bit in [good, 1-good]:
            assigned = np.column_stack([out['policies'][ROW, k, :, bit], out['extra'][:, k],
                                        out['added'][:, k], out['joint'][ROW, k, :, bit]])
            assert np.all((out['mask'][:, k, None] & (1 << assigned)) != 0)
            pair.append(assigned != truth[:, None])
        outcomes.append(np.stack(pair))
    def reduce(z):
        return z.reshape(40, 256, *z.shape[1:]).sum(1)
    def total(z):
        return 19*z[0].astype(int)+z[1]
    items = []
    ref = np.where(clocks[None, :, 3:4], outcomes[1], outcomes[0])
    spent = np.equal(L, 0).astype(int)+np.equal(H, 0)
    for clock in clocks.T:
        cur = np.where(clock[None, :, None], outcomes[1], outcomes[0])
        win, lose = total(ref & ~cur), total(cur & ~ref)
        active = (clock == 0) & (clocks[:, 3] == 1)
        change = np.column_stack([active, active*win[:, -1], active*lose[:, -1]])
        breakdown = [reduce(change*(spent == j)[:, None]) for j in range(3)]
        fallback = ~np.isin(out['native'][ROW, clock], [1, 2, 3])
        items.append(dict(score=reduce(total(cur)), wait=reduce(clock), recover=reduce(win),
                          damage=reduce(lose), spent=np.stack(breakdown, 1),
                          native_miss=reduce(fallback)))
    results = {k:np.stack([a[k] for a in items], 1) for k in items[0]}
    a, b = [p[:, :, -1] for p in outcomes]
    val = [np.ones(len(I)), total(~a & b), total(a & ~b)]
    code = 192*I+out['cell'].astype(int)
    hist = np.zeros((40, 192, 2, 3), int)
    for k, use in enumerate([clocks[:, 3] == 1, (clocks[:, 3] == 1) & (clocks[:, -1] == 0)]):
        for j, w in enumerate(val):
            counts = np.bincount(code[use], weights=w[use], minlength=40*192)
            hist[:, :, k, j] = counts.reshape(40, 192)
    stats['shift_rows'] += len(I)
    stats['shift_timings'] += 7*len(I)
    stats['conditional_selections'] += clocks.size*27*2
    return dict(results, bins=hist)
