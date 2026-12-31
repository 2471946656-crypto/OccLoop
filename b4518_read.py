"""B45.18 identity readers. Neither timing decisions nor identity features receive the answer bit."""
import numpy as np
from b4514_evidence import readings
import b4515h_policy as old
from b4518_core import SLOTS, TIMES, OLD, roster, feed, same
from b4518_schedule import angle

ORDER = [old.METHODS.index(k) for k in OLD]
WIDTH = 32


def packet(raw, past, suffix, order, cases, images):
    i, r = cases
    select = dict(width=raw['width'][i][:, order], polarity=raw['polarity'][i][:, order])
    for key in ('center', 'diff', 'info'):
        select[key] = np.concatenate([past[key][i, r], suffix[key][images]], axis=1)
    return select


def decode(obs, stamp, params):
    """Same path tests, query and conditional answers as b4515h_policy.decode after read()."""
    pair, gate, (model, ties) = params
    with old.time_axis(stamp):
        raw = old.policy(obs, model, ties)
        d = {k:v[:, None, None] for k, v in raw.items()}
        d.update(old.infer(old.inputs(d), pair, gate))
        d.update(old.speed.intervene(d['center'], d['cuts'], d['table']))
        d.update(old.turns.expand(d))
    v = {k:d[k][:, 0, 0] for k in ('mask', 'cuts', 'address', 'available', 'reading')}
    v['policies'] = d['policies'][:, 0, 0, ORDER]
    assert v['policies'].shape == (len(obs['center']), 3, 2)
    same(v['policies'][:, 1, 0], v['policies'][:, 1, 1])
    return v


def features(state, center, reading, times):
    """Unoriented angle increments, expressed in the direction of pre-entry motion.

    Projecting to the nearest representative at exit makes the latent half-turn a
    binary label. Reordering a measured pair cannot change any angular feature.
    """
    n = len(state)
    assert center.shape == (n, 9, 2, 2) and reading.shape == (n, 9, 9)
    assert times.shape == (9,) and times[4] == 0 and times[8] == 2
    mem, fisher, speed = state.T
    direction = np.where(speed < 0, -1., 1.)[:, None]
    axes = angle(center[:, 4:])
    turn = direction*(axes[:, 1:]-axes[:, :1])
    step = direction*np.diff(axes, axis=1)
    rel = direction*(axes[:, 1:4]-axes[:, 4:])
    rate = direction*reading[:, 4:, 8]
    median = direction*np.median(reading[:, 4:, :8], axis=2)
    gap = np.broadcast_to(times[5:8], (n, 3))
    x = np.column_stack([mem, fisher, abs(speed), gap,
                         np.sin(2*turn), np.cos(2*turn), np.sin(2*rel), np.cos(2*rel),
                         np.sin(2*step), np.cos(2*step), rate, median])
    anchor = (np.cos(turn[:, 3]) < 0).astype('i1')
    assert x.shape == (n, 38) and np.isfinite(x).all()
    return x, anchor


def examples(raw, state, past, suffix, meter):
    """Fitting only. Both worlds and all clocks, excluding the original diagnostic O."""
    i, rig, mode, event, world = roster()
    take = event < 8
    i, r, m, e, w = (a[take] for a in (i, rig, mode, event, world))
    xs, ys = [], []
    for slots in SLOTS:
        image = feed(raw['link'], raw['flip'], i, r, m, e, w, slots)
        obs = packet(raw, past, suffix, slots, (i, r), image)
        x, anchor = features(state[i, r], obs['center'], readings(obs, meter), TIMES[slots])
        # Only the training procedure can compare measured entry and exit with true order.
        z = raw['actual'][i, w][:, [4, 10]]
        a = obs['center'][:, [4, 8]]
        prod = ((a[:, :, 1]-a[:, :, 0])*(z[:, :, 1]-z[:, :, 0])).sum(-1)
        assert (prod != 0).all()
        truth = (prod[:, 0] < 0) ^ (prod[:, 1] < 0)
        assert (truth[::2] != truth[1::2]).all()
        xs.append(x.astype('f4'))
        ys.append((truth ^ anchor).astype('i1'))
    return np.concatenate(xs), np.concatenate(ys)


def fit(x, y):
    """One common 38-32-1 MLP and a ridge model. All labels have equal weight."""
    n, p = x.shape
    assert n == 480*4*2*2*8*2*10 and p == 38 and y.shape == (n,)
    assert x.dtype == np.float32 and np.isin(y, [0, 1]).all()
    moment = np.zeros((p+1, p+1))
    rhs = np.zeros(p+1)
    for j in range(0, n, 8192):
        z = np.column_stack([x[j:j+8192], np.ones(len(x[j:j+8192]))])
        moment += z.T@z
        rhs += z.T@(2*y[j:j+8192]-1)
    mean = moment[-1, :-1]/n
    scale = np.sqrt(np.maximum(np.diag(moment)[:-1]/n-mean**2, 1.e-8))
    adjust = np.diag(np.r_[1/scale, 1.])
    adjust[-1, :-1] = -mean/scale
    penalty = np.diag(np.r_[np.full(p, .002), 0.])
    ridge = np.linalg.solve(adjust.T@moment@adjust/n+penalty, adjust.T@rhs/n)
    # Fit the nonlinear model in single precision. Inference is in float64 for both.
    x -= mean.astype('f4')
    x /= scale.astype('f4')
    rng = np.random.default_rng(451807)
    weights = [(rng.standard_normal((p, WIDTH))/np.sqrt(p)).astype('f4'),
               np.zeros(WIDTH, 'f4'),
               (rng.standard_normal(WIDTH)/np.sqrt(WIDTH)).astype('f4'), np.zeros(1, 'f4')]
    velocity = [np.zeros_like(w) for w in weights]
    square = [np.zeros_like(w) for w in weights]
    step, epoch_losses = 0, []
    for epoch in range(16):
        rate = .003 if epoch < 10 else .001 if epoch < 14 else .0003
        order = rng.permutation(n)
        cost = 0.
        for start in range(0, n, 2048):
            row = order[start:start+2048]
            z, target = x[row], y[row].astype('f4')
            a, b, c, d = weights
            h = np.tanh(z@a+b)
            s = h@c+d[0]
            cost += float(np.logaddexp(0., (1-2*target)*s).sum(dtype='f8'))
            err = (1/(1+np.exp(np.clip(-s, -40, 40)))-target)/len(row)
            e = err[:, None]*c*(1-h*h)
            grad = [z.T@e+.00003*a, e.sum(0), h.T@err+.00003*c, err.sum().reshape(1)]
            step += 1
            for v, u, w, g in zip(velocity, square, weights, grad, strict=True):
                v *= .9
                v += .1*g
                u *= .999
                u += .001*(g*g)
                w -= (rate/(1-.9**step))*v/(np.sqrt(u/(1-.999**step))+1.e-8)
        assert np.isfinite(cost)
        epoch_losses.append(cost/n)
        print('READOUT_EPOCH', epoch+1, round(cost/n, 6), flush=True)
    return dict(mean=mean.tolist(), scale=scale.tolist(), ridge=ridge.tolist(), examples=n,
                mlp=[v.tolist() for v in weights], training_log_loss=epoch_losses,
                parameters=sum(v.size for v in weights))


def answers(x, anchor, mask, spec):
    """Score the two classes, then intersect the preferred answer with the retained set."""
    assert np.isin(mask, [1, 2, 3]).all()
    z = (x-spec['mean'])/spec['scale']
    ridge = np.asarray(spec['ridge'])
    a, b, c, d = (np.asarray(v) for v in spec['mlp'])
    scores = np.column_stack([z@ridge[:-1]+ridge[-1], np.tanh(z@a+b)@c+d[0]])
    assert np.isfinite(scores).all()
    bit = (scores >= 0).astype('i1') ^ anchor[:, None]
    pick = np.where(mask[:, None] == 3, bit, (mask[:, None] == 2).astype('i1'))
    return np.repeat(pick[:, :, None], 2, axis=-1), scores


def evaluate(raw, state, past, suffix, params, model):
    """Every slate independently. Cache only exactly identical complete camera packets."""
    i, r, m, e, w = roster()
    results = []
    for slots in SLOTS:
        ids = feed(raw['link'], raw['flip'], i, r, m, e, w, slots)
        # Prefix determined solely by (i,r). Polarity/width are fixed within a slate and group.
        _, keep, inv = np.unique(np.column_stack([i, r, ids]), axis=0,
                                 return_index=True, return_inverse=True)
        inv = inv.reshape(-1)
        same(ids[keep][inv], ids)
        pieces = []
        for j in range(0, len(keep), 384):
            rows = keep[j:j+384]
            selected = i[rows], r[rows]
            obs = packet(raw, past, suffix, slots, selected, ids[rows])
            out = decode(obs, TIMES[slots], params)
            x, ref = features(state[selected], obs['center'], out.pop('reading'), TIMES[slots])
            extra, margin = answers(x, ref, out['mask'], model)
            out['policies'] = np.concatenate([out['policies'], extra], axis=1)
            out['score'] = margin
            pieces.append(out)
        results.append({k:np.concatenate([p[k] for p in pieces])[inv] for k in pieces[0]})
    return {k:np.stack([p[k] for p in results], axis=1) for k in results[0]}
