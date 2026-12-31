"""B45.18, one optional decision at t=0.375. Frozen optical history and competing clocks."""
import json
import numpy as np
from b4514_grid import pack
from b4515h_policy import read
from b4517_memory import enrollment, decision
from b4517_calcheck import activate, FROZEN
from b4518_core import (REFERENCE, PRIOR, BRIDGE, SLOTS, CLOCKS,
                        roster, feed, digest, same)


def wrap(x):
    return (x+np.pi/2) % np.pi-np.pi/2


def angle(center):
    v = center[..., 1, :]-center[..., 0, :]
    return np.arctan2(v[..., 1], v[..., 0])


def history(gray, hom, width, polarity, meter, engine):
    """Only the four reference frames, coded entry and nominal metadata."""
    n = len(hom)
    assert gray.shape == (n, 5, 2, 120, 160) and width.shape == polarity.shape == (n, 5)
    f = REFERENCE/'calibration.json'
    assert digest(f) == FROZEN
    pars = json.loads(f.read_bytes())['fitted']['memory']
    meta = dict(hom=hom, width=width, polarity=polarity)
    balanced = engine._normalize(gray, hom)
    before = enrollment(balanced[:, :4], meta)
    state = decision(balanced, meta, meter, before)['memory']
    values = activate(state, pars)
    memory, fisher = values[:, 6], values[:, 5]
    # Same measurements as the deployed B45.17 prefix, including history velocity.
    fill = np.array([0, 1, 2, 3, 4, 4, 4, 4, 4])
    packet = dict(**pack(balanced[:, fill]), hom=hom, width=width[:, fill], polarity=polarity[:, fill])
    past = {k:v[:, :5] for k, v in read(packet).items() if k in ('center', 'diff', 'info')}
    info = np.stack([memory, fisher, before['b']], axis=-1)
    assert np.isfinite(info).all()
    return info, past


def tail_measure(counts, index, pixels, length, hom):
    """A measurement depends on exactly one pair. Pad the old nine-pair API by repetition."""
    assert len(length) == len(hom) and length.sum() == len(counts)
    packets = (length+8)//9
    offset = np.cumsum(length)-length
    order = np.concatenate([o+np.arange(9*n) % s for o, n, s in zip(offset, packets, length, strict=True)])
    first = np.concatenate([np.arange(n*9) < s for n, s in zip(packets, length, strict=True)])
    same(order[first], np.arange(len(counts)))
    source = (order[:, None]*2+np.arange(2)).ravel()
    lens = counts.ravel().astype('i8')
    size = lens[source]
    starts = np.cumsum(lens)-lens
    pos = np.repeat(starts[source]-(np.cumsum(size)-size), size)+np.arange(size.sum())
    blank = np.ones((packets.sum(), 9))
    camera = dict(index=index[pos], pixels=pixels[pos], counts=size.reshape(-1, 9, 2),
                  hom=np.repeat(hom, packets, axis=0), width=blank, polarity=blank)
    measures = read(camera)
    return {k:v.reshape(-1, *v.shape[2:])[first] for k, v in measures.items()
            if k in ('center', 'diff', 'info')}


def measure_all(raw, meter, engine):
    # Bank preparation only. No image id, condition id or bank statistics cross the model boundary.
    pairs = []
    for rig in range(2):
        image = np.concatenate([raw['white'], raw['entry'][:, rig:rig+1]], axis=1)
        pairs.append(history(image, raw['hom'], raw['width'][:, :5], raw['polarity'][:, :5], meter, engine))
    state = np.stack([v[0] for v in pairs], axis=1)
    past = {k:np.stack([v[1][k] for v in pairs], axis=1) for k in pairs[0][1]}
    suffix = tail_measure(raw['counts'], raw['index'], raw['pixels'], raw['length'], raw['hom'])
    return state, past, suffix


def clock_features(state, entry, probe):
    """No knowledge of shots after the common first probe, even when scoring all actions."""
    assert entry.shape == probe.shape == (len(state), 2, 2) and state.shape[1] == 3
    memory, fisher, b = state.T
    delta = angle(probe)-angle(entry)
    deviation = abs(wrap(delta-.375*b))
    small = np.log1p(deviation/.01)
    x = np.column_stack([memory, fisher, abs(b), deviation, small, np.minimum(deviation, .10),
                         (deviation < .025), (deviation < .05), memory*small, fisher*small])
    assert np.isfinite(x).all()
    return x


def lookup(raw, state, past, suffix):
    i, rig, mode, event, world = roster()
    # Every deferred clock spends its sixth pair at 0.375, the first post-entry ordinal.
    reverse = (mode*(raw['flip'][i] == 1)).astype(int)
    variant = np.where(event == 8, world+4,
                       np.where(event == 0, 2, np.where(event == 4, 3, world)))
    first = raw['link'][i, rig, reverse, variant, 0]
    return clock_features(state[i, rig], past['center'][i, rig, 4], suffix['center'][first])


def clocks(x, model):
    """Old, Memory, Fisher, Rule, Prefix, Phase, C. No truth, physics id or replies."""
    assert x.ndim == 2 and x.shape[1] == 10
    early = x[:, :3].copy()
    m, f = early.T[:2]
    r = model['Rule']
    plain = [PRIOR[(m >= 0).astype(int)], BRIDGE[(m >= 0).astype(int)],
             BRIDGE[(f >= 0).astype(int)]]
    rule = (x[:, 3] <= r['residual']) & (m >= r['memory'])
    pred = [linear(early, model['Prefix']), linear(x, model['Phase']), linear(x, model['C'])]
    result = np.column_stack([*plain, BRIDGE[rule.astype(int)],
                              *[BRIDGE[(v >= 0).astype(int)] for v in pred]])
    assert result.shape == (len(x), len(CLOCKS)-10)
    return result.astype('u1'), np.column_stack(pred)


def linear(x, spec):
    z = (x-spec['mean'])/spec['scale']
    return z@spec['weights']+spec['bias']


def logistic(x, y):
    """Ridge logistic regression. Unpenalized intercept, fixed strength, double precision."""
    mean, std = x.mean(0), x.std(0).clip(min=1.e-6)
    design = np.column_stack([(x-mean)/std, np.ones(len(x))])
    weight = np.zeros(design.shape[1])
    penalty = np.diag(np.r_[np.full(design.shape[1]-1, .002), 0.])
    for _ in range(40):
        p = 1/(1+np.exp(np.clip(-design@weight, -50, 50)))
        h = design.T@(design*(p*(1-p))[:, None])/len(y)+penalty
        grad = design.T@(p-y)/len(y)+penalty@weight
        step = np.linalg.solve(h, grad)
        weight -= step
        if abs(step).max() < 1.e-10:
            break
    assert np.isfinite(weight).all() and abs(grad).max() < 1.e-8
    return dict(mean=mean.tolist(), scale=std.tolist(), weights=weight[:-1].tolist(),
                bias=float(weight[-1]), gradient=float(abs(grad).max()))


def examples(raw, law, x):
    """Train only. Exact equality of lossless stereo exposures, never the law as input."""
    i, r, m, e, w = roster()
    twins = []
    for k in BRIDGE:
        images = feed(raw['link'], raw['flip'], i, r, m, e, w, SLOTS[k])
        twins.append((images[0::2] == images[1::2]).all(1).repeat(2))
    a, b = twins
    event = (a != b) & (e < 8)
    # For a pivotal pair, both hidden worlds present exactly the same decision point.
    same(x[::2][event[::2]], x[1::2][event[1::2]])
    return x[e < 8], (a & ~b)[e < 8], event[e < 8], np.full((e < 8).sum(), law[0] == 'D')


def fit_clocks(data):
    x, y, use, phase = (np.concatenate(col) for col in zip(*data, strict=True))
    assert use.sum() and 0 < y[use].sum() < use.sum()
    grid = []
    # Smaller thresholds first for fully specified tie breaking.
    for residual in [0., .01, .015, .02, .025, .03, .04, .05, .075, .10, .15, .2, .3, .6, 1.6]:
        for cut in [-10., -2., -1.25, -1., -.75, -.5, -.25, 0., .25, .5, .75, 1., 1.25, 2., 10.]:
            pick = (x[use, 3] <= residual) & (x[use, 0] >= cut)
            grid.append((int((pick != y[use]).sum()), residual, cut))
    error, residual, cut = min(grid)
    return dict(Prefix=logistic(x[use, :3], y[use]), C=logistic(x[use], y[use]),
                Phase=logistic(x, phase), Rule=dict(residual=residual, memory=cut,
                error=error, candidates=len(grid)), examples=len(y), pivotal=int(use.sum()),
                late=int(y[use].sum()))
