"""Frozen packet interface for B45.18b. No simulator or ground truth imports."""
import numpy as np
from b4513_motion import screen
from b4514_evidence import readings
from b4515h_policy import time_axis
from b4518_core import same
from b4518_read import features, answers, decode
from b4518_schedule import wrap, angle
from b4518d_eyes import tracks, contrast, READERS


def costs(state, center, stamp):
    """Four continuous motion hypotheses. Magnitude inferred from the exit only."""
    a = angle(center[:, 4:])
    signed = np.where(state[:, 2] < 0, -1., 1.)[:, None]*(a[:, 1:]-a[:, :1])
    speed = (wrap(signed[:, 3])+np.pi/2)/.983
    t = stamp[None, 5:8]

    def shift(z):
        return 50*np.clip(z, 0., .010)**2+np.maximum(z-.010, 0.)

    def impulse(start, end):
        return shift(t-start-.012)-shift(t-end+.022)

    squares = []
    for first, mid in [(0., .75), (1., 1.25)]:
        if first == 0.:
            common = speed[:, None].clip(.65, 1.05)*shift(t-1.012)
        else:
            common = speed[:, None].clip(.8, 1.1)*(.983-shift(.988-t))
        pulse = (np.pi/1.864)*(impulse(first, mid)+impulse(mid, first+1))
        for sign in (1., -1.):
            squares.append(wrap(signed[:, :3]-common-sign*pulse)**2)
    return np.stack(squares, 1), np.cos(signed[:, 3]) < 0


def templates(state, center, eyes, stamp):
    fused, anchor = costs(state, center, stamp)
    each = np.stack([costs(state, c, stamp)[0] for c in eyes.swapaxes(0, 1)], 1)
    energy = np.stack([np.sort(fused, axis=-1)[..., :2].sum(2),
                       np.sort(each, axis=-1)[..., :2].sum((1, 3)),
                       np.log1p(each/.02**2).sum((1, 3))], 1)
    winning = energy <= energy.min(2, keepdims=True)+1.e-12
    choice = (winning.argmax(2) % 2 == 0) ^ anchor[:, None]
    return choice.astype('i1'), energy


def physical(center, stamp):
    """Screen each distinct trajectory independently of any other trial."""
    flat, lookup = np.unique(center.reshape(len(center), -1), axis=0, return_inverse=True)
    with time_axis(stamp):
        p = screen(flat.reshape(-1, 9, 2, 2))
    good = p['valid'] & p['prefix'] & p['unique']
    valid = (p['cuts'] & 3) == 0
    mask = valid[:, ::2].any(1).astype('i1')+2*valid[:, 1::2].any(1).astype('i1')
    return np.where(good, mask, 4)[lookup], p['cuts'][lookup]


def joint(masks):
    """Allow different omitted times in each eye. Fail open and log any conflict."""
    assert masks.shape == (len(masks), 2)
    both = masks[:, 0] & masks[:, 1]
    alarm = (~np.isin(masks, [1, 2, 3])).any(1) | (both == 0)
    return np.where(alarm, 3, both).astype('i1'), alarm


def restrict(raw, mask):
    return np.where(mask[:, None, None] == 3, raw,
                    (mask[:, None, None] == 2).astype('i1'))


def compare(state, obs, single, stamp, models, prior, learned):
    """Rank only one paid observation history. Responses for both possible bits."""
    mid = obs['center']
    assert np.isfinite(mid).all() and np.isfinite(single).all()
    eyes = tracks(mid, single)
    separate, cuts = physical(eyes.reshape(-1, 9, 2, 2), stamp)
    separate = separate.reshape(-1, 2)
    mask, alarm = joint(separate)
    native, old_cuts = physical(mid, stamp)
    use = np.isin(native, [1, 2, 3])
    rate = readings(obs, models[-1][0]['meter'])
    answer_at = np.abs(rate[:, 5:, 8]).argmax(1).astype('i1')
    t, energy = templates(state, mid, eyes, stamp)
    # A fused path is a precondition of the old DP and hybrid. If missing,
    # both receive the full two-camera motion template, with no sample dropped.
    gb = np.broadcast_to(t[:, 1:2, None], (len(state), 2, 2)).copy()
    if use.any():
        original = decode({k:v[use] for k, v in obs.items()}, stamp, models)
        same(original['address'], answer_at[use])
        same(original['mask'], native[use])
        same(original['cuts'], old_cuts[use])
        assert original['available'].all()
        gb[use] = original['policies'][:, :2]
    x, anchor = features(state, mid, rate, stamp)
    gap = contrast(single)
    free = np.full(len(x), 3, 'i1')
    ranked, scores = [], []
    for z, spec in [(x, prior), (np.column_stack([x, np.zeros_like(gap)]), learned['K']),
                    (np.column_stack([x, gap]), learned['J'])]:
        pred, score = answers(z, anchor, free, spec)
        ranked.append(pred[:, 1])
        scores.append(score[:, 1])
    raw = np.concatenate([gb, np.stack(ranked, 1), np.repeat(t[:, :, None], 2, 2)], 1)
    assert raw.shape == (len(mid), len(READERS), 2)
    same(raw[:, 1:, 0], raw[:, 1:, 1])
    return dict(address=answer_at, native=native, separate=separate, mask=mask, alarm=alarm,
                cuts=cuts.reshape(-1, 2, 24), fused_cuts=old_cuts, raw=raw,
                policies=restrict(raw, mask), margins=np.column_stack(scores), energy=energy)
