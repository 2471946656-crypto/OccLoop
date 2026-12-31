"""Show both fixed ambiguity indicators from the Q receiver. Never acts on them.

Only Python and NumPy, b4518x_live, and the B45.18b observation dependencies
are required. No experiment bank, labels, event positions or model fitting.
"""
import argparse
import json
import numpy as np
from b4518x_live import Geometric, Query, stream
from b45.timing.dual.observer import NET


def indicators(receiver):
    """Inspect a completed sequence without changing its decision or memory."""
    if receiver._count != 9 or receiver._clock not in ('014', '034'):
        raise ValueError('Nine accepted pairs required')
    m, f, speed = receiver._memory
    sign = -1. if speed < 0 else 1.
    times = np.asarray(stream.REST[receiver._clock])
    a = stream._angle(receiver._center[0, 4:])
    delta = (a[1:]-a[0])*sign
    evidence = [[m, f, abs(speed)], [.375, times[0], times[1]]]
    for v in [delta, sign*(a[1:4]-a[-1]), sign*np.diff(a)]:
        evidence.extend([np.sin(2*v), np.cos(2*v)])
    rate = receiver._rate
    diff = stream._angle(receiver._eye[0])-stream._angle(receiver._eye[1])
    acute = np.rad2deg(np.arcsin(np.clip(abs(np.sin(diff)), 0., 1.)))
    z = np.concatenate([*evidence, sign*rate[:, 0], sign*rate[:, 1], np.sin(diff)**2])
    net = NET['J']
    a, b, c, d = map(np.asarray, net['mlp'])
    score = np.tanh(((z-net['mean'])/net['scale'])@a+b)@c+d[0]
    if not np.isfinite(score) or not np.isfinite(acute).all():
        raise ArithmeticError('Non-finite observations')
    preference = float(1/(1+np.exp(-abs(score))))
    return dict(acute_degrees=acute.tolist(), repeated_disagreement=bool((acute > 45).sum() >= 2),
                J_margin=float(score), J_preference=preference, low_J=bool(preference < .95))


def replay(packet, bit):
    if set(packet) != {'gray', 'times', 'width', 'polarity', 'hom'}:
        raise ValueError('Unexpected observation fields')
    receiver = Geometric(packet['hom'])
    for inputs in zip(packet['gray'], packet['width'], packet['polarity'], packet['times'], strict=True):
        value = receiver.push(*inputs)
    hints = indicators(receiver)
    if not isinstance(value, Query):
        raise ValueError('Missing query')
    return dict(clock=receiver._clock, answer=value.resolve(bit), hints=hints)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('packet')
    parser.add_argument('--bit', required=True, choices=[0, 1], type=int)
    args = parser.parse_args()
    with np.load(args.packet, allow_pickle=False) as f:
        print(json.dumps(replay(f, args.bit), ensure_ascii=False, allow_nan=False))
