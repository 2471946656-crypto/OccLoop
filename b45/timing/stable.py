"""B45.18 timing correction U. Uses only an entry summary and the shared sixth exposure.

Stable here means a sign check for one measured angular residual. There is no
certificate for image perturbations, trajectory validity or correct identity.
For a standalone demo use stable.py, stream.py, network.json and online.py.
"""
import argparse
import json
import numpy as np

if __package__:
    from . import stream
else:
    import stream


RADIUS = .375/3
TOLERANCE = 1.e-9


def interval(history, distance, fitted, radius=RADIUS):
    """Infimum and supremum of the frozen C logit as the folded residual varies."""
    z = np.asarray(history, dtype=float)
    d = np.asarray(distance, dtype=float)
    if (d.ndim != 1 or z.shape != (len(d), 3) or not np.isfinite(z).all()
            or not np.isfinite(d).all() or not np.all((d >= 0) & (d <= np.pi/2))
            or not np.isfinite(radius) or not 0 <= radius <= np.pi/2):
        raise ValueError('Invalid optical history, deviation or radius')
    m, f, speed = z.T
    w = np.array(fitted['weights'])/fitted['scale']
    const = fitted['bias']-np.dot(w, fitted['mean'])+w[0]*m+w[1]*f+w[2]*abs(speed)
    c = w[4]+w[8]*m+w[9]*f
    low, high = np.maximum(d-radius, 0.), np.minimum(d+radius, np.pi/2)
    minimum, maximum = np.full_like(d, np.inf), np.full_like(d, -np.inf)
    # Right-open threshold segments. Include a reachable left limit, without
    # introducing an artificial left limit for an interval starting at the jump.
    edges = [0., .025, .05, .10, np.pi/2]
    for j, start in enumerate(edges[:-1]):
        end = edges[j+1]
        present = (high >= start) & ((low < end) if j < 3 else (low <= end))
        a = const+(j == 0)*w[6]+(j <= 1)*w[7]+(j == 3)*.1*w[5]
        b = w[3]+(j < 3)*w[5]
        left, right = np.maximum(low, start), np.minimum(high, end)
        points = [left, right]
        if b != 0.:
            points.append(np.clip(-c/b-.01, left, right))
        for x in points:
            score = a+b*x+c*np.log1p(100*x)
            minimum = np.where(present, np.minimum(minimum, score), minimum)
            maximum = np.where(present, np.maximum(maximum, score), maximum)
    if not np.isfinite([minimum, maximum]).all() or np.any(minimum > maximum):
        raise ArithmeticError('Could not bound the clock prediction')
    return np.column_stack([minimum, maximum])


def decide(history, distance):
    bounds = interval(history, distance, stream.net['C'])
    lo, hi = bounds.T
    fallback = (lo <= TOLERANCE) & (hi >= -TOLERANCE)
    late = (lo > TOLERANCE) | (fallback & (np.asarray(history)[:, 0] >= 0.))
    return late, fallback, bounds


def residual(history, entry, sixth):
    """Unit is radians. Each pair of detected centres is unordered."""
    z = np.asarray(history)
    a, b = np.asarray(entry), np.asarray(sixth)
    if z.ndim != 2 or z.shape[1] != 3 or a.shape != b.shape or a.shape != (len(z), 2, 2):
        raise ValueError('Inconsistent shapes')
    v = stream._angle(b)-stream._angle(a)-.375*z[:, 2]
    return abs((v+np.pi/2) % np.pi-np.pi/2)


class Stream(stream.Stream):
    """Same nine stereo pairs, physical set and conditional answers as B45.18."""
    __slots__ = ()

    def push(self, gray, width, polarity, seconds):
        result = super().push(gray, width, polarity, seconds)
        if not isinstance(result, dict):
            return result
        try:
            z = self._memory[None]
            d = residual(z, self._center[:, 4], self._center[:, 5])
            late, fallback, limits = decide(z, d)
        except (ValueError, ArithmeticError):
            # The parent committed pair six. Undo just this pair if its new policy fails.
            self._count = 5
            self._clock = None
            self._rate[1] = np.nan
            self._center[:, 5] = np.nan
            raise
        self._clock = '034' if late[0] else '014'
        return dict(clock=self._clock, remaining_seconds=list(stream.REST[self._clock]),
                    fallback=bool(fallback[0]), original_clock=result['clock'],
                    deviation=float(d[0]), limits=limits[0].tolist())


def replay(source, bit):
    with np.load(source, allow_pickle=False) as data:
        if set(data) != {'hom', 'gray', 'width', 'polarity', 'times'} or len(data['times']) not in (6, 9):
            raise ValueError('Supply six or nine camera pairs without labels')
        policy = Stream(data['hom'])
        for sample in zip(data['gray'], data['width'], data['polarity'], data['times'], strict=True):
            value = policy.push(*sample)
            if isinstance(value, dict):
                print(json.dumps(value, allow_nan=False))
            elif value is not None:
                print(json.dumps(dict(query_seconds=value.seconds, retained=value.candidates,
                                      forced_H=value.value)))
                if bit is not None:
                    print(json.dumps(value.resolve(bit)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sample')
    parser.add_argument('--bit', type=int, choices=(0, 1))
    args = parser.parse_args()
    replay(args.sample, args.bit)
