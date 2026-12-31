"""B45.18b, NumPy-only receiver for U with H, K and J.

One chronological stereo pair at a time. No access to the experiment bank,
fault windows, alternate frames, truth, or release list. No device commands.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
if __package__:
    from .. import stable
else:
    sys.path.insert(0, str(HERE.parent))
    import stable

stream = stable.stream
base = stream.base
WEIGHTS = 'd05a6f45b25a8e6b0a3341c89f2c256bf9a485e0d9ecfbca69275c39b6bad8e5'


def parameters():
    blob = (HERE/'trained.json').read_bytes().replace(b'\r\n', b'\n')
    if sha256(blob).hexdigest() != WEIGHTS:
        raise ValueError('Unknown B45.18b weights')
    weights = json.loads(blob)
    return {k:weights[k] for k in ('K', 'J')}


NET = parameters()


def read_eye(gray, maps, eye):
    copies = np.stack([gray[eye], gray[eye]])
    return base._read(copies, maps[:, [eye, eye]])['center'][0, 0]


def scoring(mem, center, singles, rate, times, mask):
    m, f, speed = mem
    sign = 1. if speed >= 0 else -1.
    a = stream._angle(center[4:])
    offset = sign*(a[1:]-a[0])
    cols = [[m, f, abs(speed)], times[5:8]]
    for diff in [offset, sign*(a[1:4]-a[4]), sign*np.diff(a)]:
        cols.extend([np.sin(2*diff), np.cos(2*diff)])
    cols.extend([sign*rate[:, 0], sign*rate[:, 1]])
    spread = np.sin(stream._angle(singles[0])-stream._angle(singles[1]))**2
    result = {'H':int(stream._identity(mem, center, rate, times, mask))}
    for name in ('K', 'J'):
        net = NET[name]
        x = np.concatenate([*cols, spread if name == 'J' else np.zeros(3)])
        a, b, c, d = map(np.asarray, net['mlp'])
        score = np.tanh((x-net['mean'])/net['scale']@a+b)@c+d[0]
        if not np.isfinite(score):
            raise ArithmeticError('Non-finite margin')
        bit = (score >= 0) ^ (np.cos(offset[-1]) < 0)
        result[name] = int(bit) if mask == 3 else int(mask == 2)
    return result


class Query:
    """One charged query. These three readouts all ignore the returned bit."""
    def __init__(self, seconds, mask, alarm, picks):
        self.seconds = float(seconds)
        self.candidates = tuple(j for j in (0, 1) if mask & (1 << j))
        self.alarm = bool(alarm)
        self.picks = dict(picks)
        if any(v not in self.candidates for v in picks.values()):
            raise ArithmeticError('Ranking outside physical set')

    def resolve(self, bit):
        if not isinstance(bit, (int, np.integer)) or bit not in (0, 1):
            raise ValueError('Supply exactly one execution bit')
        return dict(query_seconds=self.seconds, retained=list(self.candidates),
                    ambiguous=len(self.candidates) == 2, alarm=self.alarm,
                    forced=dict(self.picks))


class Observer(stable.Stream):
    """One instance per sequence. Internal state never contains source images."""
    __slots__ = ('_eye',)

    def __init__(self, hom):
        super().__init__(hom)
        self._eye = np.full((2, 3, 2, 2), np.nan)

    @property
    def state_bytes(self):
        """History buffers only. Excludes weights, calibration and transient work."""
        return super().state_bytes+self._eye.nbytes

    def push(self, gray, width, polarity, seconds):
        j = self._count
        if j < 5:
            return super().push(gray, width, polarity, seconds)
        if j >= 9:
            raise RuntimeError('Sequence already complete')
        im = np.asarray(gray)
        if im.dtype != np.uint8 or im.shape != (2, 120, 160):
            raise ValueError('Expected one stereo pair')
        w, p, t = map(base._scalar, [width, polarity, seconds])
        if w != .021 or p not in (-1., 1.) or t != self.expected_seconds:
            raise ValueError('Incorrect scheduled exposure')
        with np.errstate(invalid='raise', divide='raise', over='raise'):
            if j < 8:
                pair = np.stack([read_eye(im, self._hom, side) for side in (0, 1)])
                # Commit the extra state only once the fused update succeeds.
                result = super().push(im, w, p, t)
                self._eye[:, j-5] = pair
                return result
            obs = base._read(im, self._hom)
            obs.update(width=np.array([[w]]), polarity=np.array([[p]]))
            signals = base.readings(obs, base.METER)[0, 0]
            xy, rate = self._center[0].copy(), self._rate.copy()
            xy[8] = obs['center'][0, 0]
            rate[4] = [signals[8], np.median(signals[:8])]
            times = np.array(stream.COMMON+stream.REST[self._clock])
            paths = np.stack([xy, xy])
            paths[:, 5:8] = self._eye
            try:
                masks = base._routes(paths, times)[1]
                retained = int(masks[0] & masks[1])
            except ValueError as err:
                if str(err) not in ('Unresolved prefix', 'No retained hypotheses'):
                    raise
                retained = 0
            mask = retained or 3
            values = scoring(self._memory, xy, self._eye, rate, times, mask)
            address = int(np.argmax(abs(rate[1:, 0])))
            request = Query(times[5+address], mask, retained == 0, values)
        self._center[0, 8] = xy[8]
        self._rate[4] = rate[4]
        self._count = 9
        return request


def replay(sample, bit):
    with np.load(sample, allow_pickle=False) as data:
        if set(data) != {'hom', 'gray', 'width', 'polarity', 'times'} or len(data['times']) not in (6, 9):
            raise ValueError('Supply six or nine pairs and nominal metadata only')
        policy = Observer(data['hom'])
        for row in zip(data['gray'], data['width'], data['polarity'], data['times'], strict=True):
            result = policy.push(*row)
            if isinstance(result, dict):
                print(json.dumps(result, allow_nan=False))
            if isinstance(result, Query):
                print(json.dumps(result.resolve(bit), allow_nan=False))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('sample')
    p.add_argument('--bit', type=int, choices=(0, 1), required=True)
    a = p.parse_args()
    replay(a.sample, a.bit)
