"""OccLoop B45.18 streaming C and H, with G for comparison. NumPy only.

Required files are stream.py, network.json and the frozen B45.17 online.py
(sibling or ../reference/online.py). No simulator, labels, or frame bank.
State represents one sequence. It issues no hardware commands or releases.
"""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
BASE = '007eb5903ccec4745dcbaa8ac6f26c1f9ef6911d848c6dffe1805e8f2dc78604'
CANONICAL = 'bc19f126d3e37c46b472ae21d28175b52fdee91476a6974a2aed8843283ca1a4'
COMMON = (-1., -.75, -.5, -.25, 0., .375)
REST = {'014': (.75, 1.625, 2.), '034': (1.25, 1.625, 2.)}


def _components():
    path = HERE/'online.py'
    if not path.exists():
        path = HERE.parent/'reference'/'online.py'
    if sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest() != BASE:
        raise ValueError('Incorrect B45.17 optics code')
    spec = importlib.util.spec_from_file_location('occloop_b4517', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    net = json.loads((HERE/'network.json').read_bytes())
    if net['source'] != CANONICAL or net['protocol'] != 'B45.18':
        raise ValueError('Unexpected network release')
    return module, net


base, net = _components()


def _memory(fixed, h, center, history, previous, width, sign):
    v = previous[:, :, 1]-previous[:, :, 0]
    phase = np.arctan2(v[..., 1], v[..., 0])
    speed = ((np.diff(phase, axis=1)+np.pi/2) % np.pi-np.pi/2)@np.array([1.2, 1.6, 1.2])
    z = base.batch(fixed, h, center, speed, np.array([.375*width*sign]))
    hist, terms = base.prior(history)
    scale = base.solve(hist+z['H'], z['g'])
    a = z['u']-base.inner(scale, z['z']+terms)
    b = z['h']-base.inner(scale, z['g'])
    level = (a/b.clip(min=1.e-8)).clip(-3., 4.)
    power = b.clip(min=0.)/z['var']
    x = base.expand(level, power)[0]
    return np.array([x@base.WEIGHTS-base.CUTOFF,
                     x@net['fisher']['weights']-net['fisher']['cut'], speed[0]])


def _angle(p):
    axis = p[..., 1, :]-p[..., 0, :]
    return np.arctan2(axis[..., 1], axis[..., 0])


def _clock(z, a, b):
    m, f, speed = z
    turn = _angle(b)-_angle(a)-.375*speed
    d = abs((turn+np.pi/2) % np.pi-np.pi/2)
    log = np.log1p(100*d)
    x = np.array([m, f, abs(speed), d, log, min(.1, d), d < .025, d < .05, m*log, f*log])
    weights = net['C']
    out = float(((x-weights['mean'])/weights['scale'])@weights['weights']+weights['bias'])
    if not np.isfinite(out):
        raise ArithmeticError('Nonfinite timing output')
    return ('034' if out >= 0 else '014'), out


def _identity(z, centers, measurements, times, mask):
    m, f, speed = z
    sign = 1. if speed >= 0 else -1.
    a = _angle(centers[4:])
    rotation = sign*(a[1:]-a[0])
    parts = [np.array([m, f, abs(speed)]), times[5:8]]
    for t in (rotation, sign*(a[1:4]-a[4]), sign*np.diff(a)):
        parts.extend([np.sin(2*t), np.cos(2*t)])
    parts.extend([sign*measurements[:, 0], sign*measurements[:, 1]])
    features = np.concatenate(parts)
    x = (features-net['H']['mean'])/net['H']['scale']
    a, b, c, d = (np.asarray(w) for w in net['H']['mlp'])
    score = float(np.tanh(x@a+b)@c+d[0])
    if not np.isfinite(score) or mask not in (1, 2, 3):
        raise ArithmeticError('No admissible estimate')
    fallback = int(np.cos(rotation[-1]) < 0)
    chosen = fallback ^ int(score >= 0)
    return chosen if mask == 3 else int(mask == 2)


class Request:
    """A charged status request. H ignores the bit. G supplies its own conditional answer."""
    def __init__(self, seconds, mask, value, guard):
        self.seconds = float(seconds)
        self.candidates = tuple(i for i in (0, 1) if mask & (1 << i))
        self.value = int(value)
        self.guard = tuple(int(i) for i in guard)
        if not all(a in self.candidates for a in (self.value, *self.guard)):
            raise ArithmeticError('Predicted an excluded identity')

    def resolve(self, bit):
        if not isinstance(bit, (int, np.integer)) or bit not in (0, 1):
            raise ValueError('Expected a single execution bit')
        return dict(retained=list(self.candidates), ambiguous=len(self.candidates) == 2,
                    forced_H=self.value, forced_G=self.guard[bit])


class Stream:
    """Pass one stereo pair per call. Instantiate a new Stream for each sequence."""
    __slots__ = ('_hom', '_history', '_center', '_rate', '_memory', '_count', '_clock')

    def __init__(self, hom):
        self._hom = np.asarray(hom, dtype=float)[None].copy()
        if (self._hom.shape != (1, 2, 3, 3) or not np.isfinite(self._hom).all() or
                np.any(abs(np.linalg.det(self._hom)) < 1.e-12)):
            raise ValueError('Expected two finite, invertible nominal projections')
        self._history = np.zeros((1, 16, 5))
        self._center = np.full((1, 9, 2, 2), np.nan)
        self._memory = np.full(3, np.nan)
        self._rate = np.full((5, 2), np.nan)
        self._clock = None
        self._count = 0

    @property
    def expected_seconds(self):
        if self._count == 9:
            return None
        if self._count < 6:
            return COMMON[self._count]
        return REST[self._clock][self._count-6]

    @property
    def state_bytes(self):
        """Numeric history buffers. Excludes camera matrix, weights, Python and working memory."""
        return self._history.nbytes+self._center.nbytes+self._rate.nbytes+self._memory.nbytes

    def push(self, gray, width, polarity, seconds):
        j = self._count
        if j >= 9:
            raise RuntimeError('Sequence already complete')
        if base._scalar(seconds) != self.expected_seconds:
            raise ValueError('Unexpected time or wrong schedule')
        w, p = base._scalar(width), base._scalar(polarity)
        if not .020 <= w <= .022 or (j >= 5 and w != .021) or p not in (-1., 1.):
            raise ValueError('Unexpected exposure command')
        image = np.asarray(gray)
        if image.shape != (2, 120, 160) or image.dtype != np.uint8:
            raise ValueError('Expected one uint8 stereo pair')
        clock, answer = self._clock, None
        with np.errstate(invalid='raise', divide='raise', over='raise'):
            obs = base._read(image, self._hom)
            if j < 5:
                fixed = base.adjust(image[None], self._hom, obs['center'][:, 0])[0]
                obs = base._read(fixed, self._hom)
            c = obs['center'][:, 0]
            if j < 4:
                history = base.update(self._history, base.batch(fixed, self._hom, c))
                if not np.isfinite(history).all():
                    raise ArithmeticError('Invalid optical history')
            else:
                obs.update(width=np.array([[w]]), polarity=np.array([[p]]))
                signals = base.readings(obs, base.METER)[0, 0]
                rate = np.array([signals[8], np.median(signals[:8])])
                if not np.isfinite(rate).all():
                    raise ArithmeticError('Invalid angular rate')
                if j == 4:
                    mem = _memory(fixed, self._hom, c, self._history, self._center[:, :4], w, p)
                    if not np.isfinite(mem).all():
                        raise ArithmeticError('Invalid memory features')
                if j == 5:
                    clock, margin = _clock(self._memory, self._center[0, 4], c[0])
                    answer = dict(clock=clock, remaining_seconds=list(REST[clock]), margin=margin)
                if j == 8:
                    # Finish on copies so a rejected sample cannot partially advance the state.
                    times = np.array(COMMON+REST[clock])
                    xy, rates = self._center.copy(), self._rate.copy()
                    xy[:, 8] = c
                    rates[4] = rate
                    q, mask, guard, _ = base._finish(xy, rates[None, 1:, 0], times)
                    pick = _identity(self._memory, xy[0], rates, times, int(mask[0]))
                    answer = Request(times[5+int(q[0])], int(mask[0]), pick, guard[0])
        if j < 4:
            self._history[:] = history
        else:
            self._rate[j-4] = rate
            if j == 4:
                self._memory[:] = mem
        self._center[:, j] = c
        self._clock = clock
        self._count += 1
        return answer


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sample')
    parser.add_argument('--bit', type=int, choices=(0, 1))
    args = parser.parse_args()
    with np.load(args.sample, allow_pickle=False) as f:
        if set(f) != {'gray', 'hom', 'width', 'polarity', 'times'}:
            raise ValueError('Camera-only file required')
        stream = Stream(f['hom'])
        n = len(f['times'])
        if n not in (6, 9):
            raise ValueError('Supply six pairs to plan or nine pairs to recover')
        for i, row in enumerate(zip(f['gray'], f['width'], f['polarity'], f['times'], strict=True)):
            value = stream.push(*row)
            if i == 5:
                print(json.dumps(value))
            if i == 8:
                print(json.dumps(dict(query_seconds=value.seconds, forced_H=value.value,
                                      retained=value.candidates)))
                if args.bit is not None:
                    print(json.dumps(value.resolve(args.bit)))
