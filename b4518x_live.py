"""B45.18b-X. A non-learned two-camera timing control using six acquired stereo pairs."""
import argparse
import json
import numpy as np
from b45.timing.dual.observer import Observer, Query, stream


class Geometric(Observer):
    """Use Q for timing while keeping all three frozen identity readouts."""
    __slots__ = ()

    def push(self, gray, width, polarity, seconds):
        reply = super().push(gray, width, polarity, seconds)
        if not isinstance(reply, dict):
            return reply
        v = self._eye[:, 0, 1]-self._eye[:, 0, 0]
        product = v[0]@v[1]
        squared = (v[0]@v[0])*(v[1]@v[1])
        if not np.isfinite(squared) or squared <= 0.:
            self._count = 5
            self._clock = None
            self._eye[:, 0] = np.nan
            self._rate[1] = np.nan
            self._center[:, 5] = np.nan
            raise ArithmeticError('Invalid axes')
        self._clock = '014' if 2*product**2 < squared else '034'
        return dict(clock=self._clock, remaining_seconds=list(stream.REST[self._clock]),
                    acute_degrees=float(np.degrees(np.arccos(np.clip(abs(product)/np.sqrt(squared), 0., 1.)))))


def replay(source, bit):
    with np.load(source, allow_pickle=False) as f:
        if set(f) != {'gray', 'times', 'width', 'polarity', 'hom'} or len(f['times']) not in (6, 9):
            raise ValueError('Only the scheduled input is accepted')
        agent = Geometric(f['hom'])
        for t in zip(f['gray'], f['width'], f['polarity'], f['times'], strict=True):
            answer = agent.push(*t)
            if isinstance(answer, dict):
                print(json.dumps(answer, allow_nan=False))
            if isinstance(answer, Query):
                print(json.dumps(answer.resolve(bit), allow_nan=False))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('sample')
    ap.add_argument('--bit', type=int, choices=(0, 1), required=True)
    args = ap.parse_args()
    replay(args.sample, args.bit)
