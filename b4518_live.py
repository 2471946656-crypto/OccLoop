"""B45.18 camera-only reference. Call after six pairs, then after the chosen nine.

Inputs are observations and nominal calibration only. No world simulator, ordered
identity, membership flag, candidate future frames or status bit is an argument.
The final result exposes a conditional answer table, not permission to release.
"""
import argparse
import json
import numpy as np
from b4514_grid import pack
from b4515h_policy import read, decode, METHODS
from b4515h_bank import params
from b4517a_core import api
from b4518_core import ROOT, TIMES, SLOTS, STATIC, OLD, READERS, digest
from b4518_schedule import history, clock_features, clocks
from b4518_read import features, answers

FIELDS = {'gray', 'hom', 'width', 'polarity', 'times'}


def checked(packet, size):
    if set(packet) != FIELDS:
        raise ValueError('Expected only gray, hom, width, polarity and times')
    gray, hom, width, polarity, times = (packet[k] for k in ('gray', 'hom', 'width', 'polarity', 'times'))
    if not (gray.shape == (size, 2, 120, 160) and gray.dtype == np.uint8 and
            hom.shape == (2, 3, 3) and width.shape == polarity.shape == times.shape == (size,)):
        raise ValueError('Invalid packet, count or camera calibration')
    if not (np.isfinite(hom).all() and np.isin(polarity, (-1, 1)).all() and
            (width[:5] >= .020).all() and (width[:5] <= .022).all() and (width[5:] == .021).all()):
        raise ValueError('Invalid calibration or exposure commands')
    if not np.array_equal(times[:6], TIMES[:6]):
        raise ValueError('Expected the four historical frames, entry and first common probe')
    return gray, hom, width, polarity, times


class Observer:
    def __init__(self):
        p = ROOT/'model.json'
        if (ROOT/'train.json').exists():
            manifest = json.loads((ROOT/'train.json').read_bytes())
            if manifest['b45/timing/model.json'] != digest(p):
                raise ValueError('Unexpected model version')
        self.model = json.loads(p.read_bytes())
        self.engine = api()
        self.old = params()

    def _clock(self, gray, hom, width, polarity):
        if len(gray) != 6 or len(width) != 6 or len(polarity) != 6:
            raise ValueError('Exactly six pairs are needed')
        info, p = history(gray[None, :5].copy(), hom[None], width[None, :5].copy(), polarity[None, :5].copy(),
                          self.old[-1][0]['meter'], self.engine)
        # Old extraction API expects nine; duplicate the one observed probe only.
        q = read(dict(**pack(np.repeat(gray[None, 5:6], 9, 1)), hom=hom[None],
                      polarity=np.full((1, 9), polarity[5]), width=np.full((1, 9), width[5])))
        x = clock_features(info, p['center'][:, 4], q['center'][:, 0])
        index, logit = clocks(x, self.model['timing'])
        return int(index[0, -1]), info, float(logit[0, -1])

    def choose(self, packet):
        gray, hom, width, polarity, _ = checked(packet, 6)
        k, _, margin = self._clock(gray, hom, width, polarity)
        return dict(clock=STATIC[k], remaining_seconds=TIMES[SLOTS[k, 6:]].tolist(), margin=margin)

    def recover(self, packet):
        gray, hom, width, polarity, times = checked(packet, 9)
        k, state, _ = self._clock(gray[:6].copy(), hom, width[:6].copy(), polarity[:6].copy())
        if not np.array_equal(times, TIMES[SLOTS[k]]):
            raise ValueError('Submitted times do not match the six-pair decision')
        balanced = gray.copy()
        balanced[:5] = self.engine._normalize(gray[None, :5], hom[None])[0]
        obs = dict(**pack(balanced[None]), hom=hom[None], width=width[None], polarity=polarity[None])
        base = decode(obs, times, self.old)
        x, bit = features(state, base['center'], base['reading'], times)
        y, _ = answers(x, bit, base['mask'], self.model['reader'])
        options = base['policies'][0, [METHODS.index(v) for v in OLD]]
        values = np.concatenate([options, y[0]], axis=0)
        mask = int(base['mask'][0])
        valid = [i for i in (0, 1) if (1 << i) & mask]
        if not np.isin(values, valid).all():
            raise ArithmeticError('Prediction outside retained set')
        return dict(clock=STATIC[k], query_seconds=float(times[5+base['address'][0]]),
                    retained=valid, ambiguous=len(valid) != 1,
                    conditional={name:v.tolist() for name, v in zip(READERS, values, strict=True)})


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('mode', choices=['choose', 'recover'])
    ap.add_argument('input', help='NPZ with only gray, hom, width, polarity, times')
    args = ap.parse_args()
    with np.load(args.input, allow_pickle=False) as f:
        camera = dict(f)
    observer = Observer()
    print(json.dumps(getattr(observer, args.mode)(camera), ensure_ascii=False, allow_nan=False))
