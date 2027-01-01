"""Chronological B45.19d receiver. Only nominal commands and up to nine paid stereo pairs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from b4519c_live import TrustObserver, Query, STRATA, stream
from b4519d_features import stereo
from b4519d_policy import decisions, HEADS


def parameters():
    src = Path(__file__).resolve().parent/'b45/timing/joint/weights.json'
    buf = src.read_bytes().replace(b'\r\n', b'\n')
    if sha256(buf).hexdigest() != '6a1d8e7a83c36ab68c2bf42e78a39201a32029ba8ae336ce6da6f33c92cfdc16':
        raise ValueError('Unexpected optical weights')
    return json.loads(buf)


SPEC = parameters()


class JointQuery(Query):
    def __init__(self, query, picks, ratios):
        mask = sum(1 << i for i in query.candidates)
        super().__init__(query.seconds, mask, query.alarm, query.picks)
        if not np.isin(picks, self.candidates).all() or not np.isfinite(ratios).all():
            raise ArithmeticError('Invalid conditional answer')
        self.layer = query.layer
        self._joint = picks
        self._ratios = ratios

    def resolve(self, bit):
        answer = super().resolve(bit)
        answer['forced'].update({s:int(self._joint[j, bit]) for j, s in enumerate(HEADS)})
        answer['log_ratios'] = {s:float(self._ratios[j, bit]) for j, s in enumerate(HEADS[1:])}
        return answer


class JointObserver(TrustObserver):
    __slots__ = ('_phot', '_polar')

    def __init__(self, hom, method='A6'):
        super().__init__(hom, method)
        self._phot = np.full((5, 2, 8), np.nan)
        self._polar = np.zeros(5, 'i1')

    @property
    def state_bytes(self):
        return super().state_bytes+self._phot.nbytes+self._polar.nbytes

    def push(self, gray, width, polarity, seconds):
        j = self._count
        if 4 <= j < 9:
            frame = stereo(np.asarray(gray)[None], self._hom)[0]
        query = super().push(gray, width, polarity, seconds)
        if j >= 4:
            self._phot[j-4] = frame
            self._polar[j-4] = polarity
        if not isinstance(query, Query):
            return query
        late = self._clock == '034'
        active = [3, 2] if late else [1, 2]
        mask = sum(1 << i for i in query.candidates)
        address = (stream.COMMON[5:]+stream.REST[self._clock]).index(query.seconds)
        picks, ratios = decisions(np.array([self._memory[2]]), self._center[:, 4],
                                  self._center[:, 8], self._eye.swapaxes(0, 1)[None],
                                  late, np.array([mask]), np.array([query.picks['V']]),
                                  np.array([STRATA.index(query.layer)]),
                                  self._phot[4 if late else 0][None], self._phot[active][None],
                                  self._polar[active][None], np.array([address]), SPEC)
        return JointQuery(query, picks[0], ratios[0])


def replay(packet, bit, method='A6'):
    keys = ('gray', 'width', 'polarity', 'times')
    if set(packet) != {'hom', *keys} or len(packet['times']) not in (6, 9):
        raise ValueError('Provide only the six-pair prefix or the nine paid pairs')
    receiver = JointObserver(packet['hom'], method)
    result = {}
    for args in zip(*(packet[k] for k in keys), strict=True):
        reply = receiver.push(*args)
        if isinstance(reply, dict):
            result.update(reply)
        if isinstance(reply, JointQuery):
            result.update(layer=reply.layer, answer=reply.resolve(bit), state_bytes=receiver.state_bytes)
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('file', type=Path)
    ap.add_argument('--bit', type=int, choices=(0, 1), required=True)
    ap.add_argument('--method', choices=['A6', 'D6', 'I'], default='A6')
    args = ap.parse_args()
    with np.load(args.file, allow_pickle=False) as f:
        print(json.dumps(replay(f, args.bit, args.method), allow_nan=False))
