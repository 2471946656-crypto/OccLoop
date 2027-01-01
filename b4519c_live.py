"""One packet at a time. Compare the ambiguity clock with two fixed reference policies."""
import argparse
import json
from pathlib import Path
import numpy as np
from b4519b_live import RoleObserver, Query, SPEC
from b45.timing.dual.observer import stream
from b4519c_policy import clocks, readers, STRATA


class TrustObserver(RoleObserver):
    __slots__ = ('_method',)

    def __init__(self, hom, method='A6'):
        if method not in ('A6', 'D6', 'I'):
            raise ValueError('Unknown timing rule')
        super().__init__(hom)
        self._method = method

    def push(self, gray, width, polarity, seconds):
        reply = super().push(gray, width, polarity, seconds)
        if isinstance(reply, dict):
            acts, score = clocks(np.array([self._memory[2]]), self._center[:, 4],
                                 self._eye[None, :, 0])
            if self._method != 'I':
                self._clock = ('014', '034')[int(acts[0, int(self._method == 'A6')])]
            return dict(method=self._method, clock=self._clock,
                        remaining_seconds=list(stream.REST[self._clock]),
                        phase_hazard_common=score[0].tolist())
        if isinstance(reply, Query):
            mask = sum(1 << i for i in reply.candidates)
            answer, layer = readers(np.array([self._memory[2]]), self._center[:, 4],
                                    self._center[:, 8], self._eye.swapaxes(0, 1)[None],
                                    self._clock == '034', np.array([mask]), SPEC)
            for key, value in zip(['V', 'Rnet', 'D', 'Mix'], answer[0], strict=True):
                if key in reply.picks and reply.picks[key] != value:
                    raise ArithmeticError('Changed original decision')
                reply.picks[key] = int(value)
            reply.layer = STRATA[layer[0]]
        return reply


def replay(packet, bit, method='A6'):
    keys = ('gray', 'width', 'polarity', 'times')
    if set(packet) != {'hom', *keys} or len(packet['times']) not in (6, 9):
        raise ValueError('Provide either the six-pair history or the nine paid pairs')
    receiver = TrustObserver(packet['hom'], method)
    result = {}
    for args in zip(*(packet[k] for k in keys), strict=True):
        reply = receiver.push(*args)
        if isinstance(reply, dict):
            result.update(reply)
        if isinstance(reply, Query):
            result.update(layer=reply.layer, answer=reply.resolve(bit))
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('file', type=Path)
    ap.add_argument('--bit', required=True, type=int, choices=(0, 1))
    ap.add_argument('--method', choices=['A6', 'D6', 'I'], default='A6')
    args = ap.parse_args()
    with np.load(args.file, allow_pickle=False) as f:
        print(json.dumps(replay(f, args.bit, args.method), allow_nan=False))
