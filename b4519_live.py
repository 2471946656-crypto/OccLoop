"""Chronological B45.19a receiver. No camera bank, hidden faults or simulation state."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from b45.timing.dual.observer import Observer, Query, stream
from b4518x_signal import indicators
from b4519_policy import decide

WEIGHTS = '7b3cb4d429dd7d497026483770e966cf64dc006feba9706015e83d98e87ba0ee'


def parameters():
    blob = (Path(__file__).resolve().parent/'b45/timing/risk/selector.json').read_bytes()
    if sha256(blob.replace(b'\r\n', b'\n')).hexdigest() != WEIGHTS:
        raise ValueError('Unexpected risk selector')
    return json.loads(blob)


SPEC = parameters()


class RiskObserver(Observer):
    """Make one irrevocable timing decision after pair six."""
    __slots__ = ()

    def push(self, gray, width, polarity, seconds):
        reply = super().push(gray, width, polarity, seconds)
        if not isinstance(reply, dict):
            return reply
        try:
            acts, scores, turn = decide(np.array([self._memory[2]]), self._center[:, 4],
                                         self._eye[None, :, 0], SPEC)
        except (ValueError, ArithmeticError):
            self._count = 5
            self._clock = None
            self._eye[:, 0] = np.nan
            self._rate[1] = np.nan
            self._center[:, 5] = np.nan
            raise
        self._clock = ('014', '034')[int(acts[0, -1])]
        return dict(clock=self._clock, remaining_seconds=list(stream.REST[self._clock]),
                    turns=turn[0].tolist(), early_minus_late=scores[0, :2].tolist())


def replay(packet, bit):
    if set(packet) != {'gray', 'times', 'width', 'polarity', 'hom'} or len(packet['times']) not in (6, 9):
        raise ValueError('Supply six or nine scheduled stereo pairs')
    receiver = RiskObserver(packet['hom'])
    result = {}
    for t in zip(*(packet[k] for k in ('gray', 'width', 'polarity', 'times')), strict=True):
        value = receiver.push(*t)
        if isinstance(value, dict):
            result.update(value)
        if isinstance(value, Query):
            result.update(answer=value.resolve(bit), signals=indicators(receiver))
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('source')
    ap.add_argument('--bit', type=int, choices=(0, 1), required=True)
    args = ap.parse_args()
    with np.load(args.source, allow_pickle=False) as f:
        print(json.dumps(replay(f, args.bit), allow_nan=False))
