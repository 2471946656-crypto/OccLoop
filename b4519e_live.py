"""Online observer for the new clocks. Only six stereo pairs when choosing pair seven."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from b4519_policy import turns
from b4519d_live import JointObserver, JointQuery, SPEC, stream
from b4519e_policy import ADDED, decisions, risks


def parameters():
    file = Path(__file__).resolve().parent/'b45/timing/riskshift/timing.json'
    buf = file.read_bytes().replace(b'\r\n', b'\n')
    if sha256(buf).hexdigest() != '5754aade7beabc696cf8ee162b462f9b91f6846e4ec6d15c1836ab9b9aec4169':
        raise ValueError('Unknown timing parameters')
    return json.loads(buf)


MODEL = parameters()
PROB = risks(MODEL)


class Observer(JointObserver):
    __slots__ = ('_policy',)

    def __init__(self, hom, method='Shield'):
        if method not in ADDED:
            raise ValueError('Unsupported policy')
        super().__init__(hom, 'A6')
        self._policy = method

    def push(self, gray, width, polarity, seconds):
        response = super().push(gray, width, polarity, seconds)
        if not isinstance(response, dict):
            return response
        velocity = np.array([self._memory[2]])
        turn = turns(velocity, self._center[:, 4], self._eye[None, :, 0])
        late, z, x, box = decisions(turn, velocity, self._phot[:1], self._phot[1:2],
                                    self._polar[1:2], SPEC['Joint'], MODEL)
        self._clock = ('014', '034')[int(late[0, ADDED.index(self._policy)])]
        return dict(method=self._policy, clock=self._clock,
                    remaining_seconds=list(stream.REST[self._clock]), z_late=bool(z[0]),
                    residual_urad=x[0].tolist(), cell=int(box[0]),
                    rescue_harm=PROB[box[0]].tolist() if z[0] else None)


def replay(packet, bit, method='Shield'):
    keys = ('gray', 'width', 'polarity', 'times')
    if set(packet) != {'hom', *keys} or len(packet['times']) not in (6, 9):
        raise ValueError('Only the six-pair prefix or the nine paid pairs accepted')
    receiver = Observer(packet['hom'], method)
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
    ap.add_argument('--method', choices=ADDED, default='Shield')
    args = ap.parse_args()
    with np.load(args.file, allow_pickle=False) as f:
        print(json.dumps(replay(f, args.bit, args.method), allow_nan=False))
