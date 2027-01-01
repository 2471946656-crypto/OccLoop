"""Paid chronological input only. Compatible with the original OccLoop stereo packet."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from b4519_live import RiskObserver, Query
from b4519b_reader import read

DIGEST = 'd9387553c74bc4c929bc38404a89edc1730283482d07a84e8b06dc187dc028d9'


def weights():
    path = Path(__file__).resolve().parent/'b45/timing/role/trained.json'
    payload = path.read_bytes().replace(b'\r\n', b'\n')
    if sha256(payload).hexdigest() != DIGEST:
        raise ValueError('Unexpected role head')
    return json.loads(payload)


SPEC = weights()


class RoleObserver(RiskObserver):
    """Keep the same six-pair decision and query. Score only the final paid packet."""
    __slots__ = ()

    def push(self, gray, width, polarity, seconds):
        reply = super().push(gray, width, polarity, seconds)
        if not isinstance(reply, Query):
            return reply
        mask = sum(1 << i for i in reply.candidates)
        answer, margin, role = read(np.array([self._memory[2]]), self._center[:, 4],
                                    self._center[:, 8], self._eye.swapaxes(0, 1)[None],
                                    self._clock == '034', np.array([mask]), SPEC)
        reply.picks['Rnet'] = int(answer[0, -1])
        reply.picks['V'] = int(answer[0, 0])
        reply.split_second_half = bool(role[0, 0])
        reply.margin = float(margin[0, -1])
        return reply


def replay(packet, bit):
    if set(packet) != {'gray', 'hom', 'width', 'polarity', 'times'} or len(packet['times']) not in (6, 9):
        raise ValueError('Need the six-pair prefix or a nine-pair stream')
    observer = RoleObserver(packet['hom'])
    result = {}
    for args in zip(*(packet[k] for k in ('gray', 'width', 'polarity', 'times')), strict=True):
        reply = observer.push(*args)
        if isinstance(reply, dict):
            result.update(reply)
        if isinstance(reply, Query):
            result.update(answer=reply.resolve(bit), split_second_half=reply.split_second_half,
                          Rnet_margin=reply.margin)
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('file', type=Path)
    ap.add_argument('--bit', type=int, required=True, choices=(0, 1))
    args = ap.parse_args()
    with np.load(args.file, allow_pickle=False) as f:
        print(json.dumps(replay(f, args.bit), allow_nan=False))
