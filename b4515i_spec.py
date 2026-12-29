"""B45.15i predetermined orders, files and comparison endpoints."""
from pathlib import Path
from b4515h_spec import (ALL, SELECT, INDEX, H, DELTA, RATE, CLOCKS, Q, load, digest,
                         CONTROLLERS as OLD)

ROOT = Path(__file__).resolve().parent/'b45'/'onset'
DEV, N, SHARD = 320, 720, 40
LAWS = ('E', 'F', 'D', 'Z', 'FT', 'DT')
POPS = {k:[k] for k in LAWS}
POPS.update(ED=['E','D'], FD=['F','D'], T=['FT','DT'], EZ=['E','Z'])
METERS = ['fit', *OLD[4:-1]]
ABS = ['abs_'+k for k in METERS]
ALIGN = ['aligned_'+k for k in METERS]
ABS_CLASSIC = ABS[1:]
CLASSIC = ABS_CLASSIC + ALIGN[1:] + ['position','fisher']
MODELS = ['fisher','point','paired']
FIT = ABS + ALIGN + ['position'] + MODELS
ACTIVE = OLD[:-1] + FIT + ['absbest','classic']
CONTROLLERS = ACTIVE + ['oracle']
DGP = ('ED', 'FD', 'T')
DP = 'one_guard_dp'
LEARN = 'one_pair'
TESTS = [('ED', a, DP, 'absbest', DP) for a in ('learned','abs_fit')]
for reference in ('classic','fisher','point','abs_fit'):
    TESTS.extend((k,'paired',DP,reference,DP) for k in DGP)
TESTS.extend((k,'paired',LEARN,'paired',DP) for k in DGP)
TESTS.extend((k,'paired',DP,'position',DP) for k in DGP[1:])
TESTS.extend((k,'paired','ramp','paired','flat') for k in DGP[1:])
TESTS.extend((k,'paired',LEARN,'classic',DP) for k in DGP)


def bank(k,j):
    return ROOT/'bank'/f'{k}_{j:02d}.npz'


def useful(k):
    if k not in LAWS:
        raise ValueError(k)
    return 1 if k[0] in 'EF' else 2
