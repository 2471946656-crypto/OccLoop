"""B45.16: two independent physical adversaries, generic motion, one misspecified duration."""
from pathlib import Path
from hashlib import sha256
import json
import numpy as np
from b4516_schedule import formula

ROOT=Path(__file__).resolve().parent/'b45'/'bursts'
DATA=ROOT/'trial'
TIME=.005
OMEGA=1.70
ALPHA=.12
D=25
FRAMES=[-200,-150,-100,-50]
N=960
STEP=40
PLANS={
    'center3':[*FRAMES,*formula(400,3,25)[1]],
    'tight6':[-50,*formula(400,6,5)[1]],
    'even6':[-50,*[round(i*400/7) for i in range(8)]],
    'spread6':[-50,*formula(400,6,25)[1]],
    'spread7':list(formula(400,7,25)[1])
}
GRID=np.unique(np.array(list(PLANS.values()),int))
IDS=np.array([[np.where(GRID==v)[0][0] for v in q] for q in PLANS.values()])
assert IDS.shape==(5,9)
assert list(GRID[IDS[3]])==[-50,0,100,125,150,250,275,300,400]
LAWS=['K','E','S','R','L']
SENSORS=['U','W']
OPTICS=['normal','degraded']
LENGTHS={'K':.1,'E':.1,'S':.1,'R':.1,'L':.3}
STUDY=LAWS[:-1]
BASES=['center3','tight6','even6','spread7']
REFERENCE='one_dp'
GUARD='interval_dp'
COST=['geometry_dp','median_dp','meter_dp',REFERENCE,GUARD,'majority']
PHYSICAL=len(STUDY)*len(OPTICS)*len(SENSORS)*len(PLANS)
METER='3caa14bf2c986bfade0ffffd659ad466633853720232b6f90b13890d8b89307d'
LOCK=DATA/'bound.json'
RESULTS=DATA/'results.json'


def shard(law,j):
    return DATA/'bank'/f'{law}_{j:02d}.npz'


def frozen(law):
    return DATA/f'{law}_potential.npz'


def labels(law):
    return DATA/f'{law}_labels.npz'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def meter():
    path=ROOT.parent/'arrow'/'model.json'
    if digest(path)!=METER:
        raise ValueError('Unexpected direction model')
    return load(path)['meter']


def tests():
    for law in STUDY:
        for optic in OPTICS:
            for sensor in SENSORS:
                for control in BASES:
                    yield 'coverage',law,optic,'spread6',sensor,'set',control,sensor,'set'
                for control in BASES:
                    yield 'total',law,optic,'spread6',sensor,GUARD,control,sensor,REFERENCE
                for control in ['tight6','even6']:
                    yield 'same_dp',law,optic,'spread6',sensor,REFERENCE,control,sensor,REFERENCE
                for control in COST:
                    if control!=GUARD:
                        yield 'decoder',law,optic,'spread6',sensor,GUARD,'spread6',sensor,control
            for plan in ['center3','tight6','even6','spread6']:
                yield 'light',law,optic,plan,'W',REFERENCE,plan,'U',REFERENCE
                yield 'rate',law,optic,plan,'W','meter_dp',plan,'W','median_dp'


TESTS=list(tests())
assert PHYSICAL==80 and len(TESTS)==304
