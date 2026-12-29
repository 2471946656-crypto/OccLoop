"""B45.16b. Variable timing under an identical nine-pair budget."""
from pathlib import Path
from hashlib import sha256
from itertools import product
import json
import numpy as np
from b4516_spec import METER,meter

ROOT=Path(__file__).resolve().parent/'b45'/'duration'
DATA=ROOT/'trial'
LOCK=DATA/'bound.json'
RESULTS=DATA/'results.json'
N=960
STEP=40
BURST=100000
JITTER=8000
WIDTH=22000
ALPHA=.12
RATE=1.7
PLANS={'even6':[-50,0,57,114,171,229,286,343,400],
       'spread6':[-50,0,100,125,150,250,275,300,400],
       'reserve6':[-50,0,96,124,152,248,276,304,400]}
GRID=np.unique(np.array(list(PLANS.values())))
IDS=np.searchsorted(GRID,np.array(list(PLANS.values())))
assert len(GRID)==21 and IDS.shape==(3,9)
STUDY=list('JPSR')
LAWS=STUDY+list('YZ')
OPTICS=['normal','degraded']
SENSORS=['C','W']
COST=['geometry_dp','median_dp','meter_dp','one_dp','outer_dp','majority',
      'clock_dp','naive_one','naive_interval']
PHYSICAL=len(STUDY)*len(OPTICS)*len(SENSORS)*len(PLANS)
assert PHYSICAL==48


def shard(law,k):
    return DATA/'bank'/f'{law}_{k:02d}.npz'


def potential(law):
    return DATA/f'{law}_potential.npz'


def label(law):
    return DATA/f'{law}_labels.npz'


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def order():
    for law,optic in product(STUDY,OPTICS):
        for sensor in SENSORS:
            for ref in ['spread6','even6']:
                for family,a,b in [('certified','set','set'),('combined','clock_dp','one_dp'),
                                    ('timing','one_dp','one_dp')]:
                    yield family,law,optic,'reserve6',sensor,a,ref,sensor,b
            for mode in COST[:6]:
                yield 'decoder',law,optic,'reserve6',sensor,'clock_dp','reserve6',sensor,mode
            for name in PLANS:
                yield 'exclusion',law,optic,name,sensor,'missing',name,sensor,'naive_missing'
                yield 'honesty',law,optic,name,sensor,'set',name,sensor,'naive_set'
        for name in PLANS:
            yield 'arrow',law,optic,name,'W','one_dp',name,'C','one_dp'
            yield 'readout',law,optic,name,'W','meter_dp',name,'W','median_dp'
    for law,optic,sensor in product(['J','Y'],OPTICS,SENSORS):
        plan='spread6' if law=='J' else 'reserve6'
        other='P' if law=='J' else 'Z'
        # Directed tests of partial rather than complete replacement.
        yield 'partial',other,optic,plan,sensor,'clock_dp',plan,sensor,'clock_dp'
        yield 'retained',other,optic,plan,sensor,'set',plan,sensor,'set'


TESTS=list(order())
assert len(set(TESTS))==len(TESTS)==352


def targets(family,law):
    if family in ('partial','retained'):
        assert law in ('P','Z')
        return law,{'P':'J','Z':'Y'}[law]
    return law,law
