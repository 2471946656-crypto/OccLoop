"""B45.15h common seeds, data format and time grids, no simulation imports."""
from hashlib import sha256
from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parent/'b45'/'sampling'
LAWS='EDZ'
N,SHARD=640,40
ALL=np.array([-1,-.75,-.5,-.25,0,.75,1.,1.25,2.,.375,1.625])
CLOCKS='NAB'
SELECT=np.array([range(9),[0,1,2,3,4,9,5,7,8],[0,1,2,3,4,5,7,10,8]])
INDEX=np.r_[np.arange(9),6,6]
CONTROLLERS=['learned','N','A','B','linear','root','square','trim','clip','half','soft','strong',
             'median','secant','oracle']
Q=[0,5]
DELTA=.012
H=.010
RATE=np.pi/(2*(1-4*DELTA-2*H))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def shard(k,j):
    return ROOT/'bank'/f'{k}_{j:02d}.npz'


def grid():
    with np.load(ROOT/'design.npz') as f:
        g=dict(f)
    np.testing.assert_array_equal(g['stamps'],ALL)
    np.testing.assert_array_equal(g['select'],SELECT)
    assert len(np.unique(g['seed']))==N
    assert (g['keep'].reshape(-1,20).sum(1)==18).all()
    return g
