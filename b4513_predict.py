"""Inspect one B45.13 observation packet using just NumPy and repository code.

Inputs are the measured world-plane pair centers, not raw pixels or true
tracks. By default there is no guess in place of an ambiguous identity.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from b4513_grid import TIMES
from b4513_motion import screen, candidates, exit_mask
from b4513_profiles import profile_features
from b4513_rank import choose, cost, GRID

MODEL = Path(__file__).resolve().parent/'b45'/'turns'/'guard'/'model.json'
STATUS = ('incompatible','unique','unique','ambiguous','insufficient')
LABELS = ([0,1],[1,0])


def inspect(centers,benchmark=False):
    """Return the admissible identity mask and optional profile-DP path.

    Any missing position or non-unique history disables the result. There is
    no forced fallback for invalid packets, even in diagnostic mode.
    """
    x = np.asarray(centers,dtype=float)
    if x.ndim!=4 or x.shape[1:]!=(9,2,2) or not len(x):
        raise ValueError('Expected shape (N,9,2,2) with N >= 1')
    finite = np.isfinite(x).all((1,2,3))
    masks = np.full(len(x),4,'u1')
    routes = np.full(len(x),-1,'i1')
    if not finite.any():
        return masks,routes
    rows = np.flatnonzero(finite)
    a = screen(x[rows])
    ok = candidates(a['cuts'],'clear')
    masks[rows] = exit_mask(ok,a['unique'])
    if benchmark:
        option = json.loads(MODEL.read_text(encoding='utf-8'))['selection']
        index,profile,gain = option['profile_dp']['options']
        if tuple(option['grid'][index])!=GRID[index] or profile!=1 or gain is None:
            raise ValueError('Expected the frozen B45.13 single-reversal configuration')
        extra,scale = profile_features(x[rows],a['order'],a['cuts'])
        energy = cost(a['features'],GRID[index])+gain*(scale[:,None]*extra[:,:,profile])
        routes[rows] = choose(energy,ok)
    return masks,routes


def describe(mask,route=-1,benchmark=False):
    """Mapping [i,j] means exit slot 0 came from entry slot i, slot 1 from j."""
    choices = [pair for k,pair in enumerate(LABELS) if mask<4 and mask&(1<<k)]
    record = dict(status=STATUS[mask],surviving_exit_to_entry=choices,
                  conditional_exit_to_entry=choices[0] if len(choices)==1 else None)
    if benchmark:
        record['benchmark_exit_to_entry'] = LABELS[route%2] if route>=0 else None
        record['omitted_time_in_best_path'] = float(TIMES[5+route//8]) if route>=0 else None
    return record


def predict(packet,benchmark=False):
    if not isinstance(packet,dict) or set(packet)!={'times','centers'}:
        raise ValueError('Expected just the fields times and centers')
    if not np.array_equal(packet['times'],TIMES):
        raise ValueError('Expected B45.13 time grid '+str(TIMES.tolist()))
    mask,route = inspect([packet['centers']],benchmark)
    return describe(int(mask[0]),int(route[0]),benchmark)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('packet',type=Path,help='JSON with times and centers')
    parser.add_argument('--benchmark',action='store_true',help='Also show a fallible profile-DP guess')
    args = parser.parse_args()
    try:
        print(json.dumps(predict(json.loads(args.packet.read_text(encoding='utf-8')),
                                 args.benchmark),indent=2,allow_nan=False))
    except (OSError,TypeError,ValueError) as e:
        parser.error(str(e))
