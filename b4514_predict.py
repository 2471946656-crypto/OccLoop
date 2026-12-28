"""Replay a single B45.14 stereo packet from integrated pixels only (NumPy).

A unique mapping is conditional on the stated calibration, localization and
fault bounds. A model's optional forced choice never removes a candidate.
"""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from b4514_grid import H,W,TIMES,pack
from b4514_packets import paths
from b4514_evidence import measure,readings
from b4514_rank import choose,selected,components,predict_rank

HOME = Path(__file__).resolve().parent/'b45'/'arrow'
FIELDS = {'frames','hom','times','width','polarity'}
MAPS = ([0,1],[1,0])
STATUS = ('incompatible','unique','unique','ambiguous','insufficient')


@lru_cache(None)
def load():
    m,t = [json.loads((HOME/f'{k}.json').read_text(encoding='utf-8')) for k in ('model','ties')]
    specific = dict(bases=t['bases'],selected=t['ties'][t['fitted'][0]])
    return m['meter'],m['learned'],m['classical'],specific


def packet(frames,hom,width,polarity):
    return dict(frames=frames,hom=hom,times=TIMES.copy(),width=width,polarity=polarity)


def infer(record,benchmark=False):
    """Order the two entrance and exit slots independently by measured world x."""
    if set(record)!=FIELDS:
        raise ValueError('Expected only integrated frames, hom, times, width and polarity')
    f,h,t,w,c = (np.asarray(record[k]) for k in ('frames','hom','times','width','polarity'))
    if f.dtype!=np.uint8 or f.shape!=(9,2,H,W):
        raise ValueError('Expected nine pairs of 120 by 160 uint8 images')
    if h.shape!=(2,3,3) or not np.isfinite(h).all() or abs(np.linalg.det(h)).min()<1.e-10:
        raise ValueError('Two finite invertible planar homographies are required')
    if not np.array_equal(t,TIMES) or w.shape!=(9,) or not np.all((w>=.020)&(w<=.044)):
        raise ValueError('Wrong time grid or exposure span')
    if c.shape!=(9,) or not (np.all(c==0) or np.isin(c,[-1,1]).all()):
        raise ValueError('Use signed polarities or all zeros for the centered box')
    data = pack(f[None])
    if (data['counts']==0).any():
        return dict(status='insufficient',surviving_exit_to_entry=[],conditional_exit_to_entry=None)
    observed = measure(data['counts'],data['index'],data['pixels'],h[None])
    x = dict(observed,width=w[None],polarity=c[None])
    p = paths(x['center'])
    mask = int(p['mask'][0])
    exits = [pair for i,pair in enumerate(MAPS) if mask<4 and mask&(1<<i)]
    report = dict(status=STATUS[mask],surviving_exit_to_entry=exits,
                  conditional_exit_to_entry=exits[0] if len(exits)==1 else None)
    if benchmark and exits:
        meter,rank,classical,fitted = load()
        z = readings(x,meter)
        costs = dict(classical_direction=selected(p,z,classical),
                     fitted_dp=selected(p,z,fitted),
                     learned=predict_rank(components(p,z,False),rank))
        report['direction_rad_s'] = z[0,:,-1].tolist()
        report['benchmark'] = {}
        for label,energy in costs.items():
            answer,route = choose(p,energy)
            report['benchmark'][label] = dict(exit_to_entry=MAPS[int(answer[0])],
                                            path=int(route[0]),omitted_time=float(TIMES[5+route[0]//8]))
    return report


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file',type=Path)
    parser.add_argument('--benchmark',action='store_true',help='Include fallible forced choices')
    args = parser.parse_args()
    try:
        with np.load(args.file,allow_pickle=False) as x:
            print(json.dumps(infer(x,args.benchmark),indent=2,allow_nan=False))
    except (OSError,TypeError,ValueError) as exc:
        parser.error(str(exc))
