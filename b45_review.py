"""Small NumPy-only replay. No rendering, training, raw external archives or network."""
from pathlib import Path
import argparse
import json
import numpy as np
from b4510_clock import plan,observe,messages

ROOT = Path(__file__).resolve().parent
GRID = np.arange(21)/10
CONFIG = dict(speed=.16,spacing=.38,error=.020,bad=1)
LIMITS = {'naive':[0.,0.],'low':[.30,.38],'high':[.32,.45]}


def get_data():
    data = ROOT/'centers.npz'
    if data.exists():
        with np.load(data,allow_pickle=False) as src:
            return {k:src[k] for k in src.files}
    from b4510_grid import file,BLOCKS,LAWS,TICKS,P
    out = dict(ticks=TICKS,perms=P)
    for law in LAWS:
        keys = ['restored','seed','truth','keep','lag']
        blocks = []
        for j in range(BLOCKS):
            with np.load(ROOT/file(law,j),allow_pickle=False) as f:
                blocks.append([f[k] for k in keys])
        for key,v in zip(keys,zip(*blocks)):
            out[law+'_'+key] = np.concatenate(v)
    return out


def select(x,ticks,mode,bad_slot):
    lag = LIMITS[mode]
    timeline = plan(GRID,n=3,lag=lag,**CONFIG)
    nominal = timeline['times']
    idx = np.searchsorted(ticks,timeline['indices'])
    assert len(idx)==5
    choice = np.zeros(5,int)
    if bad_slot:
        choice[bad_slot] = 1
    return dict(positions=x[choice,idx].tolist(),times=nominal,lag=lag,**CONFIG)


def demo(data):
    # U's known common-delay failure. Keep the same carrier and the second fault site.
    i = int(np.flatnonzero(data['U_seed']==79000019)[0])
    low = bool(data['U_lag'][i]<=.35)
    result = dict(seed=79000019,clock_bit=int(not low),case={})
    for mode in ['naive','low' if low else 'high']:
        example = select(data['U_restored'][i],data['ticks'],mode,2)
        answer = observe(**example)
        result['case'][mode] = dict(times=example['times'],caller_assumed_lag=example['lag'],
                                   predicted=answer['exit_to_entry'])
    result['true_exit_to_entry'] = data['perms'][data['U_truth'][i]].tolist()
    assert result['case']['naive']['predicted']!=result['true_exit_to_entry']
    assert result['case']['high']['predicted']==result['true_exit_to_entry']
    return result


def replay(data):
    table = {}
    for law in ('U','F'):
        keep = data[law+'_keep']
        table[law] = rows = {}
        for offset in (None,-.030,0.,.030):
            counts = dict(carriers=int(keep.sum()),correct=0,wrong=0,abstained=0)
            for i in np.flatnonzero(keep):
                # The simulator provides only this one comparison as a clock signal.
                mode = 'naive' if offset is None else ('low' if data[law+'_lag'][i]+offset<=.35 else 'high')
                x = data[law+'_restored'][i]
                for fault in range(4):
                    obs = select(x,data['ticks'],mode,fault)
                    decision = observe(**obs)['exit_to_entry']
                    true = data['perms'][data[law+'_truth'][i]].tolist()
                    category = ('abstained' if decision is None else
                                'correct' if decision==true else 'wrong')
                    counts[category] += 1
            rows['naive' if offset is None else f'{offset:+.3f}'] = counts
    return table


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--full',action='store_true',help='also replay both 216-carrier masks')
    opt = p.parse_args()
    cache = get_data()
    result = dict(policy=messages(GRID,n=3,budget=3,lag=(.30,.45),estimate_error=.03,**CONFIG),
                  example=demo(cache))
    if opt.full:
        result['released'] = replay(cache)
    print(json.dumps(result,indent=2,allow_nan=False))
