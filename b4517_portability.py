"""Use the exact frozen design on platforms with different scalar sin/cos rounding.

The Windows acquisition code and registered score remain unmodified. Only
regeneration of the two nuisance offsets is compared in units of last place.
"""
from pathlib import Path
from unittest.mock import patch
import sys,json
import numpy as np
import b4517_bank as bank
import b4517_score as score
import b4517_cloud as frozen

ROOT=frozen.ROOT
same=np.testing.assert_array_equal


def confirm(archived,generated):
    if set(archived)!=set(generated):
        raise ValueError('Design schema changed')
    for name,x in generated.items():
        y=archived[name]
        if x.dtype!=y.dtype or x.shape!=y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError('Invalid design field '+name)
        if name!='radiometry':
            same(x,y,err_msg=name)
            continue
        assert x.shape==(960,2,6) and x.dtype==np.float64
        # Independent random draws must match exactly. Only the Cartesian
        # components of norm*(cos(angle),sin(angle)) depend on the math library.
        same(x[...,:4],y[...,:4])
        a,b=x[...,4:],y[...,4:]
        same(np.signbit(a),np.signbit(b))
        np.testing.assert_array_max_ulp(a,b,maxulp=4)
        assert np.max(abs(a-b))<=4*np.spacing(.12)
    a,b=(d['radiometry'] for d in (archived,generated))
    delta=abs(a.view('i8')-b.view('i8'))
    return dict(unequal=int((a!=b).sum()),components=(a!=b).sum((0,1)).tolist(),
                entries=a.size,absolute=float(abs(a-b).max()),ulp=int(delta.max()))


def read_design():
    frozen.inputs()
    with np.load(ROOT/'design.npz',allow_pickle=False) as f:
        archived=dict(f)
    profile=confirm(archived,bank.design())
    print('B4517_ROUNDING',json.dumps(profile,sort_keys=True),flush=True)
    # Never replace a frozen value by a regenerated value.
    return archived


def main():
    if not __debug__ or sys.argv[1:] not in (['design'],['score']):
        raise RuntimeError('Use design or score with assertions enabled')
    if sys.argv[1]=='design':
        read_design()
    else:
        if list(ROOT.glob('*_labels.npz')) or (ROOT/'results.json').exists():
            raise RuntimeError('Run on a clean, pre-score checkout')
        with patch.object(score,'checked',read_design):
            score.main()


if __name__=='__main__':
    main()
