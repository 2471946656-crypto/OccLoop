"""Replay B44-DP pixels, then compare decisions under both orders. Requires the full repository."""
import argparse
import json
import sys
import numpy as np

from occ_axis import ROOT,OccLoopAxis,evidence
from perception import extract,fill

RECORDS = ROOT.parent/'axis'
CACHE = ROOT.parent.parent/'runs/b446/portable.npz'


def replay():
    CACHE.parent.mkdir(exist_ok=True,parents=True)
    values = []
    max_diff = 0.
    for j in range(128):
        with np.load(RECORDS/f'run{j:03d}.npz',allow_pickle=False) as f:
            centers = []
            for x,h in zip(f['frames'],f['hom']):
                c,_ = extract(x,h,3)
                centers.append(fill(c,x,h))
            z = np.stack(centers)
            target = f['restored']
        np.testing.assert_allclose(z,target,rtol=0.,atol=1.e-12,equal_nan=True)
        max_diff = max(max_diff,float(np.nanmax(abs(z-target))))
        q = np.concatenate([np.repeat(z[:,:11],4,axis=0),z[:,11:].reshape(-1,1,3,2)],1)
        votes,mom,valid = evidence(q)
        values.append((votes.reshape(80,4,6,17),mom.reshape(80,4,16),valid.reshape(80,4)))
        if j%16==15:
            print('pixel replay',j+1,flush=True)
    z,mom,valid = map(np.stack,zip(*values))
    np.savez(CACHE,z=z,mom=mom,valid=valid,max_diff=max_diff)


def sequence(z,mom,valid,order):
    n = len(order)
    model = OccLoopAxis(n*4)
    labels = {}
    for t,source in enumerate(order.T):
        np.testing.assert_array_equal(np.sort(source),np.arange(n))
        step = [a[source,t].reshape(n*4,*a.shape[3:]) for a in (z,mom,valid)]
        out = model.step_scores(*step)
        for field,ref in [('initial','anisodp'),('class_id','axis'),('offers','offers'),('outcomes','outcomes')]:
            current = out[field]
            if not t:
                labels[ref] = np.empty((n,80,4,*current.shape[1:]),dtype=current.dtype)
            labels[ref][source,t] = current.reshape(n,4,*current.shape[1:])
    return labels


def compare():
    with np.load(CACHE) as f:
        z,mom,valid = f['z'],f['mom'],f['valid']
        report = dict(jobs=len(z)*80,raw_frames=len(z)*80*15*2,center_difference=float(f['max_diff']))
    with np.load(RECORDS/'design.npz') as f:
        switched = f['switched']
    for key,order in [('stable',np.broadcast_to(np.arange(128)[:,None],(128,80))),('switched',switched)]:
        labels = sequence(z,mom,valid,order)
        with np.load(RECORDS/(key+'.npz')) as ref:
            ok = ref['ok']
            np.testing.assert_array_equal(ok,valid[:len(order)])
            summary = dict(decisions=int(ok.size),missing=int((~ok).sum()))
            for name in ['axis','anisodp','offers']:
                changed = labels[name][ok]!=ref[name][ok]
                summary[name+'_changes'] = int(changed.sum())
            summary['max_outcome_delta'] = float(np.max(np.abs(labels['outcomes'][ok]-ref['outcomes'][ok])))
            report[key] = summary
    assert 'torch' not in sys.modules and 'mujoco' not in sys.modules
    print(report)
    (ROOT/'axis_check.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase',choices=['replay','compare','both'],nargs='?',default='both')
    phase = parser.parse_args().phase
    if phase!='compare':
        replay()
    if phase!='replay':
        compare()
