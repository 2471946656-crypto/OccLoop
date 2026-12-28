"""Independently replay every stored image and decision; compare with the research implementation."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
from occ_edge import OccLoop, ROOT
from perception import extract,fill

RECORDS = ROOT.parent/'mixture'
CACHE = ROOT.parent.parent/'runs/b444/lean.npz'


def replay():
    CACHE.parent.mkdir(parents=True,exist_ok=True)
    model = OccLoop()
    rows = []
    worst = 0.
    for j in range(192):
        with np.load(RECORDS/f'run{j:03d}.npz') as f:
            frames,hom,target = f['frames'],f['hom'],f['restored']
            projected = []
            for a,h in zip(frames,hom):
                c,_ = extract(a,h,3)
                projected.append(fill(c,a,h))
            q = np.stack(projected)
            np.testing.assert_allclose(q,target,rtol=0.,atol=1.e-12,equal_nan=True)
            worst = max(worst,float(np.nanmax(abs(q-target))))
            x = np.concatenate([np.repeat(q[:,:11],4,axis=0),q[:,11:].reshape(-1,1,3,2)],1)
        outputs = model.batch(x)
        rows.append({k:v.reshape(80,4,*v.shape[1:]) for k,v in outputs.items()})
        if (j+1)%24==0:
            print('verified',j+1,flush=True)
    assert 'torch' not in sys.modules and 'mujoco' not in sys.modules
    np.savez_compressed(CACHE,max_center_diff=worst,**{k:np.stack([r[k] for r in rows]) for k in rows[0]})


def compare():
    with np.load(CACHE) as f,np.load(RECORDS/'policy.npz') as ref:
        p,w = f['prob'],f['weights']
        label = f['class_id']
        keep = f['valid']
        np.testing.assert_array_equal(keep,ref['ok'])
        diff = np.abs(ref['prob'][keep]-p[keep])
        dw = np.abs(ref['gate_weight'][keep]-w[keep])
        gap = label!=ref['gate']
        prior = f['initial']!=ref['initial']
        changed = np.argwhere(gap)
        report = dict(scenes=int(label.size//4),raw_grayscale_frames=192*80*15*2,
                      decisions=int(label.size),missing=int((~keep).sum()),
                      max_center_difference=float(f['max_center_diff']),
                      initial_changes=int(prior.sum()),label_changes=int(gap.sum()),
                      max_probability_difference=float(diff.max()),max_weight_difference=float(dw.max()),
                      changes=changed.tolist())
    print(report)
    (ROOT/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('phase',choices=['replay','compare','both'],default='both',nargs='?')
    phase = cli.parse_args().phase
    if phase!='compare':
        replay()
    if phase!='replay':
        compare()
