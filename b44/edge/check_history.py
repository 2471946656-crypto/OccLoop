"""Check archived B44.5 pixels against the sequential NumPy path. Requires the full repository."""
import argparse
import json
import sys
import numpy as np
from occ_edge import ROOT, experts
from perception import extract, fill

RECORDS = ROOT.parent/'history'
CACHE = ROOT.parent.parent/'runs/b445/portable.npz'


def replay():
    CACHE.parent.mkdir(exist_ok=True,parents=True)
    z = np.empty((256,80,4,6,16))
    valid = np.empty(z.shape[:3],dtype=bool)
    worst = 0.
    for j in range(256):
        with np.load(RECORDS/f'run{j:03d}.npz',allow_pickle=False) as f:
            projected = []
            for images,h in zip(f['frames'],f['hom']):
                c,_ = extract(images,h,3)
                projected.append(fill(c,images,h))
            q = np.stack(projected)
            target = f['restored']
            np.testing.assert_allclose(q,target,rtol=0.,atol=1.e-12,equal_nan=True)
            worst = max(worst,float(np.nanmax(abs(q-target))))
            x = np.concatenate([np.repeat(q[:,:11],4,axis=0),q[:,11:].reshape(-1,1,3,2)],1)
        ok = np.isfinite(x).all((1,2,3))
        valid[j] = ok.reshape(80,4)
        x[~ok] = 0
        z[j] = np.concatenate([experts(a) for a in np.split(x,4)]).reshape(80,4,6,16)
        if (j+1)%32==0:
            print('images replayed',j+1,flush=True)
    assert 'torch' not in sys.modules and 'mujoco' not in sys.modules
    np.savez(CACHE,max_center_diff=worst,z=z,valid=valid)


def compare():
    from occ_stream import OccLoopStream
    with np.load(CACHE) as f:
        z,valid = f['z'],f['valid']
        summary = dict(jobs=int(len(z)*80),raw_grayscale_frames=int(len(z)*80*15*2),
                       max_center_difference=float(f['max_center_diff']))
    for key in ['stable','switch16','switch1']:
        with np.load(RECORDS/'design.npz') as f:
            order = np.broadcast_to(np.arange(len(z))[:,None],(len(z),80)) if key=='stable' else f[key]
        n = len(order)
        idx = np.arange(n)
        models = {k:OccLoopStream(n*4,k) for k in ['memory','forget_2']}
        result = {}
        for t,src in enumerate(order.T):
            np.testing.assert_array_equal(np.sort(src),idx)
            out = [m.step_scores(z[src,t].reshape(n*4,6,16), valid[src,t].reshape(-1))
                   for m in models.values()]
            frame = dict(memory=out[0]['class_id'],prior_pool=out[0]['initial'],
                         prob=out[0]['prob'],mixture=out[0]['weights'],forget_2=out[1]['class_id'])
            for k,v in frame.items():
                if not t:
                    result[k] = np.empty((n,80,4,*v.shape[1:]),dtype=v.dtype)
                result[k][src,t] = v.reshape(n,4,*v.shape[1:])
        with np.load(RECORDS/(key+'.npz')) as ref:
            ok = ref['ok']
            np.testing.assert_array_equal(ok,valid[:n])
            check = dict(decisions=int(ok.size),missing=int((~ok).sum()))
            for k,v in result.items():
                if k in ('prob','mixture'):
                    check[k+'_max_difference'] = float(np.abs(v[ok]-ref[k][ok]).max())
                else:
                    check[k+'_changes'] = int((v!=ref[k]).sum())
            summary[key] = check
    assert 'torch' not in sys.modules and 'mujoco' not in sys.modules
    print(summary)
    (ROOT/'history_check.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('phase',choices=['replay','compare','both'],nargs='?',default='both')
    a = cli.parse_args()
    if a.phase!='compare':
        replay()
    if a.phase!='replay':
        compare()
