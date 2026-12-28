"""Reconstruct signatures and results independently from pixels and absolute trajectories."""
import json
import numpy as np
from b45_grid import ROOT, file, indices, TIMES, PAIRS, P
from b45_bank import render
from test_b45 import identity_path


def raw(bank):
    with np.load(bank) as f:
        return {k:f[k] for k in f.files if k in ('offsets','frames','motion','truth','select',
                'hom','width','drift','seed','vertices','poly','keep')}


def check_file(d,j,out):
    f = raw(file(d,j))
    pix = f['frames']
    sel = f['select']
    take = slice(j*20,j*20+20)
    for key in ('seed','truth','keep'):
        np.testing.assert_array_equal(out[key][take],f[key])
    if d=='D':
        control = raw(file('C',j))
        np.testing.assert_array_equal(f['seed'],control['seed'])
        np.testing.assert_array_equal(pix[sel[:,0,:10]],control['frames'][control['select'][:,0,:10]])
        np.testing.assert_array_equal(np.delete(f['motion'],[5,6,7],1),
                                      np.delete(control['motion'],[5,6,7],1))
    worst = 0
    # Map exact byte strings, without stage masks, event labels or hash approximation.
    codes = np.unique(pix.reshape(len(pix),-1).view(np.dtype((np.void,pix[0].size))),
                      return_inverse=True)[1].reshape(-1)
    for t,motion in enumerate(f['motion']):
        times = TIMES[:,None]+f['width'][t,:,None]*np.array([-.5,0,.5])
        for mode in range(4):
            centers,perm = identity_path(motion,times,mode)
            np.testing.assert_array_equal(P[f['truth'][t,mode]],perm)
            if t==j%20:
                fresh = render(int(f['seed'][t]),centers,np.arange(len(times)),f['drift'][t],
                               f['hom'][t],f['poly'][t,:f['vertices'][t]])
                actual = pix[sel[t,mode]]
                delta = int(np.count_nonzero(fresh!=actual))
                worst = max(worst,delta)
        code = codes[sel[t]]
        assert (code[:,:10]==code[:1,:10]).all()
        interior = code[:,10:].reshape(4,2,13)
        pairs = interior[:,:,PAIRS]
        signatures = np.sort(pairs[...,0]*len(codes)+pairs[...,1],axis=0)
        count = 1+(np.diff(signatures,axis=0)!=0).sum(0)
        np.testing.assert_array_equal(count,out['unique'][j*20+t])
    assert worst==0
    return len(pix)


def check_all():
    saved = json.loads((ROOT/'results.json').read_text(encoding='utf8'))
    audit = {}
    for d in 'ABCD':
        with np.load(ROOT/f'{d}.npz') as z:
            data = dict(z)
        count = sum(check_file(d,j,data) for j in indices(d))
        keep = data['keep']
        valid = data['cert']
        truth = data['truth'][:,:,None,None]
        assert np.all((data['spread']==truth)[valid])
        for key,mask in [('released',keep),('all',np.ones_like(keep))]:
            ref = saved[d][key]
            for dec in ('spread','contract','dp','isotropic'):
                actual = (data[dec]!=truth)[mask]
                assert np.all(actual.sum(1)>=4-data['unique'][mask])
                bypair = actual.sum((0,1,2))
                np.testing.assert_array_equal(bypair,ref['decoders'][dec]['all_counts'])
                for name,row in ref['actions'].items():
                    picked = np.take_along_axis(actual,data[name][mask,None,None,None],axis=-1)[...,0]
                    assert picked.sum()==row[dec]['wrong']
                    assert (picked.sum(2)==2).sum()==row[dec]['persistent']
        audit[d] = dict(stored_stereo_frames=count,rerendered_stereo_frames=len(indices(d))*4*36,
                        pixel_disagreements=0,checked_quartet_draw_pairs=int(data['unique'].size),
                        signature_disagreements=0,checked_decoders=4,
                        spread_witnesses_all=int(valid.sum()),witness_failures=0)
        print(d,audit[d],flush=True)
    (ROOT/'recheck.json').write_text(json.dumps(audit,indent=1)+'\n',encoding='utf8')


if __name__=='__main__':
    check_all()
