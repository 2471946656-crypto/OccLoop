"""Replay the measurement chain and recompute intervention contrasts from stored records."""
import json
import math
import numpy as np
from b452_bank import extract,fill,path
from b452_grid import ROOT,LAWS,SCENES,P,TIMES,file
from b452_policy import RATIOS


def frames(law):
    n = 0
    for j in range(20):
        with np.load(file(law,j)) as f:
            bank = {k:f[k] for k in ('restored','frames','hom','side','observed','truth','actual','motion')}
        np.testing.assert_allclose(path(bank['motion'],law,TIMES),bank['actual'],atol=1.e-12)
        for k,seq in enumerate(bank['frames']):
            h = bank['hom'][k]
            rebuilt = fill(extract(seq,h,3)[0],seq,h)
            np.testing.assert_allclose(rebuilt,bank['restored'][k],rtol=0,atol=1.e-11)
            n += len(seq)
            dist = np.linalg.norm(rebuilt[[4,5],:,None]-bank['actual'][k,[4,5],None,:],axis=-1)
            start,end = dist.argmin(2)
            assert len(set(start))==len(set(end))==3
            np.testing.assert_array_equal(start[P[bank['truth'][k]]],end)
            clean,shift,ghost,both,stale,near = bank['observed'][k]
            np.testing.assert_allclose(shift-clean,both-ghost,atol=1.e-12)
            untouched = np.arange(4)%2!=bank['side'][k]
            pixels = seq[10:].reshape(6,4,*seq.shape[1:])
            for m in (2,4,5):
                np.testing.assert_array_equal(pixels[0,untouched],pixels[m,untouched])
            np.testing.assert_array_equal(pixels[1,untouched],pixels[3,untouched])
    return n


def probability(x):
    # Directly convolve 1- and 2-decision improvements using binomial coefficients.
    a,b = (int((abs(x)==size).sum()) for size in (1,2))
    threshold = abs(int(sum(x)))
    count = sum(math.comb(a,i)*math.comb(b,j)
                for i in range(a+1) for j in range(b+1)
                if abs((2*i-a)+2*(2*j-b))>=threshold)
    return count/(2**(a+b))


def recheck(law,ans):
    count = frames(law)
    with np.load(ROOT/f'{law}.npz') as f,np.load(ROOT/'centered.npz') as norm:
        table = dict(f)
        r = RATIOS.index(1.)
        z = table['centered_energy'][...,r]/norm['norm'][:,r]
    for out,level in [('classical',2.),('model',1.5)]:
        early,late,joint = np.moveaxis(z,-1,0)
        sel = np.where(joint<=level*(.1+np.minimum(early,late)),2,(late<early).astype(int))
        np.testing.assert_array_equal(sel,table[out+'_choice'])
        dp = np.take_along_axis(table['centered_hypotheses'][...,r],sel[...,None],-1)[...,0]
        np.testing.assert_array_equal(dp,table['classical' if out=='classical' else 'matched'])
        all_net = np.stack([table['centered_net'+str(j)] for j in range(3)],3)
        net = np.take_along_axis(all_net,sel[...,None],-1)[...,0]
        np.testing.assert_array_equal(net,table['net_on_classical' if out=='classical' else 'model'])
    mask = table['keep']
    y = table['truth'][mask,None]
    for c in ans['comparisons']:
        i = SCENES.index(c['scene'])
        x1,x2 = [table[k][mask,i]!=y for k in (c['candidate'],c['reference'])]
        diff = x1.sum(1)-x2.sum(1)
        assert np.isclose(probability(diff),c['p'],rtol=1.e-12,atol=0.)
        assert c['saved']==int((x2&~x1).sum()) and c['lost']==int((x1&~x2).sum())
    changes = {}
    for k in ('model','matched','classical','raw_correction','centered_correction'):
        changes[k] = [int((table[k][mask,a]!=table[k][mask,b]).sum()) for a,b in [(0,1),(2,3)]]
    return dict(verified_stereo_frames=count,measurement_discrepancies=0,
                checked_choices=int(table['model'].size*2),translation_changes=changes)


if __name__=='__main__':
    data = json.loads((ROOT/'results.json').read_text(encoding='utf8'))
    report = {law:recheck(law,data[law]) for law in LAWS}
    print(report)
    (ROOT/'recheck.json').write_text(json.dumps(report,indent=1)+'\n',encoding='utf8')
