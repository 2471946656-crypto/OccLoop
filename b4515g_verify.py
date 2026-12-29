"""Full independent image, shutter and DP replay of the frozen B45.15g camera bank."""
from collections import Counter
from pathlib import Path
import json
import sys
import numpy as np
from b4514_verify import file_hash
from b4515_images import check_pair, GRID, POINTS, truth
from b4515c_verify import check_block

ROOT = Path('b45/turncount')
SOURCE = Path('b45/arrow')


def w_motion(raw):
    """Independent W trajectory using positive-part squared primitives."""
    radius,phase,v,sign,a,b,h,x,y,dx,dy=raw['parameters'].T[:,:,None,None]
    t=np.array([-1,-.75,-.50,-.25,0,.75,1,1.25,2])[None,:,None]
    t=t+raw['width'][:,:,None]*np.linspace(-.5,.5,9)
    assert ((.09<=radius)&(radius<=.105)&(.136<=v)&(v<=.150)&(h==.04)).all()
    assert ((.1<=a)&(a<=.70)&(1.<=b)&(b<=1.70)&(a+h<b-h)).all()
    assert np.isin(sign,[-1,1]).all()
    assert np.all(v+np.hypot(dx,dy)<=.16) and np.all(v/radius<=1.7)
    assert np.all((raw['width']>=.02)&(raw['width']<=.044)) and np.isin(raw['polarity'],[-1,1]).all()
    def u(j):
        return (np.maximum(t-j+h,0)**2-np.maximum(t-j-h,0)**2)/(4*h)
    phi=phase+sign*(v/radius)*(t+2*(u(b)-u(a)))
    mid=x+1j*y+t*(dx+1j*dy)
    z=radius*np.exp(1j*phi)
    bodies=np.stack([mid+z,mid-z],axis=-1)[:,None]
    actual=np.stack([bodies.real,bodies.imag],axis=-1)[:,:,:,4]
    np.testing.assert_allclose(raw['actual'],actual,rtol=0,atol=2.e-14)
    rate=np.angle(z[:,:,-1]/z[:,:,0])/raw['width']
    np.testing.assert_allclose(rate[:,None],raw['target'],atol=4.e-12,rtol=0)
    speed=v+np.hypot(dx,dy)
    expected=np.hstack([z.reshape(len(z),1) for z in
                       [speed,2*radius,np.hypot(v/h,v**2/radius),v/radius,v/(radius*h)]])
    np.testing.assert_allclose(expected,raw['envelope'],rtol=0,atol=1.e-13)
    hit=raw['rotation']!=0
    assert not hit[:,:,:5].any() and not hit[:,:,8].any() and (hit.sum(2)<=1).all()
    assert ((abs(raw['rotation'][hit])>=.6)&(abs(raw['rotation'][hit])<=1.4)).all()
    np.testing.assert_array_equal(raw['slot'],np.where(hit[:,0].any(1),hit[:,0].argmax(1)-4,0))
    return bodies


# Same reference image integral as b4515_images with a separate W trajectory.
def reconstruct(raw, law):
    bodies = w_motion(raw) if law=='W' else truth(raw, law)
    mean = bodies.mean(axis=4, keepdims=True)
    centers = mean + (bodies - mean) * np.exp(1j * raw['rotation'][..., None, None])
    centers += (raw['jitter'][:, :, 0] + 1j * raw['jitter'][:, :, 1])[:, None, :, None, None]
    at = 0
    for i, (seed, h) in enumerate(zip(raw['seed'], raw['hom'])):
        counts = raw['counts'][i]
        data = np.zeros((counts.size, 19200), dtype=np.uint8)
        stop = at + int(counts.sum())
        data[np.repeat(np.arange(len(data)), counts.ravel()), raw['index'][at:stop]] = raw['pixels'][at:stop]
        observed = data.reshape(*counts.shape, 19200)
        at = stop
        assert np.count_nonzero(observed) == counts.sum()
        for camera in range(2):
            inv = np.linalg.inv(h[camera])
            a, b, z = inv @ POINTS
            xy = (a + 1j * b) / z
            sigma = np.sqrt(abs(np.linalg.det(inv) / z**3)) * (1.65 if law == 'Q' else 1.22)
            for t in range(9):
                pts = centers[i, :, t]
                gap = np.minimum(abs(xy - pts[0, 4, 0]), abs(xy - pts[0, 4, 1]))
                keep = gap <= .07 + sigma.max() / 2 + .08 * raw['width'][i, t] + 1e-10
                assert not observed[:, :, t, camera, ~keep].any()
                r = abs(xy[keep] - pts[..., None]).min(2)
                layer = np.clip((.07 + sigma[keep] / 2 - r) / sigma[keep], 0., 1.)
                if law == 'Q':
                    layer = layer * layer * (3 - 2 * layer)
                gray = np.rint(65535 * layer).astype('i8')
                # Sum and signed first moment of gray coverage. Do not flip the trajectory.
                term = 40 * gray.sum(1)
                moment = (gray * np.arange(-4, 5)[None, :, None]).sum(1)
                slope = 9 * raw['polarity'][i, t] * (1 - 2 * camera)
                ramp = np.stack([term + slope * moment,
                                 term + (1 if t < 5 else -1) * slope * moment]) / (360 * 65535.)
                u, v = GRID[:, keep]
                rng = np.random.default_rng([451406, int(seed), t, camera])
                gain = rng.uniform(120, 218) if law == 'Q' else rng.uniform(145, 202)
                phi = rng.uniform(0, 2 * np.pi)
                variation = (.25 if law == 'Q' else .12) * np.cos(.42 * u + .21 * v + phi)**5
                noise = rng.normal(0, 7.5 if law == 'Q' else 4., 19200)[keep]
                value = np.where(ramp > 0, np.rint(ramp * gain * (1 + variation) + noise), 0.)
                np.testing.assert_array_equal(value.clip(0, 255).astype('u1'),
                                              observed[:, :, t, camera][:, :, keep])
        yield observed
    assert at == len(raw['index']) == len(raw['pixels'])


def replay():
    lock = json.loads((ROOT/'bound.json').read_bytes())
    results = json.loads((ROOT/'results.json').read_bytes())
    assert file_hash(ROOT/'bound.json') == results['bound']
    for prefix, table in ((ROOT, lock['sha256']), (ROOT, results['labels']), (SOURCE, lock['meter'])):
        for name, key in table.items():
            assert file_hash(prefix/name) == key
    model, ties = (json.loads((SOURCE/f'{k}.json').read_bytes()) for k in ('model','ties'))
    with np.load(ROOT/'design.npz') as grid:
        ids = dict(grid)
    stats = Counter()
    for law in 'TQRJLBUSXW':
        with np.load(ROOT/f'{law}_potential.npz') as d, np.load(ROOT/f'{law}_labels.npz') as y:
            packets = {**dict(d), **dict(y)}
        patterns = list(range(16)) if law in 'TQ' else [0,1,2,4,8]
        np.testing.assert_array_equal(patterns, ids[law+'_patterns'])
        for name in ('seed','keep'):
            np.testing.assert_array_equal(packets[name], ids[law+'_'+name])
        for j in range(8):
            offset = 80*j
            with np.load(ROOT/'bank'/f'{law}_{j:02d}.npz') as f:
                raw = dict(f)
            for k in ('seed','slot','keep'):
                np.testing.assert_array_equal(raw[k], ids[law+'_'+k][offset:offset+80])
            for r in reconstruct(raw, law):
                stats['images'] += r.size//19200
                stats['gray'] += r.size
                if law in 'TQ':
                    radius, count = check_pair(r)
                    assert (radius,count) == (2,16)
                    stats['pairs'] += count
            for start in range(0,80,20):
                use = slice(start,start+20)
                rows = slice(offset+start,offset+start+20)
                left = int(raw['counts'][:start].sum())
                right = left+int(raw['counts'][use].sum())
                block = {k: v[left:right] if k in ('index','pixels') else v[use] for k,v in raw.items()}
                check_block({k:v[rows] for k,v in packets.items()}, block, patterns, model, ties, stats)
        print(law, stats['images'], stats['packets'], flush=True)
        del packets
    assert stats['packets'] == 66560 and stats['images'] == 276480 and stats['pairs'] == 20480
    assert stats['gray']==5308416000
    return dict(source=file_hash(ROOT/'results.json'), bound=results['bound'], counts=dict(stats),
                differences=0)


if __name__ == '__main__':
    if not __debug__ or sys.argv[1:]:
        raise RuntimeError('Enable assertions and run without options')
    path = ROOT/'replay.json'
    output = replay()
    if path.exists():
        assert json.loads(path.read_bytes()) == output
    else:
        path.write_text(json.dumps(output, indent=2)+'\n', encoding='utf-8', newline='\n')
    print(output)
