"""Audit all test pixels with temporal moments and an independent continuous path integral.

Only the archived motion parameters and shared nuisance draws are used to
form expected readouts. Do not fit, modify or regenerate a study record.
"""
import json
import numpy as np
from b4514_verify import ROOT,LAWS,truth,file_hash

GRID = np.indices((120,160))[::-1].reshape(2,-1)
POINTS = np.vstack([GRID,np.ones(GRID.shape[1])])
TICK = np.arange(-4,5)
DOSE = 360*65535


def check(f,law):
    bodies = truth(f,law)
    midpoint = bodies.mean(-1,keepdims=True)
    location = midpoint+(bodies-midpoint)*np.exp(1j*f['rotation'][...,None,None])
    location += (f['jitter'][:,:,0]+1j*f['jitter'][:,:,1])[:,None,:,None,None]
    width = f['width']
    counts = f['counts']
    all_frames = counts.size
    wrong = np.zeros(3,'i8')
    peak = np.zeros(3,'i8')
    start = 0
    for i,(seed,h) in enumerate(zip(f['seed'],f['hom'])):
        n = int(counts[i].sum())
        observed = np.zeros((counts[i].size,19200),'u1')
        observed[np.repeat(np.arange(len(observed)),counts[i].ravel()),
                 f['index'][start:start+n]] = f['pixels'][start:start+n]
        observed = observed.reshape(*counts[i].shape,-1)
        start += n
        for view in (0,1):
            inv = np.linalg.inv(h[view])
            x,y,z = inv@POINTS
            pos = (x+1j*y)/z
            sigma = np.sqrt(abs(np.linalg.det(inv)/z**3))*(1.65 if law=='Q' else 1.22)
            for slot in range(9):
                pts = location[i,:,slot]
                # Every tap is within V*halfwidth of its own midpoint. Include
                # enough margin for the complete edge transition of a pixel.
                dist = np.abs(pos-pts[0,4,0])
                dist = np.minimum(dist,np.abs(pos-pts[0,4,1]))
                keep = dist<.07+sigma.max()/2+.16*width[i,slot]/2+1.e-10
                assert np.all(observed[:,:,slot,view,~keep]==0)
                uv = pos[keep]
                radius = np.abs(uv-pts[:,:,:,None]).min(2)
                a = np.clip((.07+sigma[keep]/2-radius)/sigma[keep],0.,1.)
                if law=='Q':
                    a = 3*a*a-2*a*a*a
                pixels = np.rint(65535*a).astype('i8')
                sign = int(f['polarity'][i,slot])*(1-2*view)
                steady = pixels.sum(1)*40
                moment = (pixels*TICK[None,:,None]).sum(1)
                ramp = steady+9*sign*moment
                shifted = 60*pixels[:,TICK*sign>=-1].sum(1)
                raw = np.stack([steady,ramp,shifted])/DOSE
                u,v = GRID[:,keep]
                rng = np.random.default_rng([451406,int(seed),slot,view])
                gain = rng.uniform(120,218) if law=='Q' else rng.uniform(145,202)
                shift = rng.uniform(0,2*np.pi)
                factor = 1+(.25 if law=='Q' else .12)*np.cos(.42*u+.21*v+shift)**5
                noise = rng.normal(0,7.5 if law=='Q' else 4.,19200)[keep]
                values = np.where(raw>0,np.rint(raw*(gain*factor)+noise),0.).clip(0,255)
                difference = abs(values-observed[:,:,slot,view][:,:,keep])
                wrong += np.count_nonzero(difference,axis=(1,2))
                peak = np.maximum(peak,difference.max((1,2)).astype('i8'))
    return all_frames,wrong,peak


def main():
    if not __debug__:
        raise RuntimeError('Run with assertions')
    result = {}
    for law in LAWS:
        n = 0
        wrong,peak = np.zeros((2,3),int)
        for j in range(8):
            with np.load(ROOT/'bank'/f'test_{law}_{j:02d}.npz') as f:
                m,x,y = check(dict(f),law)
            n += m
            wrong += x
            peak = np.maximum(peak,y)
        result[law] = dict(images=n,gray_values=n*19200,differences=wrong.tolist(),
                           max_intensity_diff=peak.tolist())
        print(law,result[law],flush=True)
    report = dict(design=file_hash(ROOT/'design.npz'),arms=['flat','ramp','offset'],laws=result,
                  total=sum(x['gray_values'] for x in result.values()),
                  different=sum(sum(x['differences']) for x in result.values()))
    (ROOT/'sensor_audit.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8',newline='\n')


if __name__=='__main__':
    main()
