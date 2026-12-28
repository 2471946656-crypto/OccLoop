"""Build a standalone case explorer using only synthetic stereo images and published outputs."""
from base64 import b64encode
import json
import cv2
import numpy as np
from b45_grid import ROOT, file, PAIRS, TICKS, P


def make():
    banks = {d:dict(np.load(ROOT/f'{d}.npz')) for d in 'CD'}
    c,r = banks.values()
    row = np.arange(len(c['keep']))
    k = np.flatnonzero(c['keep']&(c['unique'][row,0,c['net']]==4)&
                       (r['unique'][row,0,c['net']]<4)&(c['unique'][row,0,c['fixed_spread']]<4))[0]
    images = {}
    def frame(x):
        key = x.tobytes()
        if key not in images:
            encoded = cv2.imencode('.png',x)[1]
            np.testing.assert_array_equal(cv2.imdecode(encoded,0),x)
            images[key] = b64encode(encoded).decode('ascii')
        return list(images.keys()).index(key)
    data = dict(seed=int(c['seed'][k]),pairs=TICKS[PAIRS].tolist(),truth=c['truth'][k].tolist(),
                exits=(P+1).tolist(),actions={n:int(c[n][k]) for n in ('net','nominal','fixed_spread','linear')})
    for d,z in banks.items():
        with np.load(file(d,k//20)) as f:
            index = f['select'][k%20]
            pixels = f['frames'][index]
            a = f['motion'][k%20]
            inside = pixels[:,10:].reshape(4,2,13,2,120,160)
            ref = [[frame(im) for im in p] for p in pixels[0,:5]]
            if 'pre' in data:
                assert data['pre']==ref
            data['pre'] = ref
            out = dict(centers=a[6:8].tolist(),duration=float(a[8]),width=f['width'][k%20,10:].reshape(2,13).tolist(),
                       images=np.array([frame(x) for x in inside.reshape(-1,120,160)]).reshape(4,2,13,2).tolist())
            for name in ('dp','spread','contract','unique'):
                out[name] = z[name][k].tolist()
            data[d] = out
    data['pixels'] = list(images.values())
    template = (ROOT/'view.tmpl').read_text(encoding='utf8')
    (ROOT/'explore.html').write_text(template.replace('DATA_B45',json.dumps(data,separators=(',',':'))),
                                    encoding='utf8')
    print('paired carrier',k,data['seed'],'images',len(images))


if __name__=='__main__':
    make()
