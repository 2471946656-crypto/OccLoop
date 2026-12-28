"""Build a self-contained offline reader from measured results and unchanged grayscale pixels."""
from base64 import b64encode
import json
from pathlib import Path
import struct
import zlib
import numpy as np

ROOT = Path('b44/axis')
SCOPES = ['new','repeat','switched','field','spread','fork','relay','saturation','asymmetric','yaw','harmonic']


def frame_uri(img):
    # Lossless grayscale serialization, one PNG per raw camera frame. No annotation or normalization.
    assert img.dtype==np.uint8 and img.shape==(120,160)
    def chunk(k,data):
        return (struct.pack('>I',len(data))+k+data+struct.pack('>I',zlib.crc32(k+data)))
    a = bytes.fromhex('89504e470d0a1a0a')
    a += chunk(b'IHDR',struct.pack('>IIBBBBB',160,120,8,0,0,0,0))
    a += chunk(b'IDAT',zlib.compress(b''.join(bytes(1)+r.tobytes() for r in img),9))
    a += chunk(b'IEND',b'')
    return 'data:image/png;base64,'+b64encode(a).decode('ascii')


def cases():
    with np.load(ROOT/'stable.npz') as f:
        d = {k:f[k][:96] for k in ['truth','common','ok','seed','axis','anisodp','offers16','offers','outcomes']}
    y = np.broadcast_to(d['truth'][:,:,None],d['axis'].shape)
    ok = d['common'][:,:,None]&d['ok']
    has = d['offers'][(*np.indices(y.shape),y)]
    had = d['offers16'][(*np.indices(y.shape),y)]
    rescued = (d['axis']==y)&(d['anisodp']!=y)
    harmed = (d['axis']!=y)&(d['anisodp']==y)
    flow = np.arange(96)[:,None,None]
    options = [('误伤 · 倾斜分流',harmed&(flow>=48)&(flow<72)),
               ('救回 · 变速接力',rescued&(flow>=72)),
               ('误伤 · 工件组开合',harmed&(flow>=24)&(flow<48)),
               ('救回 · 位置偏移',rescued&(flow<24)),
               ('强 DP 独有的正确建议',has&~had),
               ('没有正确建议',~has)]
    examples = []
    for name,condition in options:
        j,t,k = map(int,np.argwhere(ok&condition)[0])
        indices = [*range(5),10,11+k,*range(5,10)]
        with np.load(ROOT/f'run{j:03d}.npz') as f:
            images = f['frames'][t,indices]
            assert f['seed'][t]==d['seed'][j,t]
        idx = (j,t,k)
        pred = int(d['axis'][idx])
        initial = int(d['anisodp'][idx])
        alternatives = [[int(a),*map(float,d['outcomes'][j,t,k,a])] for a in np.flatnonzero(d['offers'][idx])
                        if a!=initial]
        examples.append(dict(name=name,flow=j,row=t,draw=k,seed=int(d['seed'][j,t]),label=int(y[idx]),
                             initial=initial,exit=pred,choices=alternatives,domain=SCOPES[3+j//24],
                             frames=[[frame_uri(cam) for cam in pair] for pair in images]))
    return examples


def dataset():
    stats = json.loads((ROOT/'results.json').read_text())
    order = ['anisodp','beta10','b445','prior_pool','physical17','inserted','dp','fitted','cubic']
    methods = order+[k for k in stats['primary'] if k not in order]+stats['ablations']+['again','third']
    assert len(set(methods))==len(methods)
    groups = {}
    for tag in SCOPES:
        info = stats[tag]
        values = info['metrics']
        def row(k):
            v = values[k]
            p = info['primary'].get(k,info['ablation'].get(k,{})).get('holm')
            return [v['errors'],v['persistent'],v['rescue'],v['harm'],v['wrong_to_wrong'],
                    *[round(x,3) for x in v['saved']],p]
        groups[tag] = dict(n=info['trials'],axis=row('axis')[:2],pool=[row(k) for k in methods])
    return dict(groups=groups,methods=methods,main=len(stats['primary']),cases=cases())


def main():
    payload = json.dumps(dataset(),ensure_ascii=False,allow_nan=False,separators=(',',':'))
    template = (ROOT/'view.tmpl').read_text(encoding='utf-8')
    assert template.count('__RESULTS__')==1
    output = template.replace('__RESULTS__',payload)
    (ROOT/'explore.html').write_text(output,encoding='utf-8')
    print('offline HTML bytes',len(output.encode('utf-8')))


if __name__=='__main__':
    main()
