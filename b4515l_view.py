"""Small offline explorer. Images always come from the first group on the released list."""
from base64 import b64encode
from pathlib import Path
import csv,json,sys
import numpy as np

ROOT=Path(__file__).resolve().parent/'b45'/'mosaic'
HEADS={'W':['between16','linear','mix','fisher16','instant'],
       'M':['logit48','fisher48','weighted','fisher16','unprojected','view0','view1']}
RULES=['one_guard_dp','one_pair','one_blind']


def encode(x):
    y,u=np.nonzero(x)
    v=np.column_stack([u,y,x[y,u]]).astype('u1')
    return b64encode(v.tobytes()).decode()


def build():
    with np.load(ROOT/'design.npz') as f:
        i=int(np.flatnonzero(f['keep'])[0])
        seed=int(f['seed'][i])
        beta=float(f['beta'][i])
    assert i<20
    report=json.loads((ROOT/'results.json').read_bytes())
    table={}
    with (ROOT/'timing.csv').open(encoding='utf8',newline='') as f:
        for r in csv.DictReader(f):
            if r['split']!='release' or r['state'] not in ['all','C','S','J','R']:
                continue
            if r['clock'] not in HEADS[r['exposure']]:
                continue
            key='/'.join(r[k] for k in ('optic','state','exposure','clock','decoder'))
            table[key]=[int(r[k]) for k in ['identities','wrong','missed','informative_window_wrong']]
    assert len(table)==360
    images,examples={},{}
    for law in ['F','D','FT','DT']:
        with np.load(ROOT/'bank'/f'{law}_00.npz') as f:
            assert int(f['seed'][i])==seed
            width=float(f['width'][i,4])
            polarity=int(f['polarity'][i,4])
            for rig,prefix in enumerate(['','shift_']):
                c=f[prefix+'counts']
                index=f[prefix+'index']
                gray=f[prefix+'pixels']
                j=int(c[:i].sum()+c[i,0,:4].sum())
                for camera in range(2):
                    stop=j+int(c[i,0,4,camera])
                    whole=np.zeros(19200,'u1')
                    whole[index[j:stop]]=gray[j:stop]
                    a=whole.reshape(120,160)
                    b=f[prefix+'mosaic'][i,camera]
                    u=f[prefix+'flat'][i,camera]
                    x,y=np.mgrid[:120,:160]
                    same=(x+y)%2==0
                    np.testing.assert_array_equal(a[same],b[same])
                    row,col=np.nonzero(a|b|u)
                    x0=max(0,min(120,int(col.min()+col.max())//2-19))
                    y0=max(0,min(80,int(row.min()+row.max())//2-19))
                    assert x0<=col.min()<=col.max()<x0+40
                    assert y0<=row.min()<=row.max()<y0+40
                    key=f'{law}/{rig}/{camera}'
                    images[key]=dict(W=encode(a),M=encode(b),U=encode(u),x=x0,y=y0)
                    j=stop
        for state in 'CSJR':
            for a,heads in HEADS.items():
                key=law+state+a
                with np.load(ROOT/(key+'_potential.npz')) as p,np.load(ROOT/(key+'_labels.npz')) as y:
                    cols=[report['controllers'][a].index(k) for k in heads]
                    clocks=p['choices'][i,cols]
                    rule=[report['methods'].index(k) for k in RULES]
                    answer=p['policies'][i,:,:,:,0][:,:,rule]
                    loss=(answer!=y['truth'][i,...,None]).sum(1)
                    examples[key]=dict(clock=clocks.tolist(),errors=loss[clocks].tolist())
    return dict(seed=seed,beta=beta,width=width,polarity=polarity,images=images,
                examples=examples,counts=table,heads=HEADS,decoders=RULES)


def main():
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise RuntimeError('Use --write in a new copy')
    t=(ROOT/'view.tmpl').read_text('utf8')
    assert t.count('__DATA__')==1
    text=t.replace('__DATA__',json.dumps(build(),allow_nan=False,separators=(',',':'))).encode('utf8')
    out=ROOT/'view.html'
    if sys.argv[1:]:
        out.write_bytes(text)
    assert out.read_bytes()==text
    print('Exposure explorer verified',len(text),'bytes')


if __name__=='__main__':
    main()
