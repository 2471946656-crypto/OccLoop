"""Single-page audit of four fixed states. Archive only the first released group in the page."""
from base64 import b64encode
from pathlib import Path
import csv,json,sys
import numpy as np

ROOT=Path(__file__).resolve().parent/'b45'/'registration'
NAMES=['mix','fisher16','linear','instant','persistent','fitted','median','mean','point16','center16']
RULES=['one_guard_dp','one_pair','one_blind']
STATES='CSJR'


def build():
    with np.load(ROOT/'design.npz') as f:
        i=int(np.flatnonzero(f['keep'])[0])
        seed=int(f['seed'][i])
        beta=float(f['beta'][i])
    assert i<20
    report=json.loads((ROOT/'results.json').read_bytes())
    columns=[report['controllers'].index(k) for k in NAMES]
    table={}
    with (ROOT/'timing.csv').open(encoding='utf8',newline='') as f:
        for row in csv.DictReader(f):
            if row['split']!='release' or row['state'] not in list(STATES) or row['clock'] not in NAMES:
                continue
            name='/'.join(row[k] for k in ('optic','clock','decoder','state'))
            table[name]=[int(row[k]) for k in ['identities','wrong','missed','informative_window_wrong']]
    assert len(table)==len(NAMES)*3*4*2
    examples={}
    images={}
    for law in ['F','D','FT','DT']:
        with np.load(ROOT/'bank'/f'{law}_00.npz') as f:
            assert int(f['seed'][i])==seed
            for state in [0,1]:
                tag='shift_' if state else ''
                count=f[tag+'counts']
                idx=f[tag+'index']
                gray=f[tag+'pixels']
                j=int(count[:i].sum())
                for t in range(5):
                    for cam in range(2):
                        end=j+int(count[i,0,t,cam])
                        record=np.zeros((end-j,3),'u1')
                        record[:,0]=idx[j:end]%160
                        record[:,1]=idx[j:end]//160
                        record[:,2]=gray[j:end]
                        assert record[:,0].max()<160 and record[:,1].max()<120
                        key=f'{law}/{state}/{t}/{cam}'
                        images[key]=b64encode(record.tobytes()).decode()
                        j=end
        for state in STATES:
            code=law+state
            with np.load(ROOT/(code+'_potential.npz')) as p,np.load(ROOT/(code+'_labels.npz')) as y:
                chosen=p['choices'][i,columns]
                pred=p['policies'][i,:,:, :,0][:,:,[report['methods'].index(k) for k in RULES]]
                loss=(pred!=y['truth'][i,...,None]).sum(1)
                examples[code]=dict(clock=chosen.tolist(),errors=loss[chosen].tolist(),
                                    posterior=p['state_prob'][i].tolist(),offset=float(p['offset'][i,-1]),
                                    late=float(np.exp(-np.logaddexp(0.,-p['margins'][i,-4]))))
    return dict(seed=seed,beta=beta,images=images,examples=examples,counts=table,methods=NAMES,decoders=RULES)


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
    print('Four-state viewer verified',len(text),'bytes')


if __name__=='__main__':
    main()
