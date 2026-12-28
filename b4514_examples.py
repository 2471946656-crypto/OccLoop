"""Post-test examples. Each prediction receives one measured nine-pair packet."""
import json
import numpy as np
from b4514_grid import ROOT, ARMS, N, unpack, save, npz, file
from b4514_predict import packet, infer

# First released mirror, first Q ranker-only error, first reverse L outcome,
# and first released R singleton. Indices are illustrative, not a new split.
PICKS = dict(T=0,Q=49,L=14,R=1)


def sample(law,row):
    with np.load(file('test',law,row//N)) as bank:
        index = row%N
        n = bank['counts']
        start = int(n[:index].sum())
        s = slice(start,start+int(n[index].sum()))
        frames = unpack(dict(counts=n[index],index=bank['index'][s],pixels=bank['pixels'][s]))
        camera = bank['hom'][index]
        width = bank['width'][index]
        polarity = bank['polarity'][index]
    return frames,camera,width,polarity


def main():
    out = ROOT/'examples'
    out.mkdir(exist_ok=True)
    methods = json.loads((ROOT/'results.json').read_text(encoding='utf-8'))['methods']
    records = {}
    for law,row in PICKS.items():
        frames,h,width,polarity = sample(law,row)
        with np.load(ROOT/(law+'.npz')) as d,np.load(ROOT/'tied_answers.npz') as t:
            assert d['keep'][row].all()
            for arm in (range(3) if law in 'TQ' else (1,)):
                for w in range(frames.shape[1]):
                    label = law+'_'+ARMS[arm]+'_'+str(w)
                    rec = packet(frames[arm,w],h,width,polarity if arm else np.zeros(9,int))
                    npz(out/(label+'.npz'),**rec)
                    result = infer(rec,True)
                    answer = result['benchmark']
                    for name in ('classical_direction','learned'):
                        expected = d['answers'][row,arm,w,methods.index(name)]
                        assert answer[name]['exit_to_entry'][0]==expected
                        assert answer[name]['path']==d['routes'][row,arm,w,methods.index(name)-1]
                    if arm==1:
                        assert answer['fitted_dp']['exit_to_entry'][0]==t[law][row,w,-3]
                    records[label] = dict(row=row,world=w,arm=ARMS[arm],
                                   truth=int(d['truth'][row,arm,w]),inference=result)
    save(out/'expected.json',records)
    print('packets checked',len(records))


if __name__=='__main__':
    main()
