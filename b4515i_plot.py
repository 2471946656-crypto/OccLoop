"""Build a self-contained, read-only plot of paired scores, never a tuning interface."""
from base64 import b64encode
import csv
import json
import sys
from pathlib import Path
import numpy as np
import b4515i_calcheck as calibration

ROOT=Path(__file__).resolve().parent/'b45'/'onset'
NAMES=['paired','point','fisher','aligned_fit','abs_fit','aligned_clip','abs_clip','position']
COHORTS=['ED','FD','T','EZ','development']


def data():
    fit=calibration.model()
    cut={k:fit['thresholds'][k]['cut'] for k in NAMES}
    with np.load(ROOT/'design.npz') as d:
        keep=d['keep']
        test=d['seed'][keep].tolist()
        train=d['development_seed'].tolist()
    values={}
    def packed(key,x):
        decoded=calibration.values(x,fit)
        scores=np.column_stack([decoded[k] for k in NAMES])
        assert scores.shape==(len(x),len(NAMES)) and np.isfinite(scores).all()
        values[key]=b64encode(scores.astype('<f8').tobytes()).decode('ascii')
    with np.load(ROOT/'development.npz') as f:
        packed('train0',f['x'][0])
        packed('train1',f['x'][1])
    for k in ('E','F','D','Z','FT','DT'):
        with np.load(ROOT/(k+'_potential.npz')) as d:
            packed(k,d['features'][keep])
    timing={k:{} for k in COHORTS[:-1]}
    with (ROOT/'timing.csv').open(encoding='utf8',newline='') as f:
        for row in csv.DictReader(f):
            k,name=row['population'],row['clock']
            if row['cohort']=='release' and k in timing and name in NAMES:
                timing[k][name]=[int(row[a]) for a in ['opportunities','missed','flat_missed',
                                  'sign_reversed_missed','dp_wrong_unresolved','dp_wrong_resolved']]
    assert all(set(v)==set(NAMES) for v in timing.values())
    return dict(names=NAMES,cuts=cut,test=test,train=train,values=values,timing=timing)


def main():
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise RuntimeError('Enable assertions. Use --write only in a reproduction copy.')
    template=(ROOT/'plot.tmpl').read_text(encoding='utf8')
    assert template.count('__DATA__')==1
    body=json.dumps(data(),ensure_ascii=True,allow_nan=False,separators=(',',':'))
    expected=template.replace('__DATA__',body).encode('utf8')
    target=ROOT/'plot.html'
    if sys.argv[1:]:
        target.write_bytes(expected)
    assert target.read_bytes()==expected
    print('Verified 8 fixed scores across 4 released cohorts and the separate development data.')


if __name__=='__main__':
    main()
