"""Post hoc: does lower disagreement hide reproducible mistakes?"""
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path('b25')


def audit(s):
    counts = {}
    with (ROOT/f'{s}.csv').open() as f:
        for row in csv.DictReader(f):
            k = row['method'].rstrip('0123456789')
            unit = row['method'],row['scene']
            counts.setdefault(k,{}).setdefault(unit,[]).append(int(row['truth']==row['guess']))
    out = {}
    for k,units in counts.items():
        assert all(len(v)==4 for v in units.values())
        n = np.array([sum(v) for v in units.values()])
        out[k] = (np.bincount(n,minlength=5)/len(n)).tolist()
        v = json.loads((ROOT/f'{s}.json').read_text())['stats'][k]
        np.testing.assert_allclose([1-n.mean()/4,(n*(4-n)/6).mean(),out[k][4]],
                                   [v['wrong'],v['disagreement'],v['always_correct']])
    return out


if __name__=='__main__':
    report = {s:audit(s) for s in (270000,271000,272000)}
    report['average'] = {k:np.mean([d[k] for d in report.values()],0).tolist() for k in report[270000]}
    (ROOT/'histogram.json').write_text(json.dumps(report,indent=2)+'\n')
    for k,v in report['average'].items():
        print(k,np.round(np.array(v)*100,3))
