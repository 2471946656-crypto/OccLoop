"""Post-hoc audit of whether confidence separates helpful from harmful priors."""
from b13 import ROOT, csv, json, np


def audit(start):
    methods = ['rnn_none','rnn_fixed','rnn_trust']
    with (ROOT/f'{start}.csv').open() as f:
        rows = {k:[] for k in methods}
        for r in csv.DictReader(f):
            if r['method'] in rows and r['branch']=='1':
                rows[r['method']].append(r)
    def col(m,key):
        return np.array([float(r[key]) for r in rows[m]])
    base,fixed,trust = methods
    for key in ['episode','step','query','release','truth']:
        for k in methods[1:]:
            np.testing.assert_array_equal(col(k,key),col(base,key))
    wrong = {k:col(k,'pred')!=col(k,'truth') for k in methods}
    use = col(base,'release')==1
    high = col(trust,'weight')>=.5
    results = {}
    for level,mask in [('low',~high),('high',high)]:
        selected = mask&use
        results[level] = dict(n=int(selected.sum()),base=int(wrong[base][selected].sum()))
        for k in [fixed,trust]:
            results[level][k] = dict(saved=int((selected&wrong[base]&~wrong[k]).sum()),
                                     harmed=int((selected&~wrong[base]&wrong[k]).sum()))
    return results


if __name__=='__main__':
    report = {s:audit(s) for s in [122000,126000]}
    (ROOT/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)
