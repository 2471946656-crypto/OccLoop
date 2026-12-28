"""Exploratory attribution and paired forecast diagnostics from saved logs."""
from pathlib import Path
import json
import numpy as np

ROOT = Path('b29')


def audit(splits=(310000,311000,312000),extra=()):
    rows = np.concatenate([np.genfromtxt(ROOT/f'{s}.csv',names=True,delimiter=',',dtype=None,encoding='utf8')
                           for s in splits])
    def view(k):
        v = rows[rows['method']==k]
        g = np.stack([v[f'g{i}'] for i in range(4)])
        accept = np.stack([v[f'release{i}'] for i in range(4)]).astype(bool)
        return v,g!=v['truth'],accept
    x,old,a = view('base')
    result = {}
    for k in ('auto','exact','raw','b28auto','b28')+extra:
        v,new,b = view(k)
        for name in ('scene','seed','source','truth','fixed'):
            np.testing.assert_array_equal(v[name],x[name])
        fixed = v['fixed'].astype(bool)
        common = a&b
        counts = {'old':old&a,'new':new&b,'dropped':a&~b,'dropped_bad':a&~b&old,
                  'added_bad':b&~a&new,'fixed_common':common&old&~new,'broken_common':common&new&~old,
                  'pre_fixed_repaired':fixed&old&~new,'pre_fixed_broken':fixed&new&~old,
                  'fixed_original':a&new,'original_on_dynamic':b&old}
        d = {name:z.sum().item()/12 for name,z in counts.items()}
        assert abs(d['old']-d['new']-d['dropped_bad']+d['added_bad']-d['fixed_common']+d['broken_common'])<1e-8
        gain = old.mean(0)-new.mean(0)
        net = (old.all(0)&(new.sum(0)<=1)).astype(float)-(new.all(0)&(old.sum(0)<=1))
        forecast = {}
        for seed in (23,24,25,'all'):
            use = v['source']!=v['chosen']
            if seed!='all':
                use &= v['seed']==seed
            out = dict(actions=int(use.sum()))
            for field,y in [('gain',gain),('net',net)]:
                target = y[use]
                if not len(target):
                    continue
                out[field] = dict(actual=target.sum(),zero_mse=(target**2).mean())
                for key in ('raw','cal'):
                    z = v[key+'_'+field][use]
                    out[field][key] = dict(total=z.sum(),mse=((target-z)**2).mean(),
                                           correlation=float(np.corrcoef(z,target)[0,1]) if z.std()*target.std()>0 else None)
            forecast[str(seed)] = out
        result[k] = dict(counts=d,forecast=forecast)
    return result


if __name__=='__main__':
    report = audit()
    (ROOT/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report['auto']['counts'])
    for k in ('auto','exact','b28auto'):
        print(k,report[k]['forecast']['all'])
        print([(r,d['actions'],d.get('gain',{}).get('actual')) for r,d in report[k]['forecast'].items()])
