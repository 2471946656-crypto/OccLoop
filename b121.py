"""Replication, sensitivity of rankings to release policy and lane-order prior."""
import csv
import json
import numpy as np
from b12 import ROOT, interval, score

FOLLOWUP = ('rnn','step','six','adaptive','analytic','fixed')


def followup(config):
    assert config['params']['step']==config['params']['rnn']
    for k in FOLLOWUP:
        yield k+'_qwr',k,'qwr',config['params']['step']


def audit(start):
    with (ROOT/f'{start}.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['branch']=='1']
    result = {}
    def values(name):
        data = np.array([[int(r[k]) for k in ('truth','pred','release','query')]
                         for r in rows if r['method']==name]).reshape(60,40,4)
        return data.transpose(2,0,1)
    y,p,k,q = values('rnn_qwr')
    # Fixed schedule. Read first five second views, ignore contents, release first eight.
    result['same_lane'] = dict(total=int((y!=0).sum()),
        fixed_wrong=int(((y!=0)&((np.arange(40)%10)<8)).sum()),
        on_rnn_list=int(((y!=0)&(k==1)).sum()))
    if start in [102000,105000]:
        for key in ['rnn_','rnn_qw','rnn_wr','rnn_qr','step_qwr']:
            _,other,keep,ask = values(key)
            common = (k==1)&(keep==1)
            delta = (((other!=y)*keep)-((p!=y)*k)).sum(1)
            result[key] = dict(common=int(common.sum()),other_errors=int(((other!=y)&common).sum()),
                full_errors=int(((p!=y)&common).sum()),different_queries=int((q!=ask).sum()),
                different_predictions=int((p!=other).sum()),ci=interval(delta))
    return result


if __name__=='__main__':
    config = json.loads((ROOT/'config.json').read_text())
    for start in [108000,111000]:
        score(start,config,followup(config),str(start),'adaptive_qwr')
    stats = {s:audit(s) for s in [102000,105000,108000,111000]}
    (ROOT/'audit.json').write_text(json.dumps(stats,indent=2)+'\n')
    print(stats[102000])
    print([s['same_lane'] for s in stats.values()])
