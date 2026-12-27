"""Post-hoc paired attribution. No decisions or operating points are fitted here."""
import csv
import json
from pathlib import Path
import numpy as np

ROOT = Path('b22')
TAGS = ['242000','243000','244000','bank245000','bank246000','bank247000']


def audit(tag):
    with (ROOT/f'{tag}.csv').open() as f:
        data = list(csv.DictReader(f))
    logs = []
    for seed in [22,23,24]:
        a,b = [[r for r in data if r['method']==k+str(seed)] for k in ['dynamic','uniform']]
        assert [r['seed'] for r in a]==[r['seed'] for r in b]
        counts = np.array([int(r['extra']) for r in a])
        acc,base = [np.array([r['accept']=='1' for r in rows]) for rows in (a,b)]
        miss,ref = [np.array([r['guess']!=r['truth'] for r in rows]) for rows in (a,b)]
        skipped = counts==0
        extra = counts==2
        assert (miss[counts==1]==ref[counts==1]).all()
        out = dict(skip_lost=(skipped&miss&~ref).sum(),skip_saved=(skipped&ref&~miss).sum(),
                   second_lost=(extra&miss&~ref).sum(),second_saved=(extra&ref&~miss).sum(),
                   changed=(acc&~base).sum(),both_net=((acc&base&miss).sum()-(acc&base&ref).sum()),
                   new_wrong=(acc&~base&miss).sum(),removed_wrong=(base&~acc&ref).sum())
        assert out['both_net']+out['new_wrong']-out['removed_wrong']==(acc&miss).sum()-(base&ref).sum()
        assert out['skip_lost']-out['skip_saved']+out['second_lost']-out['second_saved']==miss.sum()-ref.sum()
        logs.append(out)
    return {k:float(np.mean([r[k] for r in logs])) for k in logs[0]}


if __name__=='__main__':
    table = {k:audit(k) for k in TAGS}
    (ROOT/'attribution.json').write_text(json.dumps(table,indent=2)+'\n')
