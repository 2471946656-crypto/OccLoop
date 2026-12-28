"""Supplementary detector comparisons from saved test traces, identical event scoring."""
from b37 import np,ROOT,SCENES,RUNS,events,filter_trust,json


def hysteresis(q):
    state = 0
    out = []
    for p in q:
        new = 1 if p>=.8 else -1 if p<=.2 else state
        out.append(new if state and state!=new else 0)
        state = new
    return np.array(out)


def main():
    data = np.genfromtxt(ROOT/'trace.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
    result = {}
    for scene in SCENES:
        totals = {}
        for j in range(RUNS):
            rows = data[(data['scene']==scene)&(data['run']==j)]
            w = rows['trust']
            alarms = dict(raw=hysteresis(w),single=filter_trust(w,(.12,))[:,-1],b37=rows['alarm'])
            for k,v in alarms.items():
                n,a,d = events(scene,rows['mix'],v)
                stats = totals.setdefault(k,[0,0,0])
                stats[0] += n
                stats[1] += a
                stats[2] += len(d)
        result[scene] = totals
    print(result)
    (ROOT/'alarms.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    main()
