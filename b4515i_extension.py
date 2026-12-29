"""B45.15i secondary family locked after development and before any evaluation rendering."""
from pathlib import Path
from decimal import Decimal,localcontext
from hashlib import sha256
from math import comb
import numpy as np
import json

ROOT=Path(__file__).resolve().parent/'b45'/'onset'
CAL='a411fc5429297a3a548cd260cd419d4c2b38e18bb82760c77aca6dd9c12892a5'
FAMILY=50
DP,LEARN='one_guard_dp','one_pair'
CHOSEN='aligned_fit'
SETS={'ED':['E','D'], 'FD':['F','D'], 'T':['FT','DT']}
SUB=[(pop,CHOSEN,DP,k,DP) for k in ['fisher','abs_fit','paired','aligned_clip','position'] for pop in SETS]
SUB.extend((k,CHOSEN,'ramp',CHOSEN,'flat') for k in ['FD','T'])
SUB.extend((k,CHOSEN,LEARN,CHOSEN,DP) for k in SETS)
SUB.extend((k,CHOSEN,LEARN,'fisher',DP) for k in SETS)
SUB.extend((k,CHOSEN,DP,'fisher','one_blind') for k in SETS)


def compare(x,y,units,i):
    delta=y-x
    wins=int((delta>0).sum())
    losses=int((delta<0).sum())
    n=wins+losses
    tail=sum(comb(n,j) for j in range(n+1) if abs(n-2*j)>=abs(wins-losses))
    with localcontext() as ctx:
        ctx.prec=18
        p=str(Decimal(tail)/(1<<n))
    values,counts=np.unique(delta,return_counts=True)
    sampled=np.random.default_rng([451595,i]).multinomial(len(x),counts/len(x),size=20000)
    gains=(100/units)*((sampled*values).sum(1)/len(x))
    ci=np.quantile(gains,[.025,.975])
    sig=tail*20*FAMILY<(1<<n)
    return dict(gain_points=float(delta.mean()*100/units),ci_points=ci.tolist(),n=len(x)*units,
                errors=[int(x.sum()),int(y.sum())],p=p,tail=str(tail),wins=wins,losses=losses,
                ties=len(x)-n,passed=bool(sig and wins>losses and delta.sum()>0 and ci.min()>0),
                worse=bool(sig and wins<losses and delta.sum()<0 and ci.max()<0))


def main():
    if not __debug__:
        raise RuntimeError('Enable assertions')
    cal=(ROOT/'calibration.json').read_bytes()
    assert sha256(cal).hexdigest()==CAL and len(SUB)==26
    fit=json.loads(cal)['model']
    assert fit['classic']=='fisher' and fit['absbest']=='abs_clip'
    assert min(fit['thresholds'],key=lambda k:fit['thresholds'][k]['errors'])==CHOSEN
    report=(ROOT/'results.json').read_bytes()
    r=json.loads(report)
    assert len(r['tests'])==24 and r['tests'][2:5]!=r['tests'][5:8]  # different names
    for i in range(3):
        assert r['tests'][i+2]['errors']==r['tests'][i+5]['errors']
    with np.load(ROOT/'design.npz') as f:
        take=np.flatnonzero(f['keep'])
    assert len(take)==648
    errors={}
    for k in ('E','F','D','FT','DT'):
        with np.load(ROOT/(k+'_potential.npz')) as d,np.load(ROOT/(k+'_labels.npz')) as y:
            answer=d['policies']
            true=y['truth']
            choice=d['choices']
            flat=d['symmetric']
        assert np.array_equal(choice[:,r['controllers'].index('classic')],
                              choice[:,r['controllers'].index('fisher')])
        for c,m in sorted({pair for _,a,b,z,v in SUB for pair in [(a,b),(z,v)]}):
            j=r['controllers'].index(c)
            idx=(flat if m=='flat' else choice)[take,j]
            if m in ('flat','ramp'):
                err=idx!=(1 if k[0] in 'EF' else 2)
                count=r['conditions'][k]['release']['flat' if m=='flat' else 'hits'][j]
                assert int(err.sum())==len(take)-count
            else:
                l=r['methods'].index(m)
                err=(answer[take,idx,:,l,0]!=true[take,idx]).sum(axis=1)
                assert int(err.sum())==r['scores']['release'][k]['errors'][j][l][0]
            errors[k,c,m]=err.astype(int)
    second=[]
    for i,(pop,a,b,c,d) in enumerate(SUB):
        def total(s,m):
            return sum(errors[k,s,m] for k in SETS[pop])
        entry=compare(total(a,b),total(c,d),2 if b=='ramp' else 4,i)
        second.append(dict(cohort=pop,candidate=[a,b],base=[c,d],**entry))
    def classify(t):
        sig=int(t['tail'])*20*FAMILY<(1<<(t['wins']+t['losses']))
        if sig and t['passed']:
            return 'lower'
        if sig and t['worse']:
            return 'higher'
        return 'unresolved'
    values=[classify(t) for t in r['tests']+second]
    out=dict(source=sha256(report).hexdigest(),calibration=CAL,threshold=.05/FAMILY,
             joint=values,secondary=second)
    path=ROOT/'extension.json'
    if path.exists():
        assert json.loads(path.read_bytes())==out
    else:
        path.write_text(json.dumps(out,indent=2)+'\n',encoding='utf8',newline='\n')
    print('Joint family',[(k,values.count(k)) for k in ('lower','higher','unresolved')])
    print(sha256(path.read_bytes()).hexdigest())


if __name__=='__main__':
    main()
