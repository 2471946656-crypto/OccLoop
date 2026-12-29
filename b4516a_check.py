"""Audit B45.16a by direct burst enumeration and a different lift feasibility test."""
from pathlib import Path
from random import Random
from math import ceil,floor,pi
from hashlib import sha256
from itertools import combinations
import sys,io,csv,json
from b4516a_clock import Rig,robust_grid

ROOT=Path(__file__).resolve().parent/'b45'/'trigger'
TIME=50000
RATE=1.7
ALPHA=.12


def direct_windows(t,e,w,B,b):
    """All half-unit start positions. Integer bounds mean this includes every optimum."""
    possible=set()
    for q in range(-2*B-2*max(e)-max(w),2*(t[-1]+max(e))+max(w)+1):
        # Enumerate each actual center in half-steps, rather than projecting its window.
        affected=[]
        for i in range(1,len(t)-1):
            if any(max(x-w[i],q)<=min(x+w[i],q+2*B)
                   for x in range(2*(t[i]-e[i]),2*(t[i]+e[i])+1)):
                affected.append(i)
        possible.update(frozenset(s) for j in range(len(affected)+1)
                        for s in combinations(affected,j))
    yes={frozenset()}
    for _ in range(b):
        yes={x|y for x in yes for y in possible}
    gap=max(t[j]-t[i]+e[j]+e[i] for i in range(len(t)-1) for j in range(i+1,len(t))
            if any(all(x in a|c for x in range(i+1,j)) for a in yes for c in yes))
    return yes,gap


def feasibility(rig,y,rate,alpha,ignore):
    """Brute force the lift indices. For fixed times use the all-pairs Lipschitz
    extension criterion. Solve every pair's lower time bound by longest paths.
    """
    candidates=set()
    n=len(y)
    lo=[x/1.e6 for x in rig.lo]
    hi=[x/1.e6 for x in rig.hi]
    def visit(path,i):
        if i==n:
            candidates.add(path[-1][2]%2)
            return
        if i in ignore:
            visit(path,i+1)
            return
        r=rate*(hi[i]-lo[0])+2*alpha
        a=ceil((y[0]-r-y[i])/pi-1.e-10)
        c=floor((y[0]+r-y[i])/pi+1.e-10)
        for k in range(a,c+1):
            center=y[i]+pi*k
            s=lo[i]
            for ref,time,_ in path:
                amount=max(0.,abs(center-ref)-2*alpha)
                if rate==0:
                    if amount>1.e-10:
                        s=float('inf')
                else:
                    s=max(s,time+amount/rate)
            if s<=hi[i]+1.e-10:
                visit((*path,(center,s,k)),i+1)
    visit(((y[0],lo[0],0),),1)
    return candidates


def witness_check(rig,rate,alpha):
    q=rig.witness(rate,alpha)
    times=[v/2 for v in q['actual2']]
    assert all(lo<=x<=hi for lo,x,hi in zip(rig.lo,times,rig.hi))
    parity=[]
    for key,deleted,starts in zip(['first','second'],q['missing'],q['starts2']):
        v=q[key]
        assert len(starts)<=rig.b and all(0<i<len(times)-1 for i in deleted)
        for i,(x,measured,u) in enumerate(zip(times,q['axis'],v)):
            if i:
                assert x>times[i-1]
                assert abs(u-v[i-1])<=rate*(x-times[i-1])/1.e6+1.e-10
            if i in deleted:
                w=rig.w[i]/2
                assert any(max(x-w,p/2)<=min(x+w,p/2+rig.B) for p in starts)
            else:
                assert abs((measured-u+pi/2)%pi-pi/2)<=alpha+1.e-10
        assert abs(v[0]-q['axis'][0])<=alpha+1.e-10
        parity.append(round((v[-1]-q['axis'][-1])/pi)%2)
    assert parity==[0,1]
    assert rig.solve(q['axis'],rate,alpha)['status']=='ambiguous'
    exposed=Rig([s-q['actual2'][0] for s in q['actual2']],0,[2*w for w in rig.w],2*rig.B,rig.b)
    assert exposed.solve(q['axis'],rate/2,alpha)['status']=='ambiguous'
    return q


def cases(n=3000):
    rng=Random(451621)
    sizes=[0,0,0]
    pairs=bad=branches=0
    for i in range(n):
        m=rng.randint(0,6)
        e=[rng.randint(0,2) for _ in range(m+2)]
        w=[rng.randint(0,4) for _ in e]
        t=[0]
        for e1,e2 in zip(e,e[1:]):
            t.append(t[-1]+rng.randint(1,7)+e1+e2)
        B=rng.randint(0,8)
        b=rng.choice([0,1,1,2])
        scale=lambda v:[z*TIME for z in v]
        rig=Rig(scale(t),scale(e),scale(w),B*TIME,b)
        possible,gap=direct_windows(t,e,w,B,b)
        assert gap*TIME==rig.worst()['gap_us']
        maximal=sorted(tuple(sorted(mask)) for mask in possible
                       if not any(mask<x for x in possible))
        assert maximal==list(rig.covers())
        rate=0. if i%25==0 else rng.uniform(.3,2.6)
        alpha=rng.uniform(0,.55)
        direction=rng.uniform(-pi,pi)
        speed=rng.uniform(-rate,rate)
        if i%2==0:
            y=[(direction+speed*(s+rng.uniform(-u,u))*TIME/1.e6+
                rng.uniform(-alpha,alpha)+pi/2)%pi-pi/2 for s,u in zip(t,e)]
        else:
            y=[rng.uniform(-pi,pi) for _ in e]
        wanted=set()
        for group in possible:
            wanted|=feasibility(rig,y,rate,alpha,group)
        result=rig.solve(y,rate,alpha)
        assert list(result['candidates'])==sorted(wanted)
        branches+=len(possible)
        sizes[len(wanted)]+=1
        if rig.margin(rate,alpha)<=0:
            witness_check(rig,rate,alpha)
            bad+=1
        else:
            assert len(wanted)<2
        if i%2==0:
            assert wanted
            pairs+=1
    assert min(sizes)>0 and bad>0
    return dict(grids=n,replies=sizes,admissible_paths=pairs,omission_subsets=branches,
                witnesses_checked_even_with_true_timestamps=bad)


def brute(total=11):
    """All schedules. Evaluate all paired burst choices, no successor profile."""
    values=tests=0
    for H in range(2,total+1):
        for m in range(min(H,7)):
            for e in (0,1,2):
                for b in (0,1,2):
                    for width in (1,4):
                        for B in (2,6,9):
                            best=None
                            for points in combinations(range(1,H),m):
                                ts=[u*5 for u in (0,*points,H)]
                                if min(y-x for x,y in zip(ts,ts[1:]))<1+2*e:
                                    continue
                                masks={frozenset()}
                                for x in ts[1:-1]:
                                    masks.add(frozenset(j for j,y in enumerate(ts[1:-1],1)
                                              if x<=y<=x+width+B+2*e))
                                unions={frozenset()}
                                for _ in range(2*b):
                                    unions={a|c for a in unions for c in masks}
                                worst=0
                                for u in unions:
                                    kept=[x for j,x in enumerate(ts) if j not in u]
                                    worst=max(worst,max(d-c for c,d in zip(kept,kept[1:]))+2*e)
                                best=min(worst,best) if best is not None else worst
                                values+=1
                            out=robust_grid(H,m,5,e,width,B,b,1)
                            assert out['gap_us']==best
                            tests+=1
    return dict(tried=values,minima=tests)


def budget():
    fixed=robust_grid(400,6,5000,0,22000,100000,min_us=25000)['grid']
    options={}
    table=io.StringIO(newline='')
    fields=csv.writer(table,lineterminator='\n')
    fields.writerow(['interior','jitter_us','d','times_ticks','best_gap_us','margin_rad',
                     'old6_gap_us','old6_margin_rad'])
    for m in (6,7):
        last=-1
        for e in range(0,30001,500):
            out=robust_grid(400,m,5000,e,22000,100000,min_us=25000)
            exact=Rig([x*5000 for x in out['grid']],e,22000,100000)
            before=Rig([x*5000 for x in fixed],e,22000,100000)
            margin=exact.margin(RATE,ALPHA)
            if margin>0:
                last=e
            fields.writerow([m,e,out['d'],' '.join(map(str,out['grid'])),out['gap_us'],
                             '%.10f'%margin,before.worst()['gap_us'],
                             '%.10f'%before.margin(RATE,ALPHA)])
        limit=last+500
        assert limit=={6:9000,7:26500}[m]
        for e in (limit-1,limit):
            ans=robust_grid(400,m,5000,e,22000,100000,min_us=25000)
            rig=Rig([x*5000 for x in ans['grid']],e,22000,100000)
            ans.update(jitter_us=e,margin=rig.margin(RATE,ALPHA))
            if e==limit:
                ans['counterexample']=witness_check(rig,RATE,ALPHA)
            else:
                assert ans['margin']>0
            options[f'{m}_{e}']=ans
        saved=options[f'{m}_{limit-1}']['grid']
        unadjusted=Rig([x*5000 for x in saved],limit,22000,100000)
        assert unadjusted.worst()['gap_us']=={6:1258000,7:1153000}[m]
        options[f'fixed{m}_{limit}']=dict(jitter_us=limit,grid=saved,**unadjusted.worst(),
                   margin=unadjusted.margin(RATE,ALPHA),counterexample=witness_check(unadjusted,RATE,ALPHA))
    for e in [1499,1500]:
        rig=Rig([x*5000 for x in fixed],e,22000,100000)
        case=dict(jitter_us=e,grid=fixed,**rig.worst(),margin=rig.margin(RATE,ALPHA))
        if e==1500:
            case['counterexample']=witness_check(rig,RATE,ALPHA)
        else:
            assert case['margin']>0
        options[f'fixed_{e}']=case
    body=table.getvalue().encode()
    return body,options


def main():
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise ValueError('Keep assertions. --write is for initial generation only.')
    data,record=budget()
    results=dict(schedules=brute(),clocks=cases(),examples=record,sha256=sha256(data).hexdigest())
    print(results['schedules'],results['clocks'],results['sha256'])
    for name,content in [('tolerances.csv',data),('audit.json',(json.dumps(results,indent=2)+'\n').encode())]:
        dest=ROOT/name
        if sys.argv[1:] and not dest.exists():
            dest.write_bytes(content)
        assert dest.read_bytes()==content


if __name__=='__main__':
    main()
