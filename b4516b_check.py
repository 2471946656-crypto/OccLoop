"""Independent point-pair and subset checks for minimum exposure contamination duration."""
from hashlib import sha256
from itertools import combinations
from math import pi,ceil,floor
from pathlib import Path
from random import Random
import json,sys
from b4516b_duration import Duration,on_records
from b4516a_clock import Rig

ROOT=Path(__file__).resolve().parent/'b45'/'duration'


def sufficient(y,indices,lo,hi,omega,alpha):
    # A path through fixed lifts exists iff all pairs satisfy lower bounds on the time difference.
    # Accumulate the earliest admissible times for the lifted *centers* and prior constraints.
    result=set()
    def search(points):
        if len(points)==len(indices):
            result.add(points[-1][2]%2)
            return
        i=indices[len(points)]
        u=omega*(hi[i]-lo[0])+2*alpha
        a=ceil((y[0]-u-y[i])/pi-1.e-10)
        b=floor((y[0]+u-y[i])/pi+1.e-10)
        for k in range(a,b+1):
            x=y[i]+k*pi
            if omega:
                t=max([lo[i]]+[s+max(0,abs(x-z)-2*alpha)/omega for z,s,r in points])
            else:
                if any(abs(x-z)>2*alpha+1.e-10 for z,s,r in points):
                    continue
                t=lo[i]
            if t<=hi[i]+1.e-10:
                search(points+[(x,t,k)])
    search([(y[0],lo[0],0)])
    return result


def brute(x,e,w,omega,alpha,axis):
    start=[(p-q)/1.e6 for p,q in zip(x,e)]
    stop=[(p+q)/1.e6 for p,q in zip(x,e)]
    bounds=[None,None]
    volume=0
    masks=[]
    for k in range(len(x)-1):
        for omitted in combinations(range(1,len(x)-1),k):
            keep=[i for i in range(len(x)) if i not in omitted]
            bits=sufficient(axis,keep,start,stop,omega,alpha)
            # Seek a doubled-integer earliest duration touching each requested interval.
            # Independent reference: binary search the intersection of feasible starts.
            left=-1
            right=2*x[-1]
            while right-left>1:
                m=(left+right)//2
                earliest=max([2*(x[j]-e[j])-w[j]-m for j in omitted] or [0])
                latest=min([2*(x[j]+e[j])+w[j] for j in omitted] or [0])
                if earliest<=latest:
                    right=m
                else:
                    left=m
            masks.append((set(omitted),right))
            for bit in bits:
                if bounds[bit] is None or bounds[bit]>right:
                    bounds[bit]=right
            volume+=1
    global_bound=None
    for u,du in masks:
        for v,dv in masks:
            entire=sorted(set(range(len(x)))-u-v)
            longest=max(stop[j]-start[i] for i,j in zip(entire,entire[1:]))
            if longest*omega+2*alpha>=pi/2:
                if global_bound is None or max(du,dv)<global_bound:
                    global_bound=max(du,dv)
    return tuple(bounds),volume,global_bound


def trial():
    rng=Random(4516206)
    cases=0
    subsets=0
    odd=0
    finite=[0,0,0]
    for i in range(2400):
        n=rng.randint(2,8)
        e=[rng.randint(0,30001) for _ in range(n)]
        x=[0]
        for j in range(1,n):
            x.append(x[-1]+e[j-1]+e[j]+rng.randint(1,640000))
        w=[rng.randint(0,360000) for _ in x]
        alpha=rng.uniform(.015,.65) if i%11 else 0.
        omega=rng.uniform(.05,3.) if i%17 else 0.
        angles=[rng.uniform(-pi,pi) for _ in x]
        if i%2==0:
            u=rng.uniform(-pi,pi)
            v=rng.uniform(-omega,omega)
            angles=[(u+v*s*1.e-6+rng.uniform(-alpha,alpha)+pi/2)%pi-pi/2 for s in x]
            j=rng.randrange(n-1)
            if j:
                angles[j]=rng.uniform(-pi,pi)
        ref,count,pressure=brute(x,e,w,omega,alpha,angles)
        test=Duration(x,e,w,omega,alpha)
        res=test.infer(angles)
        assert ref==res['required2']
        check=test.worst()
        assert pressure==(None if check is None else check['required2'])
        critical={0,rng.randint(0,200001)}
        for bit,d in enumerate(ref):
            if d is None:
                assert res['witnesses'][bit] is None
                continue
            z=res['witnesses'][bit]
            assert z['finish2']-z['start2']==d and z['lift']%2==bit
            for j in z['removed']:
                assert z['finish2']>=2*(x[j]-e[j])-w[j]
                assert z['start2']<=2*(x[j]+e[j])+w[j]
            odd+=d%2
            critical.update({max(0,(d-1)//2),(d+1)//2})
        for B in critical:
            mask=on_records(ref,B)
            actual=Rig(x,e,w,B).solve(angles,omega,alpha)
            assert mask==sum(1<<j for j in actual['candidates'])
            cases+=1
        subsets+=count
        finite[sum(v is not None for v in ref)]+=1
    assert min(finite)>0 and odd>0
    return dict(cases=2400,subsets=subsets,critical_lengths=cases,odd_half_units=odd,finite_by_count=finite)


def schedules():
    grid={'even6':[0,57,114,171,229,286,343,400],
          'spread6':[0,100,125,150,250,275,300,400],
          'reserve6':[0,96,124,152,248,276,304,400]}
    rows={}
    for plan,t in grid.items():
        times=[5000*z for z in t]
        for e in (0,1500,8000,8999,9000,10000):
            model=Duration(times,e,22000,1.7,.12)
            k=model.worst()
            u=k['required2']
            assert u%2==0
            r=Rig(times,e,22000,u//2)
            assert r.worst()['gap_us']*1.7e-6+.24>=pi/2
            if u:
                short=Rig(times,e,22000,u//2-1)
                assert short.worst()['gap_us']*1.7e-6+.24<pi/2
            rows[plan+'_'+str(e)]=dict(jitter_us=e,**k)
    assert [rows[q+'_8000']['required2']//2 for q in grid]==[0,87000,102000]
    return rows


def main():
    if not __debug__ or sys.argv[1:] not in [[],['--write']]:
        raise ValueError('Keep assertions. Use --write only for initial generation')
    report=dict(schedules=schedules(),random=trial())
    data=(json.dumps(report,indent=2)+'\n').encode()
    dest=ROOT/'audit.json'
    if sys.argv[1:] and not dest.exists():
        dest.write_bytes(data)
    assert dest.read_bytes()==data
    print(report['random'],sha256(data).hexdigest())


if __name__=='__main__':
    main()
