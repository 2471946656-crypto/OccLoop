"""Independent finite checks for burst schedules and the one-dimensional lift decoder."""
from hashlib import sha256
from itertools import combinations
from math import pi
from random import Random
import io,csv,json,sys
from pathlib import Path
import b4516_schedule as subject

ROOT=Path(__file__).resolve().parent/'b45'/'bursts'


def all_gaps(t,d):
    # For every open span, minimize the number of groups of diameter < d
    # in a partition of the internal samples. No calls to successor-greedy logic.
    n=len(t)
    dp=[[0]*n for _ in t]
    gap=[0]*4
    for j in range(1,n):
        for i in range(j-1,-1,-1):
            if j>i+1:
                dp[i][j]=1+min(dp[i][a] for a in range(i+1,j) if t[j-1]-t[a]<d)
            for b in range((dp[i][j]+1)//2,4):
                gap[b]=max(gap[b],t[j]-t[i])
    return gap


def direct(t,d):
    # Simulate each pair of physical clock windows explicitly, including end overlaps.
    sets={frozenset(u for u in t[1:-1] if a<=u<a+d) for a in range(t[-1])}
    sets.add(frozenset())
    longest=0
    for a in sets:
        for b in sets:
            observed=sorted(set(t)-a-b)
            longest=max(longest,max(y-x for x,y in zip(observed,observed[1:])))
    return longest


def schedules():
    cases=short=long=slow=solved=outside=0
    histogram=[0]*4
    out=io.StringIO(newline='')
    writer=csv.writer(out,lineterminator='\n')
    writer.writerow(['ticks','internal','d','min_spacing','bursts','schedules','optimal_gap','closed','finite'])
    for H in range(2,19):
        for a in [1,2] if H<=14 else [1]:
            for m in range(H//a):
                q=(H//(m+1))
                limit=H if (H<=10 or (a==2 and H<=14)) else q
                for d in range(1,limit+1):
                    best=[H]*4
                    n=0
                    for points in combinations(range(1,H),m):
                        t=(0,*points,H)
                        if a>1 and any(y-x<a for x,y in zip(t,t[1:])):
                            continue
                        n+=1
                        values=all_gaps(t,d)
                        for j,g in enumerate(values):
                            best[j]=min(g,best[j])
                        if H<=10 and a==1:
                            assert values[1]==direct(t,d)
                            short+=1
                    if not n:
                        raise ValueError((H,m,a))
                    for b,want in enumerate(best):
                        analytic=finite=''
                        if (m+1)*d<=H:
                            analytic,t=subject.formula(H,m,d,b,a)
                            assert t[-1]==H and len(t)==m+2
                            assert all(y-x>=a for x,y in zip(t,t[1:]))
                            assert all_gaps(t,d)[b]==analytic==want
                            if a==1:
                                histogram[b]+=1
                                long+=n
                        if (H<=10 and m<=7 and b==1) or (H<=8 and b!=1) or (a==2 and b in [1,2]):
                            finite,t=subject.exact(H,m,d,b,a)
                            assert all_gaps(t,d)[b]==finite==want
                            assert t[-1]==H and len(t)==m+2
                            assert all(y-x>=a for x,y in zip(t,t[1:]))
                            solved+=1
                            if not analytic:
                                outside+=1
                        writer.writerow([H,m,d,a,b,n,want,analytic,finite])
                        cases+=1
                    slow+=n
    assert histogram==[473]*4 and long==1617476
    return out.getvalue().encode(),dict(rows=cases,enumerations=slow,explicit_window_pairs=short,
           closed_by_bursts=histogram,closed_comparisons=long,solver=solved,dense=outside)


def solve(t,y,step,rate,alpha,d,windows):
    """Every small lift, every affected subset. A Lipschitz extension exists
    iff every lower endpoint is <= every upper endpoint plus their distance bound.
    """
    target=set()
    for ignore in windows:
        active=[(u,v) for u,v in zip(t,y) if u not in ignore]
        def search(path):
            if len(path)==len(active):
                target.add(path[-1][2]%2)
                return
            time,angle=active[len(path)]
            k=0
            radius=rate*step*time+2*alpha
            while k*pi<=abs(angle-y[0])+radius:
                k+=1
            for j in range(1-k,k):
                z=angle+j*pi
                if all(abs(z-w)<=rate*step*(time-s)+2*alpha+1.e-10 for s,w,_ in path):
                    search(path+[(time,z,j)])
        search([(0,y[0],0)])
    return sorted(target)


def lifts():
    rng=Random(451602)
    classes=[0]*3
    for i in range(2400):
        H=rng.randint(5,14)
        m=rng.randrange(1,min(7,H))
        t=(0,*sorted(rng.sample(range(1,H),m)),H)
        d=rng.randint(1,4)
        b=rng.choice([0,1,1,1,2])
        rate=rng.uniform(.1,2.)
        step=rng.uniform(.05,.35)
        alpha=rng.uniform(0.,.6)
        y=[rng.uniform(-pi,pi) for _ in t]
        if i%2==0:
            u=rng.uniform(-pi,pi)
            v=rng.uniform(-rate,rate)
            y=[(u+v*step*s+rng.uniform(-alpha,alpha)+pi/2)%pi-pi/2 for s in t]
        windows={frozenset()}
        for _ in range(b):
            windows|={w|frozenset(s for s in t[1:-1] if start<=s<start+d)
                      for start in range(1,H) for w in windows}
        wanted=solve(t,y,step,rate,alpha,d,windows)
        result=subject.recover(t,y,d,b,step,rate,alpha)
        assert wanted==list(result['candidates'])
        classes[len(wanted)]+=1
    assert min(classes)>0
    return classes


def demos():
    examples={}
    for name,t in [('A',(0,75,150,250,400)),('B',(0,150,250,325,400)),
                   ('center3',subject.formula(400,3,25)[1]),
                   ('even6',tuple(round(i*400/7) for i in range(8))),
                   ('short6',subject.formula(400,6,5)[1]),
                   ('spread6',subject.formula(400,6,25)[1]),
                   ('spread7',subject.formula(400,7,25)[1])]:
        info=subject.worst(t,25)
        assert direct(t,25)==info['gap']
        assert all_gaps(t,25)[1]==info['gap']
        v=subject.margin(t,25,1,.005,1.7,.12)
        doc=dict(ticks=t,times=[x/200 for x in t],**info,margin=v)
        if v<0:
            witness=subject.counterexample(t,25,1,.005,1.7,.12)
            for branch,abnormal,end in [('first','left_windows',0),('second','right_windows',1)]:
                x=witness[branch]
                assert max(abs(y-z)/(b-a) for a,b,y,z in zip(t,t[1:],x,x[1:]))<=1.70/200+1.e-12
                assert len(witness[abnormal])<=1
                for j,(r,s) in enumerate(zip(x,witness['axis'])):
                    if j in (0,len(t)-1) or not any(u<=t[j]<u+25 for u in witness[abnormal]):
                        assert abs((r-s+pi/2)%pi-pi/2)<=.12+1.e-12
                assert round((x[-1]-witness['axis'][-1])/pi)%2==end
            assert subject.recover(t,witness['axis'],25,1,.005,1.7,.12)['status']=='ambiguous'
            doc['counterexample']=witness
        examples[name]=doc
    assert examples['spread6']['gap']==150
    assert examples['short6']['gap']==400
    assert examples['even6']['gap']==172
    grid=[]
    for d in [5,25,45,59,65]:
        for m in range(8):
            g,x=subject.exact(400,m,d,1,5)
            cf=subject.formula(400,m,d,1,5)[0] if (m+1)*d<=400 else None
            assert cf is None or cf==g
            assert all_gaps(x,d)[1]==direct(x,d)==g
            grid.append(dict(d=d,m=m,closed=cf,best=g,ticks=x,margin=pi/2-g*.005*1.70-.24))
    return dict(examples=examples,sizing=grid)


def main():
    if not __debug__ or sys.argv[1:] not in [[],['--write']]:
        raise ValueError('Keep assertions and use --write only for first generation')
    data,totals=schedules()
    cases=demos()
    cases.update(tested=totals,decoder_cases=lifts(),table_sha256=sha256(data).hexdigest())
    print(totals,cases['decoder_cases'],cases['table_sha256'])
    for name,content in [('grid.csv',data),('evidence.json',(json.dumps(cases,indent=2)+'\n').encode())]:
        path=ROOT/name
        if sys.argv[1:] and not path.exists():
            path.write_bytes(content)
        assert path.read_bytes()==content


if __name__=='__main__':
    main()
