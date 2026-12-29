"""Post-score descriptor only. Cross stored components, never change a model or its threshold."""
from pathlib import Path
import csv,io,json
from itertools import permutations
from hashlib import sha256
import numpy as np
import b4515k_calcheck as cal

ROOT=Path(__file__).resolve().parent/'b45'/'registration'
SCORE='5e6b6828c8b50363292a2f268fee71a247f55ee1305e0daf7318fde0d845a88c'
BOUND='a4245efa39af7b8a7b14f54158ef447d14c86c2e67f3ca0d462220c53695ae3f'
RULES=['one_guard_dp','one_pair','one_blind']
FACTORS=['offset','normalization','decoder']
BITS=[1,2,4]
same=np.testing.assert_array_equal


def load(p,want):
    assert sha256(p.read_bytes()).hexdigest()==want
    if p.suffix=='.json':
        return json.loads(p.read_bytes())
    return np.load(p,allow_pickle=False)


def margins(z,theta,fit):
    """Read current measurements from z and the scalar offset from a second prefix."""
    b=z['b']
    g=np.sign(np.where(b==0,1.,b))/np.maximum(abs(b),.4)
    scale=g/z['lag'][:,4]
    x=np.column_stack([z['diff'][:,4],theta])*scale[:,None]
    return cal.density(x,scale,fit)[0]


def cube(law,pair,report,lock,fit):
    rows=[]
    indices=[report['methods'].index(m) for m in RULES]
    mix=report['controllers'].index('mix')
    for state in pair:
        k=law+state
        a,b=(k+tail+'.npz' for tail in ('_potential','_labels'))
        with load(ROOT/a,lock['sha256'][a]) as p,load(ROOT/b,report['labels'][b]) as y:
            d={name:p[name] for name in ('b','lag','offset','diff')}
            d['selected']=p['choices'][:,mix]
            d['margin']=p['margins'][:,mix-3]
            d['truth']=y['truth']
            d['error']=(p['policies'][:,:,:,indices,0]!=d['truth'][...,None]).sum(2)
            rows.append(d)
    first,second=rows
    same(first['truth'],second['truth'])
    same(first['lag'],second['lag'])
    same(first['diff'][:,4],second['diff'][:,4])
    changes=np.zeros((8,len(first['b']),3),dtype=int)
    selected=np.zeros((4,len(first['b'])),dtype=int)
    for j in range(4):
        offset=rows[j&1]['offset'][:,-1]
        trend=rows[(j>>1)&1]
        log=margins(trend,offset,fit)
        use=np.where(log<0,1,2)
        selected[j]=use
        if j in (0,3):
            same(use,trend['selected'])
            cal.close(trend['margin'],log,1.e-8)
        for i in (0,1):
            changes[j+4*i]=rows[i]['error'][np.arange(len(use)),use]
    return changes,selected


def factors(cost):
    """Use each factor's edge difference over the six permutations and compare subset weights."""
    parts=[[] for _ in BITS]
    for perm in permutations(range(3)):
        before=0
        for j in perm:
            after=before|BITS[j]
            parts[j].append(cost[after]-cost[before])
            before=after
    out=np.array(parts)
    for j,bit in enumerate(BITS):
        weighted=sum((2 if row.bit_count()!=1 else 1)*(cost[row|bit]-cost[row])
                     for row in range(8) if not row&bit)
        same(out[j].sum(0),weighted)
    same(out.sum((0,1)),6*(cost[-1]-cost[0]))
    return out


def save(k,rows):
    assert all(len(x)==len(rows[0]) for x in rows)
    s=io.StringIO(newline='')
    csv.writer(s,lineterminator='\n').writerows(rows)
    path=ROOT/(k+'.csv')
    if not path.exists():
        path.write_bytes(s.getvalue().encode())
    assert path.read_bytes()==s.getvalue().encode()


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    report=load(ROOT/'results.json',SCORE)
    lock=load(ROOT/'bound.json',BOUND)
    assert report['bound']==BOUND
    fit=cal.model()
    with load(ROOT/'design.npz',lock['sha256']['design.npz']) as f:
        parts={'all':np.ones(800,bool),'release':f['keep']}
    cols=['split','optic','comparison','method','groups','identities']
    attribution=[cols+['initial_errors','final_errors','delta_errors','factor','allocated_errors',
                       'min_in_order','max_in_order']]
    corners=[cols+['offset_from','normalization_from','decoder_from','time_changes_from_start','wrong']]
    for optic,laws in [('FD',['F','D']),('T',['FT','DT'])]:
        for pair in ('CR','JS'):
            values=[cube(law,pair,report,lock,fit) for law in laws]
            error=sum(x for x,y in values)
            count=sum((y!=y[0]).astype(int) for x,y in values)
            for split,take in parts.items():
                n=int(take.sum())
                cost=error[:,take].sum(1)
                freq=count[:,take].sum(1)
                detail=factors(cost)
                for k,method in enumerate(RULES):
                    head=[split,optic,pair,method,n,4*n]
                    a=report['controllers'].index('mix')
                    b=report['methods'].index(method)
                    for i,s in [(0,pair[0]),(7,pair[1])]:
                        check=sum(report['conditions'][law+s][split]['errors'][a][b][0] for law in laws)
                        assert check==cost[i,k]
                    for j in range(8):
                        sides=[pair[int(bool(j&bit))] for bit in BITS]
                        corners.append([*head,*sides,freq[j%4],cost[j,k]])
                    for j,tag in enumerate(FACTORS):
                        line=detail[j,:,k]
                        attribution.append([*head,cost[0,k],cost[7,k],cost[7,k]-cost[0,k],
                                            tag,line.mean(),line.min(),line.max()])
                    if split=='release' and not k:
                        print(optic,pair,cost[:,k].tolist(),freq.tolist(),detail[:,:,k].mean(1).tolist())
    save('attribution',attribution)
    save('corners',corners)


if __name__=='__main__':
    main()
