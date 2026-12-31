"""B45.17 paired CPU benchmark on already frozen observations, without any labels.

measure prints the numeric microsecond readings in indexed chunks to the
job log. verify reads the released timings and checks all their metadata.
"""
import argparse
from hashlib import sha256
import csv,io,json,sys
from time import perf_counter_ns
import importlib.util
import numpy as np
from b4517_cloud import ROOT,BOUND,inputs,sha,MAIN,DP

LAWS=['F','D','FT','DT']
DURATIONS=['batch_plan_us','batch_query_us','stream_init_history_us','stream_plan_us','stream_tail_us']
same=np.testing.assert_array_equal


def module(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/(name+'.py'))
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


batch=module('recover')
live=module('online')


def history(raw,i,f):
    if f!='H':
        return raw['white'][i,'GTX'.index(f)]
    h=raw['white'][i,1].copy()
    j=raw['lens'][i]
    h[:,j]=raw['white'][i,2,:,j]
    return h


def pack(raw,i,f,s,world,choice):
    command=batch.NEXT[choice]
    offset='' if s=='C' else 'shift_'
    gray=np.zeros((9,2,19200),'u1')
    gray[:4]=history(raw,i,f).reshape(4,2,-1)
    gray[4]=raw[offset+'color'][i,int(f!='G'),0].reshape(2,-1)
    lengths=raw[offset+'counts']
    cursor=int(lengths[:i].sum()+lengths[i,:world].sum())
    for k,t in enumerate(command[5:],5):
        start=cursor+int(lengths[i,world,:t].sum())
        for c in range(2):
            stop=start+int(lengths[i,world,t,c])
            gray[k,c,raw[offset+'index'][start:stop]]=raw[offset+'pixels'][start:stop]
            start=stop
    return dict(hom=raw['hom'][i],gray=gray.reshape(9,2,120,160),
                width=raw['width'][i,command],polarity=raw['polarity'][i,command],
                times=batch.AXIS[command])


def cases(ledger,images=False):
    with np.load(ROOT/'design.npz') as f:
        mask,ids=f['keep'],f['seed']
        same(f['select'],batch.NEXT)
        same(f['select'],live.NEXT)
    pos=ledger['clocks']['L'].index(MAIN)
    dp=ledger['methods'].index(DP)
    records={}
    for key in ledger['conditions']:
        if key.endswith('L'):
            with np.load(ROOT/(key+'_potential.npz')) as f:
                records[key]=(f['choices'][:,pos],f['address'],f['mask'],f['policies'][:,:,:,dp])
    idx=0
    for b in range(0,48,3):
        row=b*20+int(np.flatnonzero(mask[b*20:b*20+20])[0])
        shard,i=divmod(row,40)
        assert mask[row]
        for j,law in enumerate(LAWS):
            raw=None
            if images:
                with np.load(ROOT/'bank'/f'{law}_{shard:02d}.npz') as f:
                    raw=dict(f)
                assert raw['seed'][i]==ids[row] and raw['keep'][i]
            for m,field in enumerate('GTXH'):
                for q,state in enumerate('CJ'):
                    key=law+field+state+'L'
                    clocks,address,options,replies=records[key]
                    t=int(clocks[row])
                    assert t in [1,2]
                    for k in range(2):
                        world=(b+j+m+q+k)%2
                        r=row,t,world
                        record=dict(case=idx,block=b,row=row,condition=key,world=world,
                                    first='stream' if idx%2 else 'batch',clock='NAB'[t],
                                    query=int(address[r])+5,mask=int(options[r]),
                                    reply0=int(replies[r][0]),reply1=int(replies[r][1]))
                        x=pack(raw,i,field,state,world,t) if images else None
                        yield record,x
                        idx+=1
    assert idx==1024


def protect(data):
    for v in data.values():
        v.setflags(write=False)


def elapsed(data,index,expected=None):
    protect(data)
    prefix={k:v if k=='hom' else v[:5] for k,v in data.items()}
    pairs=list(zip(data['gray'],data['width'],data['polarity'],data['times'],strict=True))
    def both_at_once():
        a=perf_counter_ns()
        plan=batch.schedule(**prefix)
        b=perf_counter_ns()
        req=batch.query(**data)
        reply=req.resolve(0)
        c=perf_counter_ns()
        return plan,req,reply,[b-a,c-b]
    def incremental():
        a=perf_counter_ns()
        obj=live.Stream(data['hom'])
        for t in range(4):
            obj.push(*pairs[t])
        b=perf_counter_ns()
        plan=obj.push(*pairs[4])
        c=perf_counter_ns()
        for t in range(5,9):
            req=obj.push(*pairs[t])
        reply=req.resolve(0)
        d=perf_counter_ns()
        assert obj.expected_seconds is None and obj.state_bytes==960
        return plan,req,reply,[b-a,c-b,d-c]
    if index%2:
        s=incremental()
        v=both_at_once()
    else:
        v=both_at_once()
        s=incremental()
    assert v[0]['clock']==s[0]['clock']
    assert v[0]['supplement_seconds']==s[0]['supplement_seconds']
    assert v[1].index==s[1].index and v[1].seconds==s[1].seconds
    assert v[2]==s[2] and v[1].resolve(1)==s[1].resolve(1)
    if expected is not None:
        assert expected['clock']==s[0]['clock'] and expected['query']==s[1].index
        assert expected['mask']==sum(1<<k for k in s[1].candidates)
        for i in [0,1]:
            assert s[1].resolve(i)['forced_exit']==expected['reply'+str(i)]
    return [(t+500)//1000 for t in v[-1]+s[-1]],abs(v[0]['margin']-s[0]['margin'])


def measurements(ledger):
    with np.load(ROOT/'example.npz') as f:
        example=dict(f)
    for i in range(5):
        elapsed(example,i)
    rows=[]
    gap=0.
    for info,x in cases(ledger,True):
        t,err=elapsed(x,info['case'],info)
        rows.append(t)
        gap=max(gap,err)
        if len(rows)%32==0:
            print('B4517_US',len(rows)//32-1,encode(rows[-32:]),flush=True)
    assert np.isfinite(gap)
    print('B4517_DISCRETE',len(rows),2*len(rows),gap)
    return rows


def encode(rows):
    return ';'.join(','.join(map(str,t)) for t in rows)


def csvdata(ledger,rows):
    buf=io.StringIO()
    for j,((meta,_),t) in enumerate(zip(cases(ledger),rows,strict=True)):
        if not j:
            writer=csv.DictWriter(buf,[*meta,*DURATIONS],lineterminator='\n')
            writer.writeheader()
        writer.writerow(dict(**meta,**dict(zip(DURATIONS,t,strict=True))))
    return buf.getvalue().encode()


def summary(ledger,rows):
    x=np.array(rows)
    assert x.shape==(1024,5) and x.dtype.kind in 'iu' and (x>0).all()
    b,q,h,s,r=x.T
    out={}
    for name,v in [('batch_plan',b),('batch_query',q),('stream_init_history',h),
                   ('stream_plan',s),('stream_tail',r),('batch_total',b+q),('stream_total',h+s+r)]:
        out[name]=[float(n) for n in np.percentile(v/1000,[50,95,100])]
    digest=sha256(csvdata(ledger,rows)).hexdigest()
    return dict(count=len(x),units='ms',percentiles=[50,95,100],times=out,
                earlier_plan_count=int((s<b).sum()),lower_total_count=int((h+s+r<b+q).sum()),
                faster_plan=all(a<b for a,b in zip(out['stream_plan'][:2],out['batch_plan'][:2])),
                sha256=digest,version=np.__version__,bound=BOUND)


def main():
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['measure','verify','assemble'])
    args=parser.parse_args()
    ledger=inputs()
    path=ROOT/'runtime.csv'
    if args.mode=='measure':
        rows=measurements(ledger)
    elif args.mode=='assemble':
        # Input format is 32 numbered lines copied from B4517_US in a completed run.
        if path.exists():
            raise FileExistsError('Keep the original timing sample')
        lines=sys.stdin.read().strip().splitlines()
        assert len(lines)==32
        rows=[]
        for i,line in enumerate(lines):
            idx,chunk=line.split(' ')
            assert int(idx)==i
            vals=[[int(s) for s in row.split(',')] for row in chunk.split(';')]
            assert len(vals)==32 and encode(vals)==chunk
            rows.extend(vals)
        summary(ledger,rows)
        with path.open('xb') as f:
            f.write(csvdata(ledger,rows))
    else:
        with path.open(encoding='utf-8',newline='') as f:
            rows=[[int(r[k]) for k in DURATIONS] for r in csv.DictReader(f)]
        assert path.read_bytes().replace(b'\r\n',b'\n')==csvdata(ledger,rows)
    print('B4517_BENCHMARK',json.dumps(summary(ledger,rows),sort_keys=True))


if __name__=='__main__':
    main()
