"""Complete B45.17 single-pair stream coverage without retiming or reading labels.

Complement the frozen 1,024 timing cases. Play a camera source using one
reusable frame buffer. Select the future frames only after the plan arrives.
"""
import argparse
import csv
from hashlib import sha256
import io
import importlib.util
import json
import numpy as np
from b4517_cloud import ROOT,BOUND,DP,MAIN,inputs

ONLINE='007eb5903ccec4745dcbaa8ac6f26c1f9ef6911d848c6dffe1805e8f2dc78604'
TIMED='cf906932dd540cc9e60a69c5025d8bda4157094bd16388480b530dd482d72f31'
LAWS=('F','D','FT','DT')
same=np.testing.assert_array_equal


def frozen(file,digest):
    b=(ROOT/file).read_bytes().replace(b'\r\n',b'\n')
    assert sha256(b).hexdigest()==digest,file
    return b


def stream_class():
    frozen('online.py',ONLINE)
    spec=importlib.util.spec_from_file_location('frozen_online',ROOT/'online.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Stream


def exclusions(keep):
    text=frozen('runtime.csv',TIMED).decode('utf8')
    rows=list(csv.DictReader(io.StringIO(text)))
    assert len(rows)==1024
    groups={20*i+int(np.flatnonzero(keep[20*i:20*i+20])[0]) for i in range(0,48,3)}
    expected={(j,law+f+rig+'L',w) for j in groups for law in LAWS
              for f in 'GTXH' for rig in 'CJ' for w in (0,1)}
    assert {(int(r['row']),r['condition'],int(r['world'])) for r in rows}==expected
    return groups


def decisions(law,ledger):
    col=ledger['clocks']['L'].index(MAIN)
    m=ledger['methods'].index(DP)
    out={}
    for f in 'GTXH':
        for rig in 'CJ':
            with np.load(ROOT/(law+f+rig+'L_potential.npz')) as p:
                out[f,rig]=dict(clock=p['choices'][:,col],margin=p['margins'][:,col-3],
                                address=p['address'],mask=p['mask'],exit=p['policies'][:,:,:,m])
    return out


def camera(raw,i,f,rig,world,t,buf):
    """The selected time index is the only frame read here."""
    if t<4:
        for j in range(2):
            field=('X' if j==raw['lens'][i] else 'T') if f=='H' else f
            buf[j]=raw['white'][i,'GTX'.index(field),t,j]
        return
    prefix='shift_' if rig=='J' else ''
    if t==4:
        buf[:]=raw[prefix+'color'][i,int(f!='G'),0]
        return
    buf.fill(0)
    pixels=raw[prefix+'pixels']
    index=raw[prefix+'index']
    offsets=raw[prefix+'offsets']
    for j in range(2):
        n=((2*i+world)*11+t)*2+j
        start,stop=offsets[n:n+2]
        buf[j].ravel()[index[start:stop]]=pixels[start:stop]


def play(stream,raw,axis,order,i,f,rig,world):
    # No table, response, label, group ID or desired clock passed into Stream.
    hom=raw['hom'][i].copy()
    obj=stream(hom)
    hom.fill(0)
    buf=np.empty((2,120,160),'u1')
    def push(t):
        seconds=axis[t]
        assert obj.expected_seconds==seconds
        camera(raw,i,f,rig,world,t,buf)
        response=obj.push(buf,raw['width'][i,t],raw['polarity'][i,t],seconds)
        buf.fill(255)
        assert obj.state_bytes==960
        return response
    for j in range(4):
        event=push(j)
        assert event is None
    plan=push(4)
    clock={'A':1,'B':2}[plan['clock']]
    slots=order[clock]
    same(axis[slots[5:8]],plan['supplement_seconds'])
    assert plan['exit_seconds']==axis[slots[8]]
    for t in slots[5:8]:
        event=push(t)
        assert event is None
    req=push(slots[8])
    assert obj.expected_seconds is None and 5<=req.index<=8
    assert req.seconds==axis[slots[req.index]]
    return clock,plan['margin'],req


def compare(output,table,row,world):
    clock,margin,req=output
    assert clock==table['clock'][row]
    pos=row,clock,world
    assert req.index==5+table['address'][pos]
    mask=int(table['mask'][pos])
    expected=[j for j in (0,1) if mask&(1<<j)]
    assert expected and list(req.candidates)==expected
    for bit in (0,1):
        reply=req.resolve(bit)
        assert reply==dict(forced_exit=int(table['exit'][pos][bit]),candidates=expected,
                           ambiguous=len(expected)>1)
        assert reply['forced_exit'] in expected
    gap=abs(float(margin)-float(table['margin'][row]))
    assert np.isfinite(gap)
    return gap


def read_shard(law,k):
    fields=['white','hom','polarity','width','seed','keep','lens']
    with np.load(ROOT/'bank'/f'{law}_{k:02d}.npz') as z:
        raw={name:z[name] for name in fields}
        for p in ('','shift_'):
            for name in ('index','pixels','color'):
                raw[p+name]=z[p+name]
            counts=z[p+'counts']
            assert counts.shape==(40,2,11,2)
            raw[p+'offsets']=np.r_[0,np.cumsum(counts,dtype=np.int64)]
            assert raw[p+'offsets'][-1]==len(raw[p+'index'])==len(raw[p+'pixels'])
    return raw


def check(law,first,stop):
    assert law in LAWS and 0<=first<stop<=24
    ledger=inputs()
    with np.load(ROOT/'design.npz') as g:
        ids,keep,axis,order=g['seed'],g['keep'],g['stamps'],g['select']
    same(order[:,:5],np.tile(np.arange(5),(3,1)))
    skip=exclusions(keep)
    program=stream_class()
    truth_free=decisions(law,ledger)
    count=released=omitted=outside=0
    max_gap=0.
    for k in range(first,stop):
        raw=read_shard(law,k)
        same(raw['seed'],ids[k*40:k*40+40])
        same(raw['keep'],keep[k*40:k*40+40])
        for i in range(40):
            row=k*40+i
            if row in skip:
                omitted+=16
                continue
            for (f,rig),ref in truth_free.items():
                for world in (0,1):
                    try:
                        output=play(program,raw,axis,order,i,f,rig,world)
                        gap=compare(output,ref,row,world)
                    except Exception:
                        print('B4517_STREAM_FAILURE',law,k,row,f,rig,world,flush=True)
                        raise
                    if gap>1.e-9:
                        if outside<5:
                            print('B4517_STREAM_GAP',law,k,row,f,rig,world,gap,flush=True)
                        outside+=1
                    max_gap=max(max_gap,gap)
                    count+=1
                    released+=int(keep[row])
        assert count+omitted==640*(k+1-first)
        print('B4517_STREAM_BLOCK',law,k,count,released,omitted,outside,max_gap,flush=True)
    if (first,stop)==(0,24):
        assert (count,released,omitted)==(15104,13568,256)
    digest=dict(law=law,first=first,stop=stop,program=ONLINE,timing=TIMED,bound=BOUND,
                packets=count,released=released,timed_elsewhere=omitted,
                pushes=count*9,replies=count*2,outside=outside,max_abs_margin_gap=max_gap)
    print('B4517_LIVE',json.dumps(digest,sort_keys=True),flush=True)
    assert outside==0,'Check the reported planning score differences'


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Keep assertions enabled')
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('law',choices=LAWS)
    cli.add_argument('--first',type=int,default=0)
    cli.add_argument('--stop',type=int,default=24)
    args=cli.parse_args()
    check(args.law,args.first,args.stop)
