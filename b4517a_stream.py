"""Counterfactual playback through the unmodified B45.17 online API.

Check all G decisions without consulting identities. Fork one already measured
five-pair history into ten independent continuations. Streaming instances are
given only their own frames and commands, never the physical reversal flags.
"""
from copy import deepcopy
from collections import Counter
import argparse
import json
import numpy as np
from b4517_livecheck import stream_class,ONLINE
from b4517a_core import AXIS,ORDER,CODES,LAWS,SIZE,BLOCKS,bound,path,same


def inputs(raw):
    names=['hom','width','polarity','white','entry','pixels','index']
    d={k:raw[k] for k in names}
    offsets=np.zeros(raw['counts'].size+1,dtype='i8')
    np.cumsum(raw['counts'],out=offsets[1:])
    assert offsets[-1]==len(d['pixels'])==len(d['index'])
    d['offsets']=np.stack((offsets[:-1],offsets[1:]),axis=-1).reshape(*raw['counts'].shape,2)
    return d


def check(d,i,rig,program,expected,col,stats):
    calibration=d['hom'][i].copy()
    history=program(calibration)
    calibration.fill(0.)
    buffer=np.empty((2,120,160),'u1')

    def send(stream,t):
        assert stream.expected_seconds==AXIS[t]
        result=stream.push(buffer,d['width'][i,t],d['polarity'][i,t],AXIS[t])
        buffer.fill(255)
        assert stream.state_bytes==960
        stats['pushes']+=1
        return result

    for p in range(4):
        buffer[:]=d['white'][i,p]
        result=send(history,p)
        assert result is None
    buffer[:]=d['entry'][i,rig]
    plan=send(history,4)
    clock={'A':1,'B':2}[plan['clock']]
    slots=ORDER[clock]
    same(plan['supplement_seconds'],AXIS[slots[5:8]])
    assert plan['exit_seconds']==AXIS[slots[8]]
    assert clock==expected['clock'][i,rig]
    diff=abs(float(expected['margin'][i,rig])-plan['margin'])
    assert diff<=1.e-9,(i,rig,diff)
    stats['max_abs_margin_gap']=max(diff,stats['max_abs_margin_gap'])
    stats['histories']+=1
    for world in (0,1):
        for fault in range(5):
            stream=deepcopy(history)
            for k,t in enumerate(slots[5:],1):
                buffer.fill(0)
                for cam in (0,1):
                    left,right=d['offsets'][i,rig,int(fault==k),world,t-5,cam]
                    buffer[cam].ravel()[d['index'][left:right]]=d['pixels'][left:right]
                req=send(stream,t)
                if k<4:
                    assert req is None
            assert stream.expected_seconds is None
            at=i,rig,fault,world
            assert req.index==5+expected['address'][at] and req.seconds==AXIS[slots[req.index]]
            valid=[j for j in (0,1) if int(expected['mask'][at])&(1<<j)]
            assert valid and list(req.candidates)==valid
            for b in (0,1):
                record=req.resolve(b)
                reply=int(expected['policies'][at][col,b])
                assert reply in valid and record==dict(forced_exit=reply,candidates=valid,ambiguous=len(valid)>1)
                stats['answers']+=1
            stats['packets']+=1
            stats['query_on_reversal']+=int(req.index-4==fault)
    assert history.expected_seconds==AXIS[slots[5]]


def main(law,lock,first,stop):
    assert 0<=first<stop<=BLOCKS
    key,cfg,grid=bound()
    assert key==lock
    col=cfg['policies'].index(CODES['G'])
    program=stream_class()
    stats=Counter()
    for k in range(first,stop):
        with np.load(path(law,k)) as raw:
            same(raw['seed'],grid['seed'][k*SIZE:k*SIZE+SIZE])
            d=inputs(raw)
        with np.load(path(law,k,True)) as out:
            expected={name:out[name] for name in ('clock','margin','address','mask','policies')}
        for i in range(SIZE):
            for rig in range(2):
                try:
                    check(d,i,rig,program,expected,col,stats)
                except Exception:
                    print('B4517A_STREAM_ERROR',law,k,i,rig,flush=True)
                    raise
        print('B4517A_STREAM_BLOCK',law,k,stats['packets'],flush=True)
    n=(stop-first)*SIZE
    for name,m in [('histories',2),('packets',20),('answers',40),('pushes',90)]:
        assert stats[name]==n*m
    print('B4517A_STREAM',json.dumps(dict(law=law,first=first,stop=stop,program=ONLINE,**stats),
                                          sort_keys=True),flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('law',choices=LAWS)
    cli.add_argument('--lock',required=True)
    cli.add_argument('--first',type=int,default=0)
    cli.add_argument('--stop',type=int,default=BLOCKS)
    args=cli.parse_args()
    main(args.law,args.lock,args.first,args.stop)
