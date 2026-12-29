"""Build one standalone inference file. No imports from the training environment."""
import ast,json,sys
from pathlib import Path
from hashlib import sha256
import numpy as np

BASE=Path(__file__).resolve().parent
ROOT=BASE/'b45'/'bursts'
TRIAL=ROOT/'trial'
BOUND='01221876fac4eaacf969add5c9f3892067c0b66fd76131e7c7aefc60910c8ebe'
HEADER="\"\"\"OccLoop B45.16: a nine-pair fixed-budget check of two unmarked planar discs.\n\nOnly for the documented simulation. The physical priors must be independently\nestablished. A forced choice has no authority to merge two possible identities.\nRaw observations are processed locally. Nothing actuates a camera or robot.\nBuilt by b4516_export.py using the project's previously frozen direction meter.\n\"\"\"\nimport argparse\nimport json\nfrom itertools import combinations\nimport numpy as np\n\nW=160\nMOMENTS=('linear','root','square','trim','clip','half','soft','strong')\nMEAN_LAG=.375\nALPHA=.12\nD=25\nOMEGA=1.7\nTIME=.005\nPENALTY=1.e12\nCOST=['geometry_dp','median_dp','meter_dp','one_dp','interval_dp','majority']"
API="def inspect_frames(gray,hom,width,polarity,ticks,sensor,reported_flip=None):\n    \"\"\"Evaluate one nine-pair packet. No true labels, group identifiers or fault data.\"\"\"\n    x=np.asarray(gray)\n    h=np.asarray(hom,dtype=float)\n    ua=np.asarray(width,dtype=float)\n    commands=np.asarray(polarity)\n    t=np.asarray(ticks)\n    if x.shape!=(9,2,120,160) or x.dtype!=np.uint8:\n        raise ValueError('Expected nine pairs of 120 by 160 uint8 images')\n    if h.shape!=(2,3,3) or not np.isfinite(h).all() or (abs(np.linalg.det(h))<1.e-10).any():\n        raise ValueError('Two nonsingular V003 maps required')\n    if ua.shape!=(9,) or not ((ua>=.020)&(ua<=.022)).all():\n        raise ValueError('Exposure times must be 20 through 22 milliseconds in seconds')\n    if commands.shape!=(9,) or not np.isin(commands,[-1,1]).all():\n        raise ValueError('Provide nine signs in chronological order')\n    if t.shape!=(9,) or t.dtype.kind not in 'iu':\n        raise ValueError('Use integer 5 ms ticks')\n    active=[k for k,y in PLANS.items() if list(t)==y]\n    if len(active)!=1:\n        raise ValueError('Unknown schedule')\n    if np.asarray(sensor).shape==() and np.asarray(sensor).dtype.kind in 'ui' and int(sensor) in (0,1):\n        sensor='U' if int(sensor)==0 else 'W'\n    if np.asarray(sensor).shape!=() or str(sensor) not in ('U','W'):\n        raise ValueError('Expected U (uniform) or W (opposite signed ramps)')\n    if reported_flip is not None and (not isinstance(reported_flip,Integral)\n                                      or isinstance(reported_flip,bool) or reported_flip not in (0,1)):\n        raise ValueError('A response bit 0 or 1 is required')\n    name=active[0]\n    flat=x.reshape(18,-1)\n    row,col=np.nonzero(flat)\n    count=np.bincount(row,minlength=18)\n    if (count==0).any():\n        raise ValueError('Empty view. This experiment handles spurious pairs, not missing images')\n    obs=measure(count.reshape(1,9,2),col,flat[row,col],h[None])\n    obs.update(width=ua[None],polarity=commands[None])\n    speed=readings(obs,MODEL)\n    out=decode(obs['center'],speed,name,str(sensor)=='W')\n    origin=PLANS[name].index(0)\n    actual=PLANS[name][origin:]\n    main=recover(actual,out['axis'][0,origin:],D,1,TIME,OMEGA,ALPHA)\n    identity=main['candidates']\n    if sum(1<<j for j in identity)!=out['feasible'][0]:\n        raise ArithmeticError('Interval check disagreement')\n    slot=int(out['query'][0])\n    value=dict(plan=name,query_index=slot,query_seconds=int(t[slot])*TIME,status=main['status'],\n               candidates=list(identity),conditionally_unique=len(identity)==1,\n               margin_radians=margin(actual,D,1,TIME,OMEGA,ALPHA),\n               assumed_axis_bound_radians=ALPHA,assumed_burst_ms=100)\n    if reported_flip is not None:\n        value['reported_flip']=int(reported_flip)\n        value['forced_diagnostic']=int(out['answer'][0,COST.index('interval_dp'),reported_flip])\n        value['forced_agrees_with_set']=value['forced_diagnostic'] in identity\n    return value\n\n\ndef main():\n    if not __debug__:\n        raise RuntimeError('Keep assertions on')\n    parser=argparse.ArgumentParser(description='Inspect one OccLoop simulated packet')\n    parser.add_argument('input')\n    parser.add_argument('--reported-flip',type=int,choices=[0,1])\n    args=parser.parse_args()\n    with np.load(args.input,allow_pickle=False) as f:\n        result=inspect_frames(**dict(f),reported_flip=args.reported_flip)\n    print(json.dumps(result,indent=2,allow_nan=False))\n\n\nif __name__=='__main__':\n    main()"


def content(p):
    return (BASE/p).read_text('utf8')


def functions(p,items=None):
    src=content(p)
    tree=ast.parse(src)
    block={k.name:ast.get_source_segment(src,k) for k in tree.body if isinstance(k,ast.FunctionDef)}
    if items is not None:
        return '\n\n\n'.join(block[k] for k in items)
    return '\n\n\n'.join(block.values())


def source():
    b=(TRIAL/'bound.json').read_bytes()
    if sha256(b).hexdigest()!=BOUND:
        raise ValueError('Invalid trial manifest')
    lock=json.loads(b)
    data=(ROOT.parent/'arrow'/'model.json').read_bytes()
    assert sha256(data).hexdigest()==lock['meter']
    model=json.loads(data)['meter']
    constants='PLANS='+repr(lock['plans'])+'\nMODEL='+repr({'coefficient':model['coefficient']})
    sched=content('b4516_schedule.py')
    code='\n\n\n'.join([HEADER,sched[sched.index('from math'):].rstrip(),constants,
                          functions('b4514_evidence.py',['measure','basis','readings']),
                          functions('b4516_dp.py'),API])+'\n'
    compile(code,'inspect_pair.py','exec')
    return code.encode(),lock


def case(archive,i,opt,sensor,take,world):
    a=archive
    tick=np.asarray(a['grid'])
    gray=np.zeros((9,2,120,160),'u1')
    for j,t in enumerate(take):
        for k,(x,y) in enumerate(a['origin'][i]):
            v=a['values'][i,world,opt,0,t,k].copy()
            if sensor=='W':
                v+=a['values'][i,world,opt,1,t,k]
            gray[j,k,y:y+40,x:x+40]=v
    return dict(gray=gray,hom=a['hom'][i],width=a['width'][i,take],polarity=a['polarity'][i,take],
                ticks=tick[take],sensor=np.array(int(sensor=='W'),dtype='u1'))


def examples(lock):
    def read(name):
        data=(TRIAL/name).read_bytes()
        assert sha256(data).hexdigest()==lock['sha256'][name]
        with np.load(TRIAL/name) as f:
            return dict(f)
    g=read('design.npz')
    i=int(np.flatnonzero(g['keep'])[0])
    raw=read('bank/E_00.npz')
    raw['grid']=g['grid']
    return {k:case(raw,i,1,'W',g['ids'][j],0)
            for j,k in enumerate(lock['plans']) if k in ['even6','spread6']}


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in [[],['--write']]:
        raise RuntimeError('Use --write only for initial export')
    code,index=source()
    p=ROOT/'inspect_pair.py'
    if sys.argv[1:] and not p.exists():
        p.write_bytes(code)
    assert p.read_bytes()==code
    for tag,packet in examples(index).items():
        target=ROOT/(tag+'.npz')
        if sys.argv[1:] and not target.exists():
            np.savez_compressed(target,**packet)
        with np.load(target) as f:
            assert set(f)==set(packet)
            for name,x in packet.items():
                np.testing.assert_array_equal(f[name],x)
    print(len(code),'bytes of Python; two raw examples verified')
