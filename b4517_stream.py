"""Export a standalone B45.17 stream with the original calibration and guarded DP.

The benchmark protocol is in b45/reference/online-plan.md. No test labels
or packet choices are used to generate the implementation.
"""
from hashlib import sha256
import json,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent/'b45'/'reference'
SOURCE='c3a1f1980325343992527f0f4bc3b79ebdc2e26f0208c271487675c98c741eb0'
CAL='a6883c10ae8428dcdb9f6376592494512961b43e7c6ebe112165d5a046d34277'


STREAM='''def _read(frame,hom):
    pixels=frame.reshape(2,19200)
    row,idx=np.nonzero(pixels)
    counts=np.bincount(row,minlength=2).reshape(1,1,2)
    if (counts<2).any():
        raise ValueError('Missing sensor pixels')
    obs=measure(counts,idx.astype('u2'),pixels[row,idx],hom)
    if not np.isfinite(obs['center']).all():
        raise ValueError('Cannot localize both workpieces')
    return obs


def _decision(fixed,center,hom,past,history,width,polarity):
    v=past[:,:,1]-past[:,:,0]
    angles=np.arctan2(v[...,1],v[...,0])
    wrapped=(np.diff(angles,axis=1)+np.pi/2)%np.pi-np.pi/2
    speed=wrapped@np.array([1.2,1.6,1.2])
    features=batch(fixed,hom,center,speed,np.array([.375*width*polarity]))
    hist,v=prior(history)
    g=features['g']
    scale=solve(hist+features['H'],g)
    cross=features['u']-inner(scale,features['z']+v)
    power=features['h']-inner(scale,g)
    level=(cross/power.clip(min=1.e-8)).clip(-3.,4.)
    precision=power.clip(min=0.)/features['var']
    margin=np.einsum('ni,i->n',expand(level,precision),WEIGHTS)-CUTOFF
    if not np.isfinite(margin).all():
        raise ArithmeticError('Invalid entry score')
    return float(margin[0])


def _scalar(value):
    x=np.asarray(value)
    if x.shape!=() or x.dtype.kind not in 'uif' or not np.isfinite(x):
        raise ValueError('Expected a finite real scalar')
    return float(x)


class Stream:
    """One pair at a time. Create a fresh instance for a new sequence.

    push returns None at history and intermediate slots, a plan after the
    fifth pair, and a one-bit Request on arrival of the ninth pair.
    """
    __slots__=('_hom','_history','_center','_rate','_count','_clock')

    def __init__(self,hom):
        h=np.asarray(hom)
        if h.shape!=(2,3,3) or h.dtype.kind not in 'uif':
            raise ValueError('Expected two 3 by 3 camera matrices')
        self._hom=np.array(h[None],dtype=float,copy=True)
        if not np.isfinite(self._hom).all() or (abs(np.linalg.det(self._hom))<1.e-12).any():
            raise ValueError('Camera matrices must be finite and invertible')
        self._hom.setflags(write=False)
        self._history=np.zeros((1,16,5))
        self._center=np.full((1,9,2,2),np.nan)
        self._rate=np.full((1,4),np.nan)
        self._count=0
        self._clock=0

    @property
    def state_bytes(self):
        """Persistent numeric state, excluding calibration, model, Python and workspace."""
        return self._history.nbytes+self._center.nbytes+self._rate.nbytes

    @property
    def expected_seconds(self):
        if self._count==9:
            return None
        return float(AXIS[NEXT[self._clock,self._count]])

    def push(self,gray,width,polarity,seconds):
        stage=self._count
        if stage>=9:
            raise RuntimeError('Sequence complete. Create a new stream.')
        if _scalar(seconds)!=self.expected_seconds:
            raise ValueError('Unexpected time or wrong branch')
        width,polarity=_scalar(width),_scalar(polarity)
        if not .020<=width<=.022 or polarity not in (-1.,1.):
            raise ValueError('Unexpected exposure command')
        frame=np.asarray(gray)
        if frame.dtype!=np.uint8 or frame.shape!=(2,120,160):
            raise ValueError('Need exactly one uint8 stereo pair')
        output=None
        with np.errstate(divide='raise',invalid='raise',over='raise'):
            obs=_read(frame,self._hom)
            center=obs['center'][:,0]
            if stage<5:
                fixed,_=adjust(frame[None],self._hom,center)
                center=_read(fixed,self._hom)['center'][:,0]
                if stage<4:
                    new=update(self._history,batch(fixed,self._hom,center))
                    if not np.isfinite(new).all():
                        raise ArithmeticError('Unusable reference')
                    self._history[:]=new
                else:
                    margin=_decision(fixed,center,self._hom,self._center[:,:4],
                                     self._history,width,polarity)
                    self._clock=1+int(margin>=0)
                    output=dict(clock='NAB'[self._clock],margin=margin,
                                supplement_seconds=AXIS[NEXT[self._clock,5:8]].tolist(),exit_seconds=2.)
            else:
                obs.update(width=np.array([[width]]),polarity=np.array([[polarity]]))
                v=readings(obs,METER)[0,0,8]
                if not np.isfinite(v):
                    raise ArithmeticError('Unusable motion measurement')
                if stage==8:
                    times=AXIS[NEXT[self._clock]]
                    # Decode on temporary numeric arrays. An invalid packet must
                    # not partially advance the state, even at the final slot.
                    c=self._center.copy()
                    c[:,stage]=center
                    rates=self._rate.copy()
                    rates[:,3]=v
                    slot,mask,answers,_=_finish(c,rates,times)
                    index=5+int(slot[0])
                    output=Request(index,times[index],mask[0],answers[0])
                self._rate[:,stage-5]=v
            self._center[:,stage]=center
            self._count+=1
        return output


def main():
    parser=argparse.ArgumentParser(description='OccLoop B45.17 streamed simulation packet')
    parser.add_argument('packet')
    parser.add_argument('--reported-flip',type=int,choices=(0,1))
    args=parser.parse_args()
    with np.load(args.packet,allow_pickle=False) as f:
        if set(f)!={'hom','gray','times','width','polarity'}:
            raise ValueError('Unexpected packet schema')
        stream=Stream(f['hom'])
        arrays=[f[k] for k in ['gray','width','polarity','times']]
    n=len(arrays[0])
    if n not in (5,9) or (args.reported_flip is not None and n!=9):
        raise ValueError('Use 5 pairs to plan, 9 to query')
    for j,pair in enumerate(zip(*arrays,strict=True)):
        output=stream.push(*pair)
        if j==4:
            report=dict(**output,state_bytes=stream.state_bytes)
        if j==8:
            report.update(query_index=output.index,query_seconds=output.seconds,candidates=list(output.candidates))
            if args.reported_flip is not None:
                report.update(output.resolve(args.reported_flip))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()'''


def export():
    src=(ROOT/'recover.py').read_bytes().replace(b'\r\n',b'\n')
    assert sha256(src).hexdigest()==SOURCE
    raw=(ROOT/'calibration.json').read_bytes()
    assert sha256(raw).hexdigest()==CAL
    model=json.loads(raw)['fitted']['memory']['logit48']
    s=src.decode()
    def between(a,b):
        return s[s.index(a):s.index(b,s.index(a))].strip()
    header=between('"""OccLoop','MODELS={').replace('b4517_export.py','b4517_stream.py')
    header=header.replace('One actual schedule','One streamed schedule')
    para='WEIGHTS=np.array('+json.dumps(model['weights'])+')\nCUTOFF='+repr(model['cut'])
    one=between('def measure(','def basis(')
    # The original camera blocks have disjoint rows. Convert only the packet
    # shape, camera index stride and reshape dimensions to one time step.
    assert one.count('row//18')==1 and one.count('-1,9,')==3 and one.count('!=(9,2)')==1
    one=one.replace('!=(9,2)','!=(1,2)').replace('row//18','row//2').replace('-1,9,','-1,1,')
    one=one.replace('nine-time packets','single stereo pairs')
    finish='def _finish(center,rate,t):\n    '+between('idx=np.arange(len(gray))','class Request:')
    finish=finish.replace('len(gray)','len(rate)').replace("obs['center']",'center')
    parts=[header,para,between('METER={','def measure('),one,between('def basis(','def readings_at_entry('),
           between('def expand(','def _frames('),between('def _routes(','def _decode('),finish,
           between('class Request:','def query('),STREAM]
    text='\n\n\n'.join(parts)+'\n'
    compile(text,'online.py','exec')
    return text.encode()


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise RuntimeError('Use assertions and optionally --write')
    path=ROOT/'online.py'
    program=export()
    if sys.argv[1:] and not path.exists():
        with path.open('xb') as f:
            f.write(program)
    assert path.read_bytes().replace(b'\r\n',b'\n')==program
    print('B4517_ONLINE',len(program),sha256(program).hexdigest())
