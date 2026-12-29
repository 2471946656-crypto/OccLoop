"""Build an offline comparison from the experiment tables and the first released group."""
from pathlib import Path
from base64 import b64encode
from hashlib import sha256
import csv,sys,json
import numpy as np

ROOT=Path(__file__).resolve().parent/'b45'/'spectrum'
SCORE='2bd953743539cf64cdb69cc53b53738f37b4e9e91fad9b6077f97ded507b5c5c'
OPTIONS={'W':['balance_between16','linear','mix','raw_between16','fisher16','instant'],
         'L':['shared_logit48','balance_logit48','raw_logit48','shared_fisher48','shared_fisher16',
              'shared_weighted','shared_plane13','shared_view0','shared_view1']}


def read(name):
    with (ROOT/(name+'.csv')).open(encoding='utf-8',newline='') as f:
        yield from csv.DictReader(f)


def encode(img):
    y,x=np.nonzero(img)
    return b64encode(np.column_stack([x,y,img[y,x]]).astype('u1').tobytes()).decode('ascii')


def build():
    source=(ROOT/'results.json').read_bytes()
    assert sha256(source).hexdigest()==SCORE
    score=json.loads(source)
    with np.load(ROOT/'design.npz') as f:
        i=int(np.flatnonzero(f['keep'])[0])
        seed=int(f['seed'][i])
        beta=float(f['beta'][i])
        slope=f['slope'][i].tolist()
    assert i<20
    data=dict(options=OPTIONS,seed=seed,beta=beta,slope=slope)
    table={}
    for row in read('timing'):
        a=row['sensor']
        if row['split']!='release':
            continue
        if a=='U':
            table[row['optic']+row['field']+row['state']+a]=[int(row['missed']),int(row['timing_trials'])]
        elif row['decoder']=='one_guard_dp' and row['clock'] in OPTIONS[a]:
            key=row['optic']+row['field']+row['state']+a+row['clock']
            table[key]=[int(row[k]) for k in ('wrong','identities','missed','informative_window_wrong')]
    assert len(table)==288
    data['table']=table
    orientation={}
    for row in read('orientation'):
        if row['split']=='release' and row['law']=='all' and row['adverse_views']!='all':
            k=row['optic']+row['field']+row['adverse_views']
            orientation[k]=[int(row[h]) for h in ('missed','timing_trials','wrong','identities')]
    assert len(orientation)==18
    data['direction']=orientation
    example={}
    for row in read('groups'):
        if int(row['seed'])!=seed:
            continue
        assert row['release']=='1'
        head=row['law']+row['field']+row['state']
        choice={}
        for a in OPTIONS:
            key=head+a
            with np.load(ROOT/(key+'_potential.npz')) as f,np.load(ROOT/(key+'_labels.npz')) as y:
                col=score['methods'].index('one_guard_dp')
                for tag in OPTIONS[a]:
                    ix=score['controllers'][a].index(tag)
                    slot=f['choices'][i,ix]
                    err=int((f['policies'][i,slot,:,col,0]!=y['truth'][i,slot]).sum())
                    assert row[a+'_'+tag]=='NAB'[slot] and int(row['errors_'+a+'_'+tag])==err
                    choice[a+tag]=['NAB'[slot],err]
        example[head]=dict(choice=choice,target=row['target'],adverse=int(row['adverse']))
    assert len(example)==24
    data['cases']=example
    images={}
    for law in ('F','D','FT','DT'):
        with np.load(ROOT/'bank'/f'{law}_00.npz') as f:
            assert f['seed'][i]==seed
            data['polarity']=int(f['polarity'][i,4])
            data['width']=float(f['width'][i,4])
            for state,name in [('C','color'),('J','shift_color')]:
                frames=f[name][i]
                for camera in (0,1):
                    row,col=np.nonzero(frames[:,:,camera].any((0,1)))
                    y,x=int(row.min()+row.max())//2-19,int(col.min()+col.max())//2-19
                    assert min(x,y)>=0 and x+40<=160 and y+40<=120
                    assert col.min()>=x and col.max()<x+40 and row.min()>=y and row.max()<y+40
                    for j,field in enumerate('GRT'):
                        key=law+field+state+str(camera)
                        values={a:encode(z) for a,z in zip('LWU',frames[j,:,camera],strict=True)}
                        images[key]=dict(**values,x=x,y=y)
    assert len(images)==48
    data['images']=images
    return data


def main():
    if not __debug__ or sys.argv[1:] not in ([],['--write']):
        raise RuntimeError('Run with no arguments for a read-only check')
    src=(ROOT/'view.tmpl').read_text('utf-8')
    assert src.count('__DATA__')==1
    text=src.replace('__DATA__',json.dumps(build(),allow_nan=False,separators=(',',':'))).encode('utf-8')
    out=ROOT/'view.html'
    if sys.argv[1:]:
        out.write_bytes(text)
    assert out.read_bytes()==text
    print('Verified offline spectral comparison',len(text),'bytes')


if __name__=='__main__':
    main()
