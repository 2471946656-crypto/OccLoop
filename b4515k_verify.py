"""Alternate motion, projection, point localization, memory and path verification for B45.15k."""
from collections import Counter
import sys
import json
import numpy as np
import b4514_verify as audit
import b4515i_verify as base
from b4515j_verify import edge_estimates
import b4515k_calcheck as cal

ROOT=cal.ROOT
same=np.testing.assert_array_equal
BOUND='a4245efa39af7b8a7b14f54158ef447d14c86c2e67f3ca0d462220c53695ae3f'
STATES={'C':(0,0),'S':(1,1),'J':(0,1),'R':(1,0)}
LAWS=['F','D','FT','DT']


def frozen():
    bound=json.loads((ROOT/'bound.json').read_bytes())
    assert audit.file_hash(ROOT/'bound.json')==BOUND
    for root,files in [(ROOT,bound['sha256']),(base.MEASURE,bound['meter'])]:
        for key,want in files.items():
            assert audit.file_hash(root/key)==want
    return [json.loads((base.MEASURE/(name+'.json')).read_bytes()) for name in ['model','ties']]


def check_gap(want,found,stat,key,limit=1.e-10):
    x=float(np.max(abs(want-found)))
    assert x<limit,(key,x)
    stat[key+'_gap']=max(stat[key+'_gap'],x)


def features(frames,meta,model,stats):
    """Five camera pairs, complex-axis ratios and explicit edge normal equations."""
    idx=[0,1,2,3,4,4,4,4,4]
    rows=[]
    for i in range(0,len(frames),8):
        sl=slice(i,i+8)
        table=frames[sl][:,idx].reshape(-1,19200)
        row,cols=np.nonzero(table)
        count=np.bincount(row,minlength=len(table)).reshape(-1,9,2)
        hom=meta['hom'][sl]
        loc,delta,quality=audit.camera(count,cols,table[row,cols],hom)
        width=meta['width'][sl][:,idx]
        sign=meta['polarity'][sl][:,idx]
        rate=audit.gauges(delta,quality,width,sign,model)
        z=loc[:,:4,1]-loc[:,:4,0]
        phase=np.unwrap(np.angle((z[:,:,0]+1j*z[:,:,1])**2),axis=1)/2
        slope=np.polyfit([-.25,-.5,-.75,-1.],phase[:,::-1].T,1)[0]
        edge=[]
        for t in range(5):
            c=edge_estimates(frames[sl,t],hom)
            direction=c[...,1]-c[...,0]
            edge.append(np.angle((direction[:,:,0]/direction[:,:,1])**2)*.5)
            stats['edge_centers']+=c.size
        diff=np.concatenate([delta[:,:5],np.stack(edge,axis=1)],axis=2)
        rows.append(dict(diff=diff,lag=3*(width*sign)[:,:5]/8,meter=rate[:,4,8],b=slope))
    return {k:np.concatenate([q[k] for q in rows]) for k in rows[0]}


def development(model,stats):
    _,evidence=cal.check()
    for j in range(8):
        with np.load(cal.earlier.old.ROOT/'dev'/f'prefix_{j:02d}.npz') as f:
            raw=dict(f)
        same(raw['seed'],evidence['seed'][40*j:40*j+40])
        t=base.TIMES[None,:5,None]+raw['width'][:,:,None]*np.linspace(-.5,.5,9)
        r,phi,sign,_,u,_,x,y,dx,dy=raw['parameters'].T[:,:,None,None]
        angles=phi[:,None]+sign[:,None]*u[:,None]*np.stack([np.minimum(0.,t+.017),t],1)
        disk=r[:,None]*np.exp(1j*angles)
        mid=(x+1j*y+t*(dx+1j*dy)+(raw['jitter'][...,0]+1j*raw['jitter'][...,1])[...,None])[:,None]
        pos=np.stack([mid+disk,mid-disk],-1)
        gray=raw['gray'].swapaxes(0,1).reshape(40,2,5,2,19200)
        base.project(raw,pos,gray,False)
        stats['development']+=gray.size//19200
        for i in range(2):
            a=i*320+j*40
            candidate=features(gray[:,i],raw,model,stats)
            for key,x in candidate.items():
                check_gap(evidence[key][a:a+40],x,stats,key)


def maps(raw):
    # Compose column vectors using the complex representation of a planar rotation.
    z=raw['hom'].copy()
    v=(z[...,0]+1j*z[...,1])*np.exp(-.5j*raw['beta'][:,None,None]*np.array([1,-1])[None,:,None])
    z[...,0]=v.real
    z[...,1]=v.imag
    return z


def banks(raw):
    first=base.dense(raw)
    second=base.dense({k:raw['shift_'+k] for k in ('counts','index','pixels')})
    same(first[:,0,:5],first[:,1,:5])
    same(second[:,0,:5],second[:,1,:5])
    return first,second


def optics(raw,images,law,records,index,model,stats):
    pos=base.audit_positions(raw,law)
    base.project(raw,pos,images[0],law.endswith('T'))
    base.project({**raw,'hom':maps(raw)},pos,images[1],law.endswith('T'))
    stats['evaluation']+=sum(x.size//19200 for x in images)
    # The same rig blocks can be verified once, then selected by the registered table.
    obs=[features(x[:,0,:5],raw,model,stats) for x in images]
    sl=slice(index,index+40)
    for s,(pre,post) in STATES.items():
        d=records[s]
        check_gap(d['b'][sl],obs[pre]['b'],stats,'b')
        check_gap(d['meter'][sl],obs[post]['meter'],stats,'meter')
        for k in ['lag','diff']:
            a=np.concatenate([obs[pre][k][:,:4],obs[post][k][:,4:]],axis=1)
            check_gap(d[k][sl],a,stats,k)
        stats['prefixes']+=40


def paths(raw,images,d,state,start,model,ties,stats):
    a,b=STATES[state]
    current=np.concatenate([images[a][:,:,:4],images[b][:,:,4:]],axis=2)
    delta=(current[:,0]!=current[:,1]).sum((2,3))
    same(delta,d['different_pixels'][start:start+40])
    for j in range(3):
        base.references(raw,current,d,j,start,model,ties,stats)


def audit_part(pixels):
    model,ties=frozen()
    tag='optical' if pixels else 'replay'
    path=ROOT/(tag+'.json')
    report={'bound':BOUND}
    stats=Counter()
    if pixels:
        development(model,stats)
        print('Development projection and measurements verified',flush=True)
    else:
        optical=ROOT/'optical.json'
        assert json.loads(optical.read_bytes())['bound']==BOUND
        report['optical']=audit.file_hash(optical)
        results=ROOT/'results.json'
        record=json.loads(results.read_bytes())
        assert record['bound']==BOUND
        for k,v in record['labels'].items():
            assert audit.file_hash(ROOT/k)==v
        report['source']=audit.file_hash(results)
    with np.load(ROOT/'design.npz') as grid:
        same(grid['stamps'],base.TIMES)
        for k in LAWS:
            table={}
            for s in STATES:
                with np.load(ROOT/(k+s+'_potential.npz')) as f:
                    keys=['b','meter','diff','lag'] if pixels else [
                        'reading','center','cuts','address','routes','signs','potential','available']
                    d={name:f[name] for name in keys}
                if not pixels:
                    with np.load(ROOT/(k+s+'_labels.npz')) as f:
                        d.update(dict(f))
                table[s]=d
            for j in range(20):
                with np.load(ROOT/'bank'/f'{k}_{j:02d}.npz') as f:
                    raw=dict(f)
                for name in ('seed','keep','beta'):
                    same(raw[name],grid[name][40*j:40*j+40])
                images=banks(raw)
                if pixels:
                    optics(raw,images,k,table,40*j,model,stats)
                else:
                    for s in STATES:
                        paths(raw,images,table[s],s,40*j,model,ties,stats)
                del images
            print(k,tag,dict(stats),flush=True)
            del table
    if pixels:
        assert (stats['development'],stats['evaluation'],stats['prefixes'])==(6400,281600,12800)
        assert stats['edge_centers']==(640+6400)*5*8*2*2
        stats['gray']=(stats['development']+stats['evaluation'])*19200
    else:
        assert (stats['packets'],stats['paths'],stats['potential'])==(76800,1843200,2304000)
    report['counts']=dict(stats)
    if path.exists():
        old=json.loads(path.read_bytes())
        for k,x in stats.items():
            if k.endswith('_gap'):
                assert old['counts'][k]<1.e-9 and x<1.e-9
                old['counts'][k]=x
        assert old==report
    else:
        path.write_bytes((json.dumps(report,indent=2)+'\n').encode())


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['optics'],['paths']):
        raise RuntimeError('Use optics or paths with assertions enabled')
    if sys.argv[1:]!=['paths']:
        audit_part(True)
    if sys.argv[1:]!=['optics']:
        audit_part(False)
