"""B45.15j unit tests with synthetic records only, no study images."""
from functools import lru_cache
from unittest.mock import patch
import unittest
import numpy as np
from b4515h_score import image_rows
from b4514_packets import references
from b4515i_policy import calibrate
import b4515j_edge as edge
from b4515j_bank import (checked,capture,stack,params,predict,training,PIXELS,METHODS,
                         extract,HISTORY)
from b4515j_score import (upper,assess,complete,compare,choose)
from b4515j_spec import (N,DEV,ACTIVE,OLD,EDGE,NEW,FLAT,LAWS,TESTS,CONTROLLERS,
                         SELECT,useful)
from b4515j_policy import (anchored,fit,family,diagnostics,matrix,ramp_clock,flat_clock)
same=np.testing.assert_array_equal


@lru_cache(None)
def data():
    gen=np.random.default_rng(451609)
    x=gen.normal(size=(2,DEV,21))
    x[1,:,:]+=1.
    x[:,:,11]=1.
    y=gen.normal(size=x.shape)
    old=calibrate(x[:,:,:13])
    return x,y,old,fit(x,y,old)


@lru_cache(None)
def grid():
    return checked()


@lru_cache(None)
def sample(k):
    raw=stack([capture(i,k,grid()['hom']) for i in (9981201,9981202)])
    cam={field:raw[field] for field in PIXELS}
    d=predict(cam,raw['flat'],params(),*data()[2:])
    return raw,cam,d


class Anchor(unittest.TestCase):
    def test_population(self):
        g=grid()
        self.assertEqual((N,DEV,len(HISTORY),int(g['keep'].sum())),(720,320,20,648))
        self.assertEqual(len(np.unique(g['seed'])),N)
        self.assertFalse(np.isin([9981201,9981202],g['seed']).any())
        self.assertEqual(len(TESTS),len(set(TESTS)))
        self.assertEqual((len(OLD),len(EDGE),len(NEW),len(ACTIVE),len(FLAT),len(TESTS)),
                         (42,9,18,62,43,36))
        self.assertEqual(len(set(CONTROLLERS)),63)
        self.assertEqual(len(set(FLAT)),43)
        self.assertEqual(TESTS[26],('FD','center16','ramp','flat_best','flat'))

    def test_objective(self):
        x=data()[0].reshape(-1,21)
        a,b=np.split(matrix(x),2)
        w,r=anchored(a,b)
        self.assertLess(r['gradient'],1.e-11)
        def loss(q):
            z=np.logaddexp(0.,a@q-b@q)
            mid=(a@q+b@q)/2
            return (z+.5*mid**2).mean()+.025*q@q
        delta=np.eye(len(w))*1.e-5
        g=[(loss(w+t)-loss(w-t))/2.e-5 for t in delta]
        np.testing.assert_allclose(g,0.,atol=5.e-9)
        self.assertAlmostEqual(loss(w),r['objective'])
        self.assertLess(loss(w),loss(np.zeros_like(w)))
        null=anchored(a,a)[0]
        same(null,np.zeros_like(w))

    def test_offset_invariance(self):
        g=np.random.default_rng(451605)
        a=g.normal(size=(DEV,8))
        b=a+g.normal(1.,1.,size=a.shape)
        bias=g.normal(size=a.shape)*4.
        w=anchored(a,b)[0]
        z=anchored(a+bias,b+bias)[0]
        self.assertGreater(np.linalg.norm(w-z),.01)
        np.testing.assert_allclose((b-a)@w,((b+bias)-(a+bias))@w,atol=1.e-12)

    def test_replies_and_isolation(self):
        a,b,old,m=data()
        q=diagnostics(a[0],b[0],old,m)
        same(q['choices'],diagnostics(a[0],b[1],old,m)['choices'])
        same(q['uniform'],diagnostics(a[1],b[0],old,m)['uniform'])
        for k in (0,1,78,319):
            same(q['choices'][k],ramp_clock(a[0,k:k+1],old,m)[0])
            same(q['uniform'][k],flat_clock(b[0,k:k+1],m)[0])
        for name in ('classic_best','edge_best'):
            same(q['choices'][:,ACTIVE.index(name)],q['choices'][:,ACTIVE.index(m[name])])
        with self.assertRaises(ValueError):
            family(a[0])
        with self.assertRaises(ValueError):
            matrix(a[0,:,:13])

    def test_direction(self):
        phi=np.array([.006,-.006])
        v=np.stack([np.cos(phi),np.sin(phi)],axis=1)
        p=np.stack([v,-v],axis=1)[None,None]
        w=np.array([.020])
        s=np.array([1])
        np.testing.assert_allclose(edge.rate(p,s,w),[[1.6]],atol=1.e-12)
        for q in (p[:,:,:,::-1],p):
            np.testing.assert_allclose(edge.rate(q[:,:,::-1],-s,w),[[1.6]],atol=1.e-12)
            np.testing.assert_allclose(edge.rate(q,-s,w),[[-1.6]],atol=1.e-12)

    def test_companion(self):
        raw=[stack([capture(i,k,grid()['hom'],True) for i in (9981201,9981202)]) for k in 'ED']
        prefix=dict(**{k:v for k,v in raw[0].items() if k!='gray'},
                    gray=np.stack([v['gray'] for v in raw]))
        item=training(prefix,params()[2][0]['meter'])
        for j,k in enumerate('ED'):
            r,c,d=sample(k)
            same(item['flat'][j],r['flat'])
            same(item['centers'][j],d['edge_centers'])
            same(item['flat_centers'][j],d['flat_centers'])
            same(item['ramp'][j,:,13:],d['extra'])
            same(item['uniform'][j,:,13:],d['flat_extra'])

    def test_patch(self):
        _,cam,d=sample('F')
        gray,meta=extract(cam)
        reverse,coord=edge.measure(gray[...,::-1,:,:],dict(meta,hom=meta['hom'][:,::-1],
                                                         polarity=-meta['polarity']))
        np.testing.assert_allclose(reverse,d['extra'],atol=1.e-11,rtol=0)
        np.testing.assert_allclose(coord[:,:,::-1],d['edge_centers'],atol=1.e-11)
        with self.assertRaises(ValueError):
            edge.measure(gray,dict(meta,truth=np.zeros(2)))
        with self.assertRaises(ValueError):
            edge.measure(gray[:,1:],meta)

    def test_clocks(self):
        for k in LAWS:
            _,cam,d=sample(k)
            gray,meta=extract(cam)
            for j in range(2):
                one=edge.measure(gray[j:j+1],{key:v[j:j+1] for key,v in meta.items()})[0]
                np.testing.assert_allclose(one,d['extra'][j:j+1],atol=1.e-12)
            same(d['choices'][:,1:4],[[0,1,2],[0,1,2]])
            x=d['policies']
            self.assertEqual(x.shape,(2,3,2,len(METHODS),2))
            for slot in set(range(3))-{useful(k)}:
                same(x[:,slot,0],x[:,slot,1])

    def test_endpoints(self):
        data_by_group,choices,counts={},{},{}
        keep=np.array([True,True])
        for k in LAWS:
            raw,camera,d=sample(k)
            images=image_rows(camera)
            labels=[]
            for j,visit in enumerate(SELECT):
                packet=dict(center=d['center'][:,j].reshape(-1,9,2,2),envelope=raw['envelope'].repeat(2,0))
                for name in ('actual','rotation'):
                    x=raw[name][:,:,visit]
                    packet[name]=x.reshape(-1,*x.shape[2:])
                record=references(packet)
                labels.append({v:a.reshape(2,2,*a.shape[1:]) for v,a in record.items()})
            y={v:np.stack([a[v] for a in labels],axis=1) for v in labels[0]}
            y['different_pixels']=(images[:,0]!=images[:,1]).sum((-1,-2))
            y['target']=raw['target'].swapaxes(1,2)[:,SELECT].swapaxes(2,3)
            with patch('b4515j_score.N',2):
                data_by_group[k],sel,counts[k]=assess(d,y,useful(k),{'keep':keep})
            choices[k]=(sel,d['symmetric'],d['uniform'])
            self.assertTrue((counts[k][sel!=useful(k)]==1).all())
        with patch('b4515j_score.N',2):
            r=complete(data_by_group,choices,counts,keep,data()[-1]['flat_best'])
        self.assertTrue(r['flags']['optical'] and r['flags']['ambiguity'])
        self.assertFalse(r['flags']['retention'])
        self.assertEqual(len(r['tests']),36)
        for i,entry in enumerate(r['tests']):
            self.assertEqual(entry['n'],4 if 26<=i<32 else 8)

    def test_risk(self):
        self.assertAlmostEqual((1-upper(0,648))**648,.05/12)
        self.assertLess(upper(0,648),.01)
        self.assertGreater(upper(1,648),.01)
        for v in [-1,0,1]:
            s=compare(np.full(300,v),4,1)
            self.assertEqual(s['worse'],v<0)
            self.assertEqual(s['passed'],v>0)
            self.assertAlmostEqual(s['gain_points'],v*25.)


if __name__=='__main__':
    unittest.main()
