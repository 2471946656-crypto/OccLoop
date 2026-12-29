"""Engineering fixtures only. Never use the study's evaluation or development images."""
from functools import lru_cache
from unittest.mock import patch
import unittest
import numpy as np
from b4514_packets import references
from b4515h_score import image_rows
from b4515h_bank import capture as original
from b4515i_spec import (ACTIVE, CONTROLLERS, ABS_CLASSIC, CLASSIC, DEV, N, TESTS,
                         LAWS, POPS, ALL, SELECT, useful)
from b4515i_bank import (capture,stack,params,predict,checked,PIXELS,METHODS,phases,
                         extract,prefix)
from b4515i_policy import (observations,calibrate,cutoff,diagnostics,schedule,heads,
                           scores,cues,optical)
from b4515i_score import assess, choose, summary, compare, upper, pair_test, complete


@lru_cache(None)
def model():
    rng=np.random.default_rng(451597)
    x=rng.normal(size=(2,DEV,13))
    x[1,:,11]=x[0,:,11]=1.
    x[0,:,:10]*=.2
    x[1,:,:10]+=.8
    return calibrate(x),x


@lru_cache(None)
def grid():
    return checked()


@lru_cache(None)
def fixture(k):
    raw=stack([capture(i,k,grid()['hom']) for i in (9979901,9979902)])
    cam={v:raw[v] for v in PIXELS}
    return raw,cam,predict(cam,raw['flat'],params(),model()[0])


class Controls(unittest.TestCase):
    def test_split(self):
        g=grid()
        self.assertEqual(len(np.unique(np.r_[g['seed'],g['development_seed']])),N+DEV)
        self.assertEqual((N,DEV,int(g['keep'].sum())),(720,320,648))
        self.assertFalse(np.isin([9979901,9979902],np.r_[g['development_seed'],g['seed']]).any())
        self.assertEqual(len(set(TESTS)),24)
        self.assertEqual(len(set(METHODS)),111)
        self.assertEqual(len(set(CONTROLLERS)),43)
        self.assertEqual(len(POPS),10)
        self.assertEqual(TESTS[19],('FD','paired','ramp','paired','flat'))

    def test_speed(self):
        t=np.linspace(-1.011,2.011,100001)
        for law in LAWS:
            for u in (.80,1.10):
                c,f=phases(t,law,u,1.05)
                for a in (c+f,c-f):
                    self.assertLess(abs(np.diff(a)/np.diff(t)).max(),1.70)
        t=ALL[:5]
        for u in (.8,1.1):
            head=phases(t,'E',u,.95)[0]
            aligned=phases(t,'F',u,.95)[0]
            np.testing.assert_allclose(head[:4]-aligned[:4],u*.017,atol=1.e-12)
            np.testing.assert_allclose(aligned,t*u,atol=1.e-12)

    def test_development(self):
        for k in 'ED':
            x=capture(9979901,k,grid()['hom'],True)
            raw,cam,_=fixture(k)
            np.testing.assert_array_equal(x['gray'],image_rows(cam)[0,0,:5].reshape(5,2,120,160))
            old=original(9979901,k,grid()['hom'])
            np.testing.assert_array_equal(raw['pixels'][:len(old['pixels'])],old['pixels'])
        with self.assertRaises(ValueError):
            capture(9979901,'F',grid()['hom'],True)

    def test_geometry_controls(self):
        for a,b,count in [('F','D',4),('FT','DT',4),('E','Z',5)]:
            r,u,x=fixture(a)
            s,v,y=fixture(b)
            np.testing.assert_allclose(r['actual'][:,:,:5],s['actual'][:,:,:5],atol=1.e-14)
            m,n=extract(u)[0],extract(v)[0]
            np.testing.assert_array_equal(m[:,:count],n[:,:count])
            if count==5:
                for key in ('features','flat_features','inverted','choices','symmetric'):
                    np.testing.assert_array_equal(x[key],y[key])
            else:
                self.assertTrue((m[:,4]!=n[:,4]).any((1,2,3)).all())
                self.assertTrue((r['flat']!=s['flat']).any((1,2,3)).all())

    def test_feature_isolation(self):
        raw,cam,d=fixture('D')
        m,b=extract(cam)
        p=prefix(m,b)
        with self.assertRaises(ValueError):
            observations(cam,params()[2][0]['meter'])
        with self.assertRaises(ValueError):
            observations(dict(p,truth=0),params()[2][0]['meter'])
        f=observations(p,params()[2][0]['meter'])[:,0]
        np.testing.assert_array_equal(f,d['features'])
        poison=cam.copy()
        mask=np.zeros_like(cam['counts'],bool)
        mask[:,:,5:]=True
        poison['pixels']=cam['pixels'].copy()
        poison['pixels'][np.repeat(mask.ravel(),cam['counts'].ravel())]=0
        np.testing.assert_array_equal(extract(poison)[0],m)
        k=f.copy()
        k[:,[0,9,10,12]]+=100.
        np.testing.assert_array_equal(optical(k),optical(f))
        np.testing.assert_array_equal(scores(k,model()[0])[:,-3:],scores(f,model()[0])[:,-3:])

    def test_cutoff(self):
        for a,b in [([0,0],[1,2]),([0,1],[1,2]),([1,1],[1,1]),([3,4],[1,2])]:
            e,d=np.array(a),np.array(b)
            v=sorted(set(a+b))
            ts=[v[0]-1,*[(x+y)/2 for x,y in zip(v,v[1:])],v[-1]+1]
            cost=lambda t:sum(t<=x for x in a)+sum(t>x for x in b)
            best=min(ts,key=lambda t:(cost(t),abs(t-(e.mean()+d.mean())/2),t))
            self.assertEqual(cutoff(e,d),dict(cut=best,errors=cost(best)))

    def test_fit(self):
        m,x=model()
        self.assertIn(m['classic'],CLASSIC)
        self.assertIn(m['absbest'],ABS_CLASSIC)
        for key in ('paired','point'):
            self.assertLess(m[key]['gradient'],1.e-11)
        order=np.random.default_rng(42).permutation(DEV)
        scrambled=heads(np.stack([x[0],x[1,order]]))
        np.testing.assert_allclose(m['weights'][:2],scrambled['weights'][:2],atol=1.e-12)
        self.assertGreater(abs(np.subtract(m['weights'][2],scrambled['weights'][2])).max(),1.e-5)
        byrow=schedule(x[0],m)
        for i in (0,5,107):
            np.testing.assert_array_equal(schedule(x[0,i:i+1],m)[0],byrow[i])
        for tag in ('classic','absbest'):
            np.testing.assert_array_equal(byrow[:,ACTIVE.index(tag)],byrow[:,ACTIVE.index(m[tag])])
        control=diagnostics(x[0],x[0],m)
        np.testing.assert_array_equal(control['symmetric'],control['choices'])
        np.testing.assert_array_equal(control['inverted'][:,:25],control['choices'][:,:25])
        with self.assertRaises(ValueError):
            calibrate(x[:,:-1])

    def test_twins(self):
        data,choices,counts={},{},{}
        keep=np.array([True,True])
        for k in LAWS:
            raw,camera,d=fixture(k)
            images=image_rows(camera)
            y=[]
            for j,visit in enumerate(SELECT):
                changed=(images[:,0,visit]!=images[:,1,visit]).any((-1,-2,-3))
                self.assertTrue((changed==(useful(k)==j)).all())
                packet=dict(center=d['center'][:,j].reshape(-1,9,2,2),envelope=raw['envelope'].repeat(2,0))
                for name in ('actual','rotation'):
                    x=raw[name][:,:,visit]
                    packet[name]=x.reshape(-1,*x.shape[2:])
                record=references(packet)
                y.append({v:a.reshape(2,2,*a.shape[1:]) for v,a in record.items()})
                self.assertFalse(y[-1]['bad_input'].any())
                self.assertTrue((y[-1]['truth'].sum(1)==1).all())
            y={v:np.stack([a[v] for a in y],axis=1) for v in y[0]}
            y['different_pixels']=(images[:,0]!=images[:,1]).sum((-1,-2))
            y['target']=raw['target'].swapaxes(1,2)[:,SELECT].swapaxes(2,3)
            sel,pred=choose(d,useful(k))
            self.assertEqual(pred.shape,(2,len(CONTROLLERS),2,111,2))
            for i,row in enumerate(sel):
                for c,j in enumerate(row):
                    np.testing.assert_array_equal(pred[i,c],d['policies'][i,j])
            err=(pred!=y['truth'][:,:1,:,None,None]).sum(2)
            self.assertTrue((err[sel!=useful(k)]==1).all())

            with patch('b4515i_score.N',2):
                data[k],decision,counts[k]=assess(d,y,useful(k),{'keep':keep})
            choices[k]=(decision,d['symmetric'])
            np.testing.assert_array_equal(counts[k],err)
        with patch('b4515i_score.N',2):
            audit=complete(data,choices,counts,keep)
        for key in ['ambiguity','optical','no_cue_floor']:
            self.assertTrue(audit['flags'][key])
        self.assertFalse(audit['flags']['retention'])  # Two groups cannot meet the 1% upper limit.
        self.assertEqual(len(audit['tests']),24)
        for j,row in enumerate(audit['tests']):
            self.assertEqual(row['n'],4 if j in (19,20) else 8)

    def test_polarity(self):
        _,x=model()
        a=x[0].copy()
        a[:,:10]*=-1
        f=scores(a,model()[0])
        b=scores(x[0],model()[0])
        np.testing.assert_array_equal(f[:,:11],b[:,:11])
        np.testing.assert_array_equal(f[:,21:23],b[:,21:23])
        np.testing.assert_allclose(f[:,-3:],-b[:,-3:])
        a[0,11]=0.
        self.assertTrue(np.isfinite(cues(a)).all())
        a[1,7]=np.nan
        with self.assertRaises(ValueError):
            cues(a)

    def test_contrast(self):
        zeros=np.zeros(100,int)
        for sign in [-1,0,1]:
            row=compare(zeros+sign,4,0)
            self.assertEqual(row['passed'],sign==1)
            self.assertEqual(row['worse'],sign==-1)
            self.assertEqual(row['gain_points'],25.*sign)
        self.assertLess(upper(0,648),.01)
        self.assertGreater(upper(1,648),.01)
        self.assertAlmostEqual((1-upper(0,648))**648,.05/18)
        counts={k:np.zeros((4,len(CONTROLLERS),111,2),'i1') for k in LAWS}
        choices={k:(np.full((4,len(CONTROLLERS)),useful(k)),np.zeros((4,len(ACTIVE)),int)) for k in LAWS}
        keep=np.array([True,True,True,False])
        self.assertEqual(pair_test(counts,choices,keep,19)['errors'],[0,6])
        self.assertEqual(pair_test(counts,choices,keep,19)['gain_points'],100.)
        self.assertEqual(summary(counts,keep,['E','D'])['packets'],12)
        self.assertEqual(pair_test(counts,choices,keep,21)['errors'],[0,0])


if __name__=='__main__':
    unittest.main()
