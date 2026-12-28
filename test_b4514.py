"""Pre-test engineering checks. All seeds are outside the registered banks."""
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import numpy as np
from b4514_grid import (TIMES,TAPS,WEIGHTS,MASS,MEAN_LAG,LAWS,protocol,
                        weights,pack,unpack,V,D,A,OMEGA,SLEW)
from b4514_bank import carrier,sample_motion,integrate
from b4514_evidence import measure,readings
from b4514_packets import blind,paths,references,concatenate,packets
from b4514_fit import fit,development
from b4514_rank import decisions,choose,comparison,components,METHODS,geometry,FROZEN
from b4514_score import exact,upper,score,tables,paired


def fixture(seed,law,slot):
    with np.load('b45/design.npz') as f:
        x = carrier(seed,law,slot,f['hom'])
    n = len(x['target'])
    h = np.repeat(x['hom'][None],n*3,axis=0)
    d = measure(x['counts'].reshape(-1,9,2),x['index'],x['pixels'],h)
    for k in ('actual','target','rotation'):
        d[k] = np.concatenate([x[k]]*3)
    for k in ('seed','width','envelope','polarity'):
        d[k] = np.repeat(np.asarray(x[k])[None],n*3,axis=0)
    d['polarity'][:n] = 0
    d.update(arm=np.repeat([0,1,2],n),world=np.tile(np.arange(n),3),keep=np.ones(3*n,bool))
    return x,d


class Sensor(unittest.TestCase):
    def test_first_moments(self):
        self.assertTrue(np.all((MASS>=0)&(MASS<=1)))
        np.testing.assert_allclose(MASS.sum(1),4.5)
        np.testing.assert_allclose(WEIGHTS@TAPS,[[0,0],[1.5,-1.5],[1.5,-1.5]],atol=1.e-14)
        np.testing.assert_allclose(WEIGHTS[0]@TAPS**2,WEIGHTS[1]@TAPS**2)
        self.assertEqual(MEAN_LAG,3/8)
        command = np.where(TIMES>0,1,-1)
        np.testing.assert_allclose(weights(command)[:,:,::-1],weights(-command))
        np.testing.assert_allclose(weights(command)[:,:,:,::-1],weights(-command))

    def test_design(self):
        p = protocol()
        sets = [v for k,v in p.items() if k.endswith('seed')]
        self.assertEqual(len(np.unique(np.concatenate(sets))),8160)
        for law in LAWS:
            keep = p['test_'+law+'_keep']
            self.assertTrue((keep.reshape(-1,20).sum(1)==18).all())
            if law not in 'TQ':
                self.assertTrue((np.bincount(p['test_'+law+'_slot'])==160).all())
        with self.assertRaises(ValueError):
            development('test')

    def test_continuous_bounds_and_mirror(self):
        for k in range(30):
            for law in ('T','Q'):
                p,seq = sample_motion(315600+k,law,-1)
                d,r,_,_,_,v,alpha,decel,*signs = p['parameters']
                span = .75-2*d
                u = np.hypot(.75,span)-.75
                sections = [(d,d+(span-u)/2,-v/u),(d+(span-u)/2,.75-d,v/u),
                            (.75+d,.95+d,alpha),(1.25+d,2-d,-decel)]
                theta,w,t = 0.,0.,-2.
                for l,h,a in sections:
                    theta += (l-t)*w
                    theta += w*(h-l)+.5*a*(h-l)**2
                    w += a*(h-l)
                    t = h
                    self.assertLess(abs(w),OMEGA)
                    self.assertLess(abs(a),SLEW)
                    self.assertLess(abs(w)*r,V)
                    self.assertLess(np.hypot(w*w,a)*r,A)
                self.assertAlmostEqual(theta+w*(2-t),np.pi/2)
                self.assertGreater(2*r,D)
                self.assertTrue((p['width']<=2*d).all())
                self.assertTrue(((p['rotation']!=0).sum(1)==1).all())
                np.testing.assert_allclose(seq[0,:8],seq[1,:8,::-1],atol=1.e-14)
                np.testing.assert_allclose(seq[0,8],seq[1,8,::-1,::-1],atol=1.e-14)

    def test_sparse_archive_order(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)/'example.npz'
            for law,slot in [('T',-1),('J',2)]:
                trials = [fixture(831001+i,law,slot) for i in range(8)]
                a,b = zip(*trials)
                bank = {k:(np.concatenate if k in ('pixels','index') else np.stack)([f[k] for f in a])
                        for k in a[0]}
                np.savez_compressed(path,keep=np.ones(8,bool),**bank)
                with patch('b4514_packets.file',return_value=path),patch('b4514_packets.N',8), \
                     patch('b4514_packets.shards',return_value=[0]):
                    read = packets('test',law)
                    wanted = concatenate(b)
                    for key in read:
                        np.testing.assert_allclose(read[key],wanted[key],rtol=0,atol=1.e-14)

    def test_pixel_reversal_and_single_packet(self):
        for j,law in enumerate(('T','Q')):
            x,d = fixture(396120+j,law,-1)
            fr = unpack(x)
            np.testing.assert_array_equal(fr[0,0],fr[0,1])
            self.assertFalse(np.array_equal(fr[1,0],fr[1,1]))
            self.assertFalse(np.array_equal(fr[1],fr[2]))
            _,sensed = sample_motion(396120+j,law,-1)
            # Reversing both light code and tap order cancels identically.
            alt = integrate(396120+j,x['hom'],sensed[:,:,::-1],-x['polarity'],law=='Q')
            np.testing.assert_array_equal(alt,fr)
            for i,img in enumerate(fr.reshape(-1,9,2,120,160)):
                b = pack(img[None])
                one = measure(b['counts'],b['index'],b['pixels'],x['hom'][None])
                for key,value in one.items():
                    np.testing.assert_allclose(d[key][i],value[0],atol=1.e-14,rtol=0)


class Model(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def rows(seed):
            cases = [fixture(seed+j,'TRBS'[j%4],-1 if j%4==0 else j%4)[1] for j in range(20)]
            values = concatenate(cases)
            return {k:x[values['arm']==1] for k,x in values.items()}
        cls.model = fit(rows(711400),rows(711500))
        cls.data = concatenate([fixture(711600+j,'T',-1)[1] for j in range(6)])

    def test_target_blindness_and_inversion(self):
        d,model = self.data,self.model
        x = blind(d)
        self.assertEqual(set(x),{'center','diff','info','polarity','width'})
        p = paths(x['center'])
        z = readings(x,model['meter'])
        rev = readings(dict(x,polarity=-x['polarity']),model['meter'])
        np.testing.assert_array_equal(rev,-z)
        np.testing.assert_array_equal(z[d['arm']==0],0.)
        original = score(d,model,2)
        alt = score(dict(d,actual=d['actual'][:,:,::-1],target=-d['target'],
                         keep=~d['keep'],rotation=-d['rotation'],arm=d['arm'][::-1],
                         seed=-d['seed']),model,2)
        for k in ('answers','routes','cuts','mask','reading'):
            np.testing.assert_array_equal(original[k],alt[k])
        self.assertTrue((original['mask']==3).all())
        ans = original['answers']
        np.testing.assert_array_equal(ans[:,0,0],ans[:,0,1])
        np.testing.assert_array_equal(original['truth'][:,0,0],1-original['truth'][:,0,1])
        r,b = tables(original,np.ones(len(ans),bool))
        self.assertTrue((b[:,0].sum(1)==1).all())
        self.assertEqual(r['safety']['lost_paths'],0)
        self.assertTrue((p['mask']==3).all())

    def test_choices_against_brute_paths(self):
        x = blind(self.data)
        p = paths(x['center'])
        value = geometry(p,FROZEN)
        pred,route = choose(p,value)
        for i in range(len(pred)):
            ids = np.flatnonzero(p['row']==i)
            k = min(ids,key=lambda j:(value[j],p['col'][j]%2,p['col'][j]))
            self.assertEqual(route[i],p['col'][k])
        self.assertEqual(comparison(pred,pred),0)
        z = readings(x,self.model['meter'])
        slot = p['col'][0]//8+5
        noisy = z.copy()
        noisy[p['row'][0],slot] = 1.234
        np.testing.assert_array_equal(components(p,z,True)[0],components(p,noisy,True)[0])
        self.assertFalse(np.array_equal(components(p,z,False)[0],components(p,noisy,False)[0]))

    def test_mask_retains_fault_free_paths(self):
        for j,law in enumerate('RBUXSJL'):
            _,d = fixture(712300+j,law,j%4)
            ref = references(d)
            self.assertFalse(ref['bad_input'].any())
            p = paths(d['center'])
            self.assertFalse((ref['true_paths']&((p['cuts']&3)!=0)).any())
            ans,r,_ = decisions(p,blind(d),self.model)
            self.assertEqual(ans.shape,(3,len(METHODS)))
            self.assertTrue((r>=0).all())

    def test_explicit_invalid_inputs(self):
        x = blind(self.data)
        z = x['center'].copy()
        z[0,7] = np.nan
        z[1,0] = np.nan
        z[2,-1] += 1.
        p = paths(z)
        a,r,_ = decisions(p,dict(x,center=z),self.model)
        np.testing.assert_array_equal(p['mask'][:3],[4,4,0])
        self.assertTrue((a[0]==-1).all())
        self.assertTrue((r[:3]==-1).all())


class Statistics(unittest.TestCase):
    def test_sign_test_and_risk(self):
        for d in ([0,0],[2,-1,0,2,1],[1]*6,[2]*4+[-1]*3):
            p = exact(np.array(d))
            expected = np.mean([abs(np.dot(s,d))>=abs(sum(d)) for s in product((-1,1),repeat=len(d))])
            self.assertAlmostEqual(float(p['p']),expected)
        self.assertTrue(exact(np.ones(1152,int))['below_one_percent'])
        self.assertGreater(upper(1,576),upper(0,576))
        self.assertAlmostEqual((1-upper(0,576))**576,.05/9)
        self.assertLess(upper(0,576),.01)
        m = np.zeros((2,5,2),bool)
        f = m.copy()
        f[0,0,0] = True
        self.assertEqual(paired(f,m,0)['net'],1)


if __name__=='__main__':
    unittest.main()
