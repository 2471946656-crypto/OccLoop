"""Synthetic fixtures for the public B45.13 interface and ambiguity proof."""
import unittest
import numpy as np
from b4513_grid import TIMES, D, A, OMEGA, SLEW, V, ERROR
from b4513_predict import inspect, predict
from b4513_twins import angle, verify, RADIUS, SEGMENTS


def packet(x):
    return dict(times=TIMES.tolist(),centers=x.tolist())


def stationary():
    return np.tile([[-.12,0.],[.12,0.]],(9,1,1))


class Interface(unittest.TestCase):
    def test_unique_does_not_need_model(self):
        row = predict(packet(stationary()))
        self.assertEqual(row['status'],'unique')
        self.assertEqual(row['conditional_exit_to_entry'],[0,1])
        self.assertNotIn('benchmark_exit_to_entry',row)

    def test_anonymous_slots_and_coordinates(self):
        x = stationary()
        y = x[:,:,::-1]+np.array([.7,-.3])
        y[[0,2,5,7,8]] = y[[0,2,5,7,8],::-1]
        m,r = inspect([x,y],True)
        np.testing.assert_array_equal(m,[1,2])
        np.testing.assert_array_equal(r%2,[0,1])
        y[4] = y[4,::-1]
        self.assertEqual(predict(packet(y))['conditional_exit_to_entry'],[0,1])

    def test_no_guess_for_invalid(self):
        x = stationary()
        for i in (0,5,8):
            u = x.copy()
            u[i,0,0] = np.nan
            row = predict(packet(u),True)
            self.assertEqual(row['status'],'insufficient')
            self.assertIsNone(row['benchmark_exit_to_entry'])
        u = x.copy()
        u[1] = 0.
        self.assertEqual(predict(packet(u))['status'],'insufficient')
        u = x.copy()
        u[8] += 1.
        row = predict(packet(u),True)
        self.assertEqual(row['status'],'incompatible')
        self.assertIsNone(row['conditional_exit_to_entry'])
        self.assertIsNone(row['benchmark_exit_to_entry'])

    def test_wrong_grid_or_hidden_state(self):
        for p in (packet(stationary()[:-1]),
                  dict(packet(stationary()),truth=1),
                  dict(packet(stationary()),times=TIMES[::-1].tolist())):
            with self.assertRaises(ValueError):
                predict(p,True)


class Ambiguity(unittest.TestCase):
    def test_independent_piecewise_integral(self):
        knots = np.unique(list(TIMES)+[x for left,right,_ in SEGMENTS for x in (left,right)])
        previous,w,p = knots[0],0.,0.
        for t in knots:
            h = t-previous
            k = sum(v for l,r,v in SEGMENTS if l<(t+previous)/2<r)
            p += h*w+.5*k*h*h
            w += h*k
            a,b = angle(t)
            self.assertAlmostEqual(float(a),p,places=14)
            self.assertAlmostEqual(float(b),w,places=14)
            self.assertLess(abs(w),OMEGA)
            self.assertLess(abs(w)*RADIUS,V)
            self.assertLess(abs(k),SLEW)
            self.assertLess(RADIUS*np.hypot(w*w,k),A)
            previous = t
        self.assertAlmostEqual(p,np.pi/2)
        self.assertGreater(2*RADIUS,D)

    def test_opposite_identities_at_identical_pixels(self):
        record,data = verify()
        self.assertLess(record['maximum_valid_center_error'],ERROR)
        self.assertEqual(data['frames'].shape,(2,9,2,120,160))
        np.testing.assert_array_equal(data['frames'][0],data['frames'][1])
        np.testing.assert_array_equal((data['rotation']!=0).sum(1),[1,1])
        self.assertEqual(sorted(record['exit_swapped']),[0,1])
        self.assertEqual(record['masks']['full'],3)
        self.assertTrue((data['cuts'][0,record['retained_reference_routes']]==0).all())
        p = packet(data['centers'])
        row = predict(p)
        self.assertEqual(row['status'],'ambiguous')
        self.assertIsNone(row['conditional_exit_to_entry'])
        self.assertEqual(row['surviving_exit_to_entry'],[[0,1],[1,0]])
        guess = predict(p,True)['benchmark_exit_to_entry'][0]
        self.assertEqual(int((data['truth']!=guess).sum()),1)


if __name__=='__main__':
    unittest.main()
