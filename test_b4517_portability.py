"""Negative and positive tests for cross-platform use of the locked grid."""
from unittest import TestCase
import numpy as np
from b4517_portability import confirm


class TestArchive(TestCase):
    def setUp(self):
        a=np.broadcast_to(np.array([.12,.11,1.,1.,-.034,.017]),(960,2,6)).copy()
        self.saved=dict(radiometry=a,keep=np.arange(960)%10!=0,slope=np.ones((960,2))*.003)
        self.live={k:v.copy() for k,v in self.saved.items()}

    def test_rounding_only(self):
        self.assertEqual(confirm(self.saved,self.live)['unequal'],0)
        a=self.live['radiometry']
        for i in range(4):
            a[1,0,4]=np.nextafter(a[1,0,4],-np.inf)
        result=confirm(self.saved,self.live)
        self.assertEqual(result['components'],[0,0,0,0,1,0])
        self.assertEqual(result['ulp'],4)
        self.assertEqual(self.saved['radiometry'][1,0,4],-.034)
        a[1,0,4]=np.nextafter(a[1,0,4],-np.inf)
        with self.assertRaises(AssertionError):
            confirm(self.saved,self.live)

    def test_no_change_to_population(self):
        self.live['keep'][0]=True
        with self.assertRaises(AssertionError):
            confirm(self.saved,self.live)

    def test_no_tolerance_elsewhere(self):
        for key in ('radiometry','slope'):
            x=self.live[key]
            x.flat[0]=np.nextafter(x.flat[0],np.inf)
            with self.assertRaises(AssertionError):
                confirm(self.saved,self.live)
            x.flat[0]=self.saved[key].flat[0]

    def test_no_nonfinite(self):
        self.live['radiometry'][0,1,5]=np.nan
        with self.assertRaises(ValueError):
            confirm(self.saved,self.live)
