"""Read-only checks on the B45.17a evidence and reader-facing files."""
from io import StringIO
from contextlib import redirect_stdout
from fractions import Fraction
from unittest.mock import patch
import csv
import unittest
import numpy as np
import b4517a_receipt as receipt
import b4517a_account as account
import b4517a_view as explorer
from b4517a_core import ROOT,same


def read(name):
    with (ROOT/(name+'.csv')).open(encoding='utf8') as f:
        return list(csv.DictReader(f))


class Evidence(unittest.TestCase):
    def test_numeric_cloud_receipt(self):
        with redirect_stdout(StringIO()):
            receipt.verify()

    def test_rebuild_accounting(self):
        with redirect_stdout(StringIO()):
            account.main(False)

    def test_explorer_contains_exact_means(self):
        with patch.object(explorer.sys,'argv',['reader']),redirect_stdout(StringIO()):
            explorer.main()
        data=explorer.build()
        for row in read('errors'):
            pop,mode,method=(row[k] for k in ('population','mode','method'))
            rates=data[pop][mode]
            n=int(row['n'])
            self.assertEqual(Fraction(rates[method],460800),Fraction(int(row['expected20']),20*n))
            if method=='P':
                self.assertEqual(Fraction(rates['P0'],460800),Fraction(int(row['constant0']),n))
        for pop,cell in data.items():
            for ref in ('P0','G','B','L'):
                if cell[ref]['cross'] is None:
                    continue
                a,b=[cell[mode][ref]-cell[mode]['P'] for mode in ('normal','single')]
                self.assertAlmostEqual(a+(b-a)*cell[ref]['cross']/100,0.,places=8)

    def test_twins_contribute_exactly_one_error(self):
        # Simulated truth, actual status, same images, P0, P1, B, G0 and G1.
        a=[0,1,1,0,1,1,0,0]
        b=[1,*a[1:]]
        total=account.breakdown('synthetic','single',np.array([a,b]))[-1]
        for key in ('P20','G20'):
            self.assertEqual(total[key],20)
        self.assertEqual(total['B'],1)
        self.assertEqual(total['twins'],1)
        self.assertEqual(total['reading_gain20'],0)
        with self.assertRaises(AssertionError):
            account.breakdown('synthetic','single',np.array([a,a]))

    def test_only_active_pairs_can_differ_from_B(self):
        bad=np.array([[1,0,0,1,1,0,0,1]])
        with self.assertRaises(AssertionError):
            account.breakdown('synthetic','normal',bad)

    def test_mixture_and_group_units(self):
        entries=read('contrasts')
        with np.load(ROOT/'groups.npz') as f:
            gains=f['gain20']
            ids=f['seed']
        self.assertEqual(len(entries),24)
        self.assertEqual(gains.shape,(24,720))
        self.assertEqual(len(set(ids)),720)
        for shift in (0,12):
            for i in range(6):
                t=entries[shift+i]
                raw=4*gains[shift+i]
                flip=gains[shift+i+6]
                m,=[q for q in read('mixture') if all(q[k]==t[k] for k in
                       ('candidate','reference','population'))]
                same([raw.sum(),flip.sum()],[int(m['normal_num']),int(m['single_num'])])
                self.assertEqual(int(m['denominator']),20*32*720)


if __name__=='__main__':
    unittest.main()
