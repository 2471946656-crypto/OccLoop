"""Offline integrity checks for the two supplementary public CPU receipts.

No trajectory or prediction generation. Derive each Linux worker fingerprint
again from the original Windows answers and check the locked aggregate.
"""
from hashlib import sha256
import json
import unittest
from b4517a_core import ROOT,LAWS,BLOCKS,bound,digest,load,path
from b4517a_direct import signature,DISCRETE,NUMERIC,LOCK

REFERENCE='4909cfb2731bd97463599b9db07f1d3544b615316bae475a90f7a5f3001f7a44'


def record(name):
    return json.loads((ROOT/(name+'.json')).read_bytes())


class Receipts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.direct=record('direct')
        cls.portable=record('portable')
        cls.first=record('cloud')
        cls.key,_,_=bound()

    def test_different_checkouts_for_distinct_tests(self):
        tasks=[self.first['jobs'][0],self.portable['job'],self.direct['job']]
        self.assertEqual(len({v['run_id'] for v in tasks}),3)
        self.assertEqual(len({v['base'] for v in tasks}),3)
        for item in tasks:
            self.assertEqual(item['conclusion'],'success')
            for job in item['jobs']:
                self.assertEqual(job['verdict'],'success')
                self.assertEqual(set(job['steps'].values()),{'success'})
            self.assertEqual(item['link'],'https://github.com/zhegu-sky/OccLoop/actions/runs/'+str(item['run_id']))

    def test_portable_signature(self):
        self.assertEqual(self.portable['review'],self.first['review'])
        self.assertIn('2.2.6',self.portable['environment'])
        self.assertIn('2.5.5',self.first['environment']['cloud'])
        for name in ('accounting.csv','view.html'):
            self.assertTrue(any(k.endswith(digest(ROOT/name)) for k in self.portable['checks']))
        self.assertEqual(self.key,LOCK)

    def test_discrete_fingerprints(self):
        self.assertEqual(self.direct['messages'],[])
        self.assertEqual(set(self.direct['digests']),set(LAWS))
        merged=sha256()
        for law in LAWS:
            fingerprints=self.direct['digests'][law]
            self.assertEqual(len(fingerprints),BLOCKS)
            for k,found in enumerate(fingerprints):
                want=signature(load(path(law,k,True)))
                self.assertEqual(found,want,(law,k))
                merged.update(bytes.fromhex(found))
        self.assertEqual(merged.hexdigest(),REFERENCE)
        self.assertIn(REFERENCE,(ROOT/'direct-plan.md').read_text(encoding='utf8'))

    def test_full_direct_run(self):
        modules,fields,files=map(int,self.direct['export'][0].split())
        self.assertEqual((fields,files),(8,80))
        self.assertEqual(modules+5+files,int(self.direct['inspect'][0]))
        data,=self.direct['summary']
        self.assertEqual(data['lock'],self.key)
        self.assertEqual(data['discrete_sha256'],REFERENCE)
        self.assertEqual(data['differences'],dict.fromkeys(DISCRETE,0))
        self.assertEqual(data['method_differences'],dict.fromkeys('PGLB',0))
        self.assertEqual(set(data['maximum_absolute_difference']),set(NUMERIC))
        self.assertEqual([data[k] for k in ('blocks','clocks','packets','answers')],
                         [80,6400,64000,14208000])


if __name__=='__main__':
    unittest.main()
