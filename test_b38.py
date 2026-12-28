import unittest
from b38 import (np,ROOT,SCENES,FIELDS,initial,witness,process,report,json,temporal,restore,
                 signals,episodes,torch)
from b31_scene import bounds


class Audit(unittest.TestCase):
    def test_symmetric(self):
        with np.load(ROOT/'symmetry.npz') as f:
            frames = f['frames']
            self.assertEqual(frames.shape[:4],(60,6,2,2))
            self.assertTrue(np.all(frames==frames[:,:1]))
            for p in f['params']:
                for perm in f['perm']:
                    self.assertTrue(bounds(p,perm)[0])

    def test_sources_and_future(self):
        sources = set()
        for j in range(36,64):
            with np.load(ROOT/f'run{j}.npz') as f:
                for s in f['source']:
                    self.assertNotIn(s,sources)
                    sources.add(s)
            with np.load(ROOT/f'checks{j}.npz') as f:
                self.assertFalse((f['ticks']%2).any())
                if j>=52:
                    t = f['missing_audit_ticks']
                    self.assertTrue((t%2).all())
                    idx = np.arange(len(t))[:,None],(t-1)//2
                    np.testing.assert_array_equal(f['full_delayed'][idx],f['missing_delayed'])
        self.assertEqual(len(sources),4480)

    def test_no_lookahead(self):
        torch.set_num_threads(2)
        experts,nets,cal = restore()
        obs = initial(36)
        pred,_,_ = temporal(signals(obs,experts),nets,cal['coeff'])
        audit = witness(obs,36,True)
        rows = process(pred,audit)
        for i in (0,1,12,40,80,120):
            changed = {k:v.copy() for k,v in audit.items()}
            changed['odd'][i:] = (changed['odd'][i:]+1)%6
            changed['future'][i:] = ~changed['future'][i:]
            trial = process(pred,changed)
            np.testing.assert_array_equal(trial[:i],rows[:i])
            self.assertEqual(rows[i,3],trial[i,3])

    def test_isolation(self):
        pred = np.zeros((7,13),int)
        pred[:,9] = 1
        audit = dict(odd=np.array([1,1,0,0,0,0,0]),seven=np.zeros(7,int),
                     views=np.ones(7,bool),future=np.ones(7,bool),margin=np.ones(7))
        self.assertEqual(process(pred,audit)[:,3].tolist(),[0,0,1,1,0,0,0])

    def test_replay(self):
        for file,levels in [('jobs',['nominal','degraded']),('follow',['full','missing'])]:
            rows = np.genfromtxt(ROOT/f'{file}.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
            for level in levels:
                data = rows[rows[rows.dtype.names[0]]==level]
                r = json.loads((ROOT/('follow.json' if file=='follow' else level+'.json')).read_text())
                if file=='follow':
                    r = r[level]
                for scene in (*SCENES,'stable'):
                    entries = data[np.isin(data['scene'],SCENES[:2] if scene=='stable' else [scene])]
                    self.assertEqual(len(set(entries['seed'])),len(entries))
                    orig = entries['primary']!=entries['truth']
                    late = entries['revised']!=entries['truth']
                    stats = r[scene]
                    self.assertEqual(orig.sum(),stats['errors']['primary'])
                    self.assertEqual(late.sum(),stats['errors']['revised'])
                    self.assertEqual((orig&~late).sum(),stats['fixed'])
                    self.assertEqual((~orig&late).sum(),stats['spoiled'])
                    self.assertEqual(orig.sum()-late.sum(),stats['saved_revision'][0])
