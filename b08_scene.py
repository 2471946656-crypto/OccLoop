"""Synchronized V003 views at ingress, behind cover and at egress."""
from b06_scene import SCENE, W, H, mj, adapter, Path, sys, np

XML = SCENE.replace('0 -3 0','0 -1.8 2.4').replace('1 0 0 0 0 1','1 0 0 0 .8 .6')
ROOT = Path('b08')


def generate(edge=None, root=ROOT, splits=None, persistent=(), order_rate=None, route=None):
    project,views = adapter(edge)
    assert tuple(views)==('overview','top')
    m = mj.MjModel.from_xml_string(XML)
    d = mj.MjData(m)
    (root/'scene.xml').write_text(XML)
    with mj.Renderer(m,height=H,width=W) as r:
        r.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        for start,n in splits or [(60000,600),(61000,200),(62000,600),(63000,600)]:
            frames,truth = [],[]
            for seed in range(start,start+n):
                g = np.random.default_rng(seed)
                p = g.permutation(3)
                if start in persistent and g.random()<.75:
                    p = np.arange(3)
                if order_rate is not None and g.random()<order_rate(seed-start):
                    p = np.arange(3)
                if route is not None:
                    p = route(seed-start,p)
                truth.append(p)
                color = [.80,.34,.22]+g.uniform(-.035,.035,(3,3))
                seq = []
                for t,x in enumerate([-.78,0,.78]):
                    for i in range(3):
                        d.mocap_pos[i] = [x,.42*((i if t==0 else p[i])-1),0]
                        m.geom(f'p{i}').rgba[:3] = color[i]
                    d.time = .25*t
                    mj.mj_forward(m,d)
                    for v in views:
                        r.update_scene(d,camera=v)
                        seq.append(r.render().copy())
                frames.append(seq)
            roi = np.rint([[[project(m,d,v,[x,.42*j,.07],W,H)[:2]
                             for j in [-1,0,1]] for v in views] for x in [-.78,.78]]).astype(int)
            np.savez_compressed(root/f'{start}.npz',frames=frames,truth=truth,roi=roi)
            print(start,flush=True)


if __name__=='__main__':
    generate(Path(sys.argv[1]) if len(sys.argv)>1 else None)
