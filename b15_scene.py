"""Physical occlusion and tiled synthetic surface reflectance, V003 cameras."""
from pathlib import Path
import sys
import numpy as np
from b08_scene import XML, adapter, mj

ROOT = Path('b15')
W,H = 256,192
G = (np.arange(6)-2.5)*.046
TILES = ''.join(f'<geom type="box" pos="{x} {y} .07" size=".0231 .0231 .002"/>'
                for y in G for x in G)
SCENE = XML.replace('offwidth="128" offheight="96"','offwidth="256" offheight="192"')
SCENE = SCENE.replace('size=".09 .09 .07"/></body>', 'size=".14 .14 .068"/>'+TILES+'</body>')
BARS = ''.join('<body mocap="true"><geom type="box" size=".165 .043 .012"/></body>' for _ in range(3))
SCENE = SCENE.replace('</worldbody>',BARS+'</worldbody>')
SPLITS = [(150000,1200),(152000,240),(153000,600),(154000,600)]


def render(edge=None):
    project,views = adapter(edge)
    assert tuple(views)==('overview','top')
    m = mj.MjModel.from_xml_string(SCENE)
    d = mj.MjData(m)
    (ROOT/'scene.xml').write_text(SCENE)
    tiles = np.array([m.geom(f'p{i}').id+1+np.arange(36) for i in range(3)])
    with mj.Renderer(m,height=H,width=W) as r:
        r.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        mj.mj_forward(m,d)
        grid = np.rint([[[[[project(m,d,v,[c+x,.42*j+y,.072],W,H)[:2]
                         for x in G] for y in G] for j in [-1,0,1]] for v in views]
                         for c in [-.78,.78]]).astype(int)
        assert grid[...,0].min()>=0 and grid[...,0].max()<W and grid[...,1].min()>=0 and grid[...,1].max()<H
        np.save(ROOT/'grid.npy',grid)
        for start,n in SPLITS:
            rgb,truth,angles = [],[],[]
            hard = start==154000
            for seed in range(start,start+n):
                g = np.random.default_rng(seed)
                p = g.permutation(3)
                truth.append(p)
                field = g.normal(size=(3,6,6))
                field = (field+.45*np.roll(field,1,1)+.45*np.roll(field,1,2)).reshape(3,36,1)
                material = [.64,.42,.28]+field*(.047 if hard else .075)
                angle = g.integers(4,size=3)*np.pi/2+g.uniform(-1,1,3)*(.27 if hard else .11)
                angles.append(angle)
                seq = []
                for t,c in enumerate([-.78,0,.78]):
                    for i in range(3):
                        d.mocap_pos[i] = [c,.42*((i if t==0 else p[i])-1),0]
                        a = angle[i]/2 if t==2 else 0
                        d.mocap_quat[i] = [np.cos(a),0,0,np.sin(a)]
                        d.mocap_pos[i+3] = [c,.42*(i-1)+g.uniform(-.11,.11),.18] if t!=1 else [0,0,-2]
                    m.geom_rgba[tiles,:3] = np.clip(material+g.uniform(-.08,.08,(3,1,3)),0,1)
                    m.geom_rgba[m.geom_bodyid>=4,:3] = [.55,.46,.38] if hard else [.38,.4,.42]
                    d.time = .25*t
                    mj.mj_forward(m,d)
                    for v in views:
                        r.update_scene(d,camera=v)
                        seq.append(r.render().copy())
                rgb.append(seq)
            frames = np.array(rgb)
            # The cover must remove all identity information.
            assert np.all(frames[:,2:4]==frames[:1,2:4])
            np.savez_compressed(ROOT/f'{start}.npz',frames=frames,truth=truth,angles=angles)
            print(start,flush=True)


if __name__=='__main__':
    render(Path(sys.argv[1]) if len(sys.argv)>1 else None)
