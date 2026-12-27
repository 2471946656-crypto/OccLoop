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


def pack_batch(start,frames,truth,angles,grid):
    # Retain all rectangular RGB patches (including unsampled pixels).
    patches = []
    for t in range(2):
        for v in range(2):
            for j in range(3):
                u,y = np.rint(grid[t,v,j].mean((0,1))).astype(int)
                patch = frames[:,4*t+v,y-18:y+18,u-18:u+18]
                assert patch.shape[1:3]==(36,36)
                patches.append(patch)
    np.savez_compressed(ROOT/f'batch{start}.npz',patches=np.stack(patches,1),
                        examples=frames[:3],truth=truth,angles=angles)


def render(edge=None,splits=SPLITS):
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
        for start,n in splits:
            rgb,truth,angles = [],[],[]
            hard = start>=154000
            for seed in range(start,start+n):
                g = np.random.default_rng(seed)
                p = g.permutation(3)
                truth.append(p)
                field = g.normal(size=(3,6,6))
                field = (field+.45*np.roll(field,1,1)+.45*np.roll(field,1,2)).reshape(3,36,1)
                shift = start>=155000
                if shift:
                    # Shared batch texture and weaker individual variation.
                    share = .84 if start==158000 else .73
                    shared = field.mean(0,keepdims=True)*np.sqrt(3)
                    field = share*shared+np.sqrt(1-share**2)*g.normal(size=field.shape)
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
                if shift:
                    # Pixel-space calibration errors and specular patches, independent of identity.
                    for k in [0,1,4,5]:
                        a = seq[k].astype(float)
                        a += g.normal(0,4 if start!=158000 else 7,a.shape)
                        a = np.roll(a,g.integers(-1,2,2),axis=(0,1))
                        if g.random()<.78:
                            for j in g.choice(3,2,replace=False):
                                u,v = grid[k//4,k%2,j,g.integers(6),g.integers(6)]
                                a[v-5:v+5,u-6:u+6] += g.uniform(45,110)
                        seq[k][:] = a.round().clip(0,255)
            frames = np.array(rgb)
            # The cover must remove all identity information.
            assert np.all(frames[:,2:4]==frames[:1,2:4])
            if shift:
                pack_batch(start,frames,truth,angles,grid)
            else:
                np.savez_compressed(ROOT/f'{start}.npz',frames=frames,truth=truth,angles=angles)
            print(start,flush=True)


if __name__=='__main__':
    args = [s for s in sys.argv[1:] if s!='--batch']
    render(Path(args[0]) if args else None,
           [(155000,900),(156000,240),(157000,600),(158000,600)] if '--batch' in sys.argv else SPLITS)
