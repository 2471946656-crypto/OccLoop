"""Moving three-part streams with held-out material and camera families."""
from b15_scene import TILES,Path,sys,np,mj,adapter,W,H,SCENE

ROOT = Path('b16')
SPLITS = [(160000,800),(161000,200),(162000,500),(163000,500),(164000,500)]


def render(start,n,edge):
    project,views = adapter(edge)
    domain = max(0,start//1000-161)
    side = 9 if domain==4 else 6
    xml = SCENE.replace('fovy="36"',f'fovy="{[36,40,38,42,39][domain]}"')
    if side==9:
        r = .138/side
        coords = (np.arange(side)-4)*2*r
        tiles9 = ''.join(f'<geom type="box" pos="{x} {y} .07" size="{r} {r} .002"/>'
                         for y in coords for x in coords)
        xml = xml.replace(TILES,tiles9)
    if domain:
        xml = xml.replace('0 -1.8 2.4','0 -1.5 2.598076').replace('0 .8 .6','0 .8660254 .5')
    m = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(m)
    mj.mj_forward(m,d)
    # A single calibration per camera, from four plane corners, no object locations.
    corners = np.array([[x,y] for x in [-.93,.93] for y in [-.54,.54]])
    cal = np.array([[project(m,d,v,[x,y,.072],W,H)[:2] for x,y in corners] for v in views])
    tiles = np.array([m.geom(f'p{i}').id+1+np.arange(side**2) for i in range(3)])
    rgb,truth,centers = [],[],[]
    with mj.Renderer(m,height=H,width=W) as r:
        r.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        for seed in range(start,start+n):
            g = np.random.default_rng(seed)
            p = g.permutation(3)
            truth.append(p)
            field = g.normal(size=(3,side,side))
            if domain==0:
                base = [.72,.43,.24] if g.random()<.5 else [.21,.63,.35]
                field += .4*np.roll(field,1,1)
            elif domain==1:
                base = [.21,.41,.72]
                field += g.normal(size=(3,1,6))
            elif domain==2:
                base = [.62,.27,.65]
                field = .65*field+g.normal(size=(1,6,6))
            elif domain==4:
                base = [.69,.53,.34]
                field = .75*field+.55*np.roll(field,1,1)+g.normal(size=(1,side,side))
            else:
                base = [.22,.59,.63]
                field = .55*field+.55*np.roll(field,1,2)+g.normal(size=(1,6,6))
            texture = base+field.reshape(3,side**2,1)*.06
            angle = g.integers(4,size=3)*np.pi/2+g.uniform(-.2,.2,3)*(1.65 if domain==4 else 1)
            seq,xy = [],[]
            for t,c in enumerate([-.77,0,.77]):
                loc = np.column_stack([c+g.uniform(-.125,.125,3),
                    np.arange(-1,2)*.46+g.uniform(-.042,.042,3)])
                if t==1:
                    loc[:,0] = 0
                    loc[:,1] = np.arange(-1,2)*.42
                else:
                    xy.append([project(m,d,'top',[x,y,.072],W,H)[:2] for x,y in loc])
                for i in range(3):
                    d.mocap_pos[i] = [*loc[p[i] if t==2 else i],0]
                    a = angle[i]/2 if t==2 else 0
                    d.mocap_quat[i] = [np.cos(a),0,0,np.sin(a)]
                    d.mocap_pos[i+3] = [loc[i,0],loc[i,1]+g.uniform(-.11,.11),.18] if t!=1 else [0,0,-2]
                m.geom_rgba[tiles,:3] = np.clip(texture*g.uniform(.86,1.12,(3,1,1))
                    +g.uniform(-.06,.06,(3,1,3)),0,1)
                m.geom_rgba[m.geom_bodyid>=4,:3] = [.43,.43,.43] if not domain else [.48,.50,.52]
                d.time = t*.25
                mj.mj_forward(m,d)
                for v in views:
                    r.update_scene(d,camera=v)
                    seq.append(r.render().copy())
            rgb.append(seq)
            centers.append(xy)
    frames = np.array(rgb)
    assert np.all(frames[:,2:4]==frames[:1,2:4])
    np.savez_compressed(ROOT/f'{start}.npz',frames=frames,truth=truth,centers=centers,
                        corners=corners,cal=cal,xml=xml)
    print(start,flush=True)


if __name__=='__main__':
    for split in SPLITS:
        render(*split,Path(sys.argv[1]) if len(sys.argv)>1 else None)
