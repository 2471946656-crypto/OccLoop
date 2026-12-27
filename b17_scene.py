"""V003 two camera variable-count occlusion benchmark."""
from b08_scene import XML,Path,sys,mj,np,adapter
ROOT = Path('b17')
W,H = 96,72
SPLITS = [(170000,1800),(172000,300),(173000,500),(174000,500),(175000,500),(176000,500),(177000,500),(178000,500)]


def render(start,n,edge=None):
    project,views = adapter(edge)
    level = 3 if start>=176000 else max(0,start//1000-172)
    shapes = ['box','cylinder','ellipsoid','capsule']
    xml = XML.split('<body')[0].replace('fovy="36"',f'fovy="{[36,38,40,37][level]}"')
    xml += ''.join(f'<body mocap="true"><geom name="p{i}" type="box" size=".16 .16 .16"/></body>'
                   for i in range(5))
    xml += '<geom type="box" size=".37 .95 .02" pos="0 0 .51"/></worldbody></mujoco>'
    m = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(m)
    rgb,points,styles = [],[],[]
    with mj.Renderer(m,height=H,width=W) as r:
        r.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        for seed in range(start,start+n):
            g = np.random.default_rng(seed)
            count = int(g.integers(1,5))
            incoming = list(range(count))
            outgoing = incoming.copy()
            if g.random()<.46:
                outgoing.remove(int(g.integers(count)))
            if not outgoing or (len(outgoing)<4 and g.random()<.45):
                outgoing.append(4)
            colors = g.uniform(.12,.91,(5,3))
            for i in range(5):
                while np.ptp(colors[i])<.27:
                    colors[i] = g.uniform(.12,.91,3)
            if level>=2:
                colors[4] = np.clip(colors[0]+g.normal(0,.06,3),.08,.95)
            size = g.uniform(.085 if level else .10,.158 if level else .14,5)
            shape = g.integers(0,4 if level>=2 else 3,5)
            styles.append(np.column_stack([shape,size]))
            for i,(s,a) in enumerate(zip(shape,size)):
                geom = m.geom(f'p{i}')
                m.geom_type[geom.id] = int(getattr(mj.mjtGeom,'mjGEOM_'+shapes[s].upper()))
                geom.size[:] = [(a,a*.8,.06),(a,.06,0),(a,.68*a,.06),(.54*a,.5*a,0)][s]
            centers = np.full((2,5,2),-1.,dtype='f')
            seq = []
            for t,ids in enumerate([incoming,incoming,outgoing]):
                d.mocap_pos[:] = [0,0,-10]
                positions = g.permutation(np.arange(4)*.37-.555)
                for i,y in zip(ids,positions):
                    x = 0 if t==1 else (1 if t else -1)*g.uniform(.565,.96)
                    d.mocap_pos[i] = [x,y+g.uniform(-.035,.035),0]
                    if t==1:
                        d.mocap_pos[i] = [0,.65*y,0]
                    theta = g.uniform(-np.pi,np.pi)/2
                    d.mocap_quat[i] = [np.cos(theta),0,0,np.sin(theta)]
                    m.geom(f'p{i}').rgba[:3] = np.clip(colors[i]*g.uniform(.84,1.14)
                        +g.normal(0,.025 if level<2 else .047,3),0,1)
                d.time = .3*t
                mj.mj_forward(m,d)
                if t!=1:
                    for i in ids:
                        centers[t//2,i] = project(m,d,'top',d.mocap_pos[i],W,H)[:2]
                for view in views:
                    r.update_scene(d,camera=view)
                    frame = r.render().copy()
                    if t!=1:
                        # Thin colored reflections and partial masks, never labels.
                        for _ in range(1 if not level else 3):
                            u,v = g.integers([2,2],[90,68])
                            frame[v:v+g.integers(1,4),u:u+g.integers(6,19)] = g.integers(40,220,3)
                        if level>=2 and start<176000:
                            u = 74 if not t else 19
                            frame[30:38,u-4:u+4] = [55,180,120]
                    seq.append(frame)
            if start>=176000:
                # Different overlay per endpoint with cross-camera parallax.
                for k in [0,4]:
                    u,v = g.integers([8,9],[88,63])
                    color = g.integers(25,230,3)
                    a,b = (4,4) if start==176000 else g.integers(3,6,2)
                    for j,dx in enumerate([g.choice([-4,4] if start==176000 else [-3,0,3]),0]):
                        seq[k+j][v-b:v+b,u+dx-a:u+dx+a] = color
            rgb.append(seq)
            points.append(centers)
    frames = np.array(rgb)
    assert np.all(frames[:,2:4]==frames[:1,2:4])
    np.savez_compressed(ROOT/f'{start}.npz',frames=frames,centers=points,styles=styles,xml=xml)
    print(start,flush=True)


if __name__=='__main__':
    for start,n in SPLITS:
        render(start,n,Path(sys.argv[1]) if len(sys.argv)>1 else None)
