"""V003 paired MuJoCo captures. Distinct RGB bodies, no mask pass."""
from b08_scene import XML,Path,sys,mj,np,adapter

ROOT = Path('b18')
SPLITS = [(180000,1400),(182000,300),(183000,400),(184000,400),(185000,400),(186000,400),(187000,1200),(189000,260),(190000,400),(191000,400)]
W,H = 96,72


def render(start,n,edge=None,neutral=False):
    project,views = adapter(edge)
    assert tuple(views)==('overview','top')
    xml = XML.split('<body')[0]
    xml += '<geom type="box" pos="0 0 .43" size=".34 1.1 .02"/>'
    xml += ''.join(f'<body mocap="true"><geom name="p{i}" type="box" size=".16 .16 .16"/></body>'
                   for i in range(11))+'</worldbody></mujoco>'
    m = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(m)
    frames,labels,angles,meta = [],[],[],[]
    with mj.Renderer(m,height=H,width=W) as r:
        r.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        for seed in range(start,start+n):
            g = np.random.default_rng(seed)
            stress = start>=184000
            angle = g.uniform(46,52) if stress else g.uniform(30,42)
            if 187000<=start<190000:
                angle = g.uniform(24,45)
            a = np.deg2rad(angle)
            m.cam_pos[0] = [0,-3*np.sin(a),3*np.cos(a)]
            m.cam_quat[0] = [np.cos(a/2),np.sin(a/2),0,0]
            angles.append(angle)
            enter = list(range(int(g.integers(1,4))))
            leave = enter.copy()
            if g.random()<.45:
                leave.remove(int(g.choice(leave)))
            if not leave or (len(leave)<3 and g.random()<.45):
                leave.append(3)
            colors = g.uniform(.12,.92,(6,3))
            for i in range(6):
                while np.ptp(colors[i])<.32:
                    colors[i] = g.uniform(.12,.92,3)
            if stress:
                colors[3] = np.clip(colors[0]+g.normal(0,.06,3),.08,.98)
            sizes = g.uniform(.077,.126,6)
            kinds = g.integers(0,3,6)
            heights = np.r_[np.zeros(4),g.uniform(.22 if stress else .32,.56,2)]
            meta.append(np.column_stack((sizes,kinds,heights)))
            seq = []
            truth = np.full((3,2,6,2),-1.,dtype='f')
            for t,parts in enumerate((enter,enter,leave)):
                d.mocap_pos[:] = [0,0,-10]
                for j in range(5):
                    i = 6+j
                    d.mocap_pos[i] = [g.uniform(-1,1),g.uniform(-1,1),-.17]
                    geom = m.geom(f'p{i}')
                    geom.size[:] = [.54,.035,.015]
                    geom.rgba[:3] = np.clip(g.uniform(.15,.55)+g.uniform(-.06,.06,3),0,1)
                    th = g.uniform(-1.5,1.5)
                    if not neutral and start>=186000 and start!=190000 and j<2:
                        geom.rgba[:3] = [.65,.24,.11] if j else [.22,.57,.73]
                    d.mocap_quat[i] = [np.cos(th),0,0,np.sin(th)]
                ids = parts+list(range(4,6 if stress else 5))
                used = []
                for i in ids:
                    for attempt in range(500):
                        p = g.uniform([.55,-.76],[1.06,.76])
                        if all(np.linalg.norm(p-q)>.30 for q in used):
                            break
                    else:
                        raise RuntimeError(seed)
                    used.append(p)
                    z = heights[i]
                    k = 1-z/3
                    d.mocap_pos[i] = [k*p[0]*np.sign(t-1),k*p[1],z]
                    if t==1 and i<4:
                        d.mocap_pos[i] = [0,(i-1.5)*.3,0]
                    b = sizes[i]*k
                    geom = m.geom(f'p{i}')
                    m.geom_type[geom.id] = [mj.mjtGeom.mjGEOM_BOX,mj.mjtGeom.mjGEOM_CYLINDER,
                                           mj.mjtGeom.mjGEOM_ELLIPSOID][kinds[i]]
                    geom.size[:] = [(b,b*.79,.047*k),(b,.047*k,0),(b,b*.75,.05*k)][kinds[i]]
                    geom.rgba[:3] = np.clip(colors[i]*g.uniform(.83,1.15)+g.normal(0,.028,3),.04,.99)
                    th = g.uniform(-1.5,1.5)
                    d.mocap_quat[i] = [np.cos(th),0,0,np.sin(th)]
                d.time = .3*t
                mj.mj_forward(m,d)
                for j,view in enumerate(views):
                    for i in ids:
                        truth[t,j,i] = project(m,d,view,d.mocap_pos[i],W,H)[:2]
                    r.update_scene(d,camera=view)
                    seq.append(r.render().copy())
            labels.append(truth)
            frames.append(seq)
    suffix = '_neutral' if neutral else ''
    np.savez_compressed(ROOT/f'{start}{suffix}.npz',frames=frames,points=labels,angles=angles,meta=meta,xml=xml)
    print(start,flush=True)


if __name__=='__main__':
    for s,n in SPLITS:
        render(s,n,Path(sys.argv[1]) if len(sys.argv)>1 else None)
