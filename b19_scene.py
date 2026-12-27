"""V003 paired MuJoCo captures. Distinct RGB bodies, no mask pass."""
from b08_scene import XML,Path,sys,mj,np,adapter

ROOT = Path('b19')
T = 8
SPLITS = [(200000,1600),(202000,320),(203000,480),(204000,480),(205000,400)]
W,H = 96,72


def trajectory(start,index):
    g = np.random.default_rng(start+index//T*T+800000)
    sign = g.choice([-1,1])
    base = g.uniform(31,45)
    jump = start in (204000,205000,207000) or (start<203000 and g.random()<.3)
    t = index%T
    if jump:
        return base+sign*(12 if t>=4 else 0)+g.normal(0,.4,T)[t]
    return base+sign*(t-3.5)*(2.6 if start>=203000 else 1.8)


def render(start,n,edge=None,variant='full'):
    project,views = adapter(edge)
    assert tuple(views)==('overview','top')
    xml = XML.split('<body')[0]
    xml += '<geom type="box" pos="0 0 .43" size=".34 1.1 .02"/>'
    xml += ''.join(f'<body mocap="true"><geom name="p{i}" type="box" size=".16 .16 .16"/></body>'
                   for i in range(11))+'</worldbody></mujoco>'
    mats = ''.join(f'<material name="m{i}" specular=".05" shininess=".3"/>' for i in range(6))
    xml = xml.replace('<worldbody>',f'<asset>{mats}</asset><worldbody>')
    xml = xml.replace('ambient="1 1 1" diffuse="0 0 0" specular="0 0 0"',
                      'ambient=".58 .58 .58" diffuse=".35 .35 .35" specular=".6 .6 .6"')
    for i in range(6):
        xml = xml.replace(f'name="p{i}"',f'name="p{i}" material="m{i}"')
    m = mj.MjModel.from_xml_string(xml)
    d = mj.MjData(m)
    conditions = []
    frames,labels,angles,meta = [],[],[],[]
    with mj.Renderer(m,height=H,width=W) as r:
        r.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        for seed in range(start,start+n):
            g = np.random.default_rng(seed)
            stress = True
            env = np.random.default_rng(seed+500000)
            angle = trajectory(start,seed-start) if variant!='fixed' else 38.
            hard = start>=203000
            gain = env.uniform(.48 if hard else .72,1.55 if hard else 1.24,(3,2,1))
            gain = gain*env.uniform(.91 if hard else .96,1.09 if hard else 1.04,(3,2,3))
            shine = env.uniform(.02,.94 if hard else .52,(3,6))
            if variant=='matte':
                shine[:] = .03
            if variant=='aug':
                gain = np.clip(1+(gain-1)*1.65,.43,1.65)
                shine = np.minimum(shine*1.8,.96)
            if variant=='unity':
                gain[:] = 1.
            conditions.append(np.concatenate([shine,gain.reshape(3,6)],axis=1))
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
                    if variant!='neutral' and j<(3 if hard else 2):
                        geom.rgba[:3] = [.65,.24,.11] if j else [.22,.57,.73]
                    d.mocap_quat[i] = [np.cos(th),0,0,np.sin(th)]
                m.mat_specular[:] = shine[t]
                m.mat_shininess[:] = .12+.55*shine[t]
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
                    seq.append(np.clip(r.render()*gain[t,j],0,255).astype(np.uint8))
            labels.append(truth)
            frames.append(seq)
    suffix = '' if variant=='full' else '_'+variant
    np.savez_compressed(ROOT/f'{start}{suffix}.npz',frames=frames,conditions=conditions,points=labels,angles=angles,meta=meta,xml=xml)
    print(start,flush=True)


if __name__=='__main__':
    for s,n in SPLITS:
        render(s,n,Path(sys.argv[1]) if len(sys.argv)>1 else None)
