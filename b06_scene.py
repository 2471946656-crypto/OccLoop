"""Three-part kinematic handoff with both views blocked in the middle."""
from pathlib import Path
import sys
import numpy as np
import mujoco as mj
from PIL import Image
from dual_scene import XML, adapter, W, H
from bundle import pack

SCENE = XML.split('<body')[0] + ''.join(
    f'<body mocap="true"><geom name="p{i}" type="box" size=".09 .09 .07"/></body>'
    for i in range(3)) + """
<geom type="box" size=".36 .85 .02" pos="0 0 .5"/>
<geom type="box" size=".31 .02 .42" pos="0 -.9 0"/>
</worldbody></mujoco>"""


def generate(root, edge, extra=False):
    project, views = adapter(edge)
    root.mkdir(parents=True, exist_ok=False)
    (root/'scene.xml').write_text(SCENE)
    m = mj.MjModel.from_xml_string(SCENE)
    d = mj.MjData(m)
    with mj.Renderer(m, height=H, width=W) as r:
        r.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0
        for start, n in [(5000,100)] if extra else [(1000,120),(2000,60),(3000,180),(4000,1)]:
            for seed in range(start,start+n):
                for mode, scale in [('regular',.042),('similar',.008)] if start != 4000 else [('twin',0)]:
                    folder = root / f'{mode}-{seed}'
                    folder.mkdir()
                    rng = np.random.default_rng(seed)
                    p = rng.permutation(3) if scale else np.arange(3)
                    (folder/'truth.txt').write_text(''.join(map(str,p)))
                    x = rng.uniform(-.12,.12,3) if scale else np.zeros(3)
                    slip = rng.uniform(-.076,.076,3) if scale else np.zeros(3)
                    base = [.82,.34,.23] + rng.uniform(-scale,scale,(3,3))
                    change = rng.uniform(-.06,.06,3) + rng.normal(0,.009,(3,3))
                    change[rng.integers(3)] += rng.uniform(-.065,.065,3)
                    if not scale:
                        change[:] = 0
                    for t, center in enumerate([-.94,-.75,0,0,0,.75,.94]):
                        a = np.clip((t-2)/2,0,1)
                        for i in range(3):
                            d.mocap_pos[i] = [center+x[i]+a*slip[i],
                                .42*(i*(1-a)+p[i]*a-1), .19*(i-1) if 2<=t<=4 else 0]
                            m.geom(f'p{i}').rgba[:3] = np.clip(base[i]+a*change[i],0,1)
                        d.time = t*.2
                        mj.mj_forward(m,d)
                        for view in views:
                            assert project(m,d,view,d.mocap_pos[1],W,H)[2]
                            r.update_scene(d,camera=view)
                            Image.fromarray(r.render()).save(folder/f'{view}{t}.png')
    pack(root,Path('b06/extra.zip' if extra else 'b06/inputs.zip'))


if __name__ == '__main__':
    generate(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 and sys.argv[2]!='--extra' else None, '--extra' in sys.argv)
