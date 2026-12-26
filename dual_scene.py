"""V003-compatible paired RGB generator. Same MjData and sim time in both cameras."""
import argparse
import csv
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import mujoco as mj

W,H=128,96
STEPS=22
XML="""<mujoco>
<option timestep="0.002" gravity="0 0 0"/>
<visual><global offwidth="128" offheight="96"/><quality offsamples="0"/>
<headlight ambient="1 1 1" diffuse="0 0 0" specular="0 0 0"/></visual>
<worldbody>
<camera name="overview" pos="0 -3 0" xyaxes="1 0 0 0 0 1" fovy="36"/>
<camera name="top" pos="0 0 3" xyaxes="1 0 0 0 1 0" fovy="36"/>
<body name="part" mocap="true">
<geom type="box" size=".105 .11 .08" rgba=".83 .19 .15 1"/>
<geom name="tag" type="box" pos="0 0 .083" size=".056 .064 .003" rgba="0 .95 .1 1"/>
<geom type="box" pos="0 -.105 .087" size=".105 .005 .012" rgba=".83 .19 .15 1"/>
</body>
<geom type="box" size=".225 .02 .155" pos="0 -.4 0" rgba=".38 .38 .38 1"/>
<body name="left" mocap="true"><geom type="box" size=".32 .25 .034" rgba=".72 .72 .72 1"/></body>
<body name="right" mocap="true"><geom type="box" size=".32 .25 .034" rgba=".72 .72 .72 1"/></body>
</worldbody></mujoco>"""


def adapter(edge):
    if edge:
        sys.path.insert(0,str(edge.resolve()/"simulation"))
        from V003.dual import project,VIEWS
        return project,VIEWS
    # Portable copy of the V003 perspective convention for standalone replays.
    def project(model,data,view,xyz,w,h):
        i=model.camera(view).id
        x,y,z=data.cam_xmat[i].reshape(3,3).T@(xyz-data.cam_xpos[i])
        f=h/(2*np.tan(np.deg2rad(model.cam_fovy[i])/2))
        u,v=(w-1)/2-f*x/z,(h-1)/2+f*y/z
        return u,v,bool(-.5<=u<w-.5 and -.5<=v<h-.5)
    return project,("overview","top")


def generate(out,seeds,edge=None):
    out.mkdir(parents=True,exist_ok=False)
    project,views=adapter(edge)
    model=mj.MjModel.from_xml_string(XML)
    data=mj.MjData(model)
    tag=model.geom("tag")
    colors=[[.04,.94,.1,1],[.05,.19,.98,1]]
    (out/"scene.xml").write_text(XML)
    with mj.Renderer(model,height=H,width=W) as renderer:
        renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=0
        for seed in seeds:
            rng=np.random.default_rng(seed)
            start=rng.uniform(-.86,-.77)
            speed=rng.uniform(.076,.089)
            center=rng.uniform(.225,.54)
            half=rng.uniform(.042,.107)
            first=int(rng.integers(2))
            for case in ("return","swap"):
                folder=out/str(seed)/case
                for view in views:
                    (folder/view).mkdir(parents=True)
                mj.mj_resetData(model,data)
                data.mocap_pos[1]=[center-half-.32,0,.42]
                data.mocap_pos[2]=[center+half+.32,0,.42]
                with (folder/"frames.csv").open("w",newline="") as f,(folder/"truth.csv").open("w",newline="") as g:
                    inp,gt=csv.writer(f),csv.writer(g)
                    inp.writerow(["frame","time_s","travel_px","file"])
                    gt.writerow(["frame","view","time_s","x","u","v","tag"])
                    for t in range(STEPS):
                        if t:
                            mj.mj_step(model,data,nstep=20)
                        x=start+speed*t
                        data.mocap_pos[0]=[x,0,0]
                        code=first ^ int(case=="swap" and x>=0)
                        tag.rgba[:]=colors[code]
                        mj.mj_forward(model,data)
                        file=f"{t:03}.png"
                        travel=speed*t*H/(6*np.tan(np.deg2rad(18)))
                        inp.writerow([t,data.time,travel,file])
                        for view in views:
                            renderer.update_scene(data,camera=view)
                            rgb=renderer.render()
                            Image.fromarray(rgb).save(folder/view/file,compress_level=1)
                            u,v,_=project(model,data,view,data.body("part").xpos,W,H)
                            gt.writerow([t,view,data.time,x,u,v,code])
                if case=="swap":
                    assert all(p.read_bytes()==(folder.parent/"return"/"overview"/p.name).read_bytes()
                               for p in (folder/"overview").glob("*.png")), "front leaks tag"


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("--edge",type=Path)
    p.add_argument("--start",type=int,default=20000)
    p.add_argument("--count",type=int,default=32)
    a=p.parse_args()
    generate(a.out,range(a.start,a.start+a.count),a.edge)
