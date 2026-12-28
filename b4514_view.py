"""Build a self-contained explorer for two fixed B45.14 example carriers."""
import base64
import json
import numpy as np
from b4514_grid import ARMS, ROOT, TIMES, MASS


def explorer():
    folder = ROOT/'examples'
    output = json.loads((folder/'expected.json').read_text(encoding='utf-8'))
    examples = {}
    for law in 'TQ':
        keys = [[f'{law}_{arm}_{world}' for world in range(2)] for arm in ARMS]
        def read(name):
            with np.load(folder/(name+'.npz')) as f:
                return dict(f)
        inputs = [[read(key) for key in group] for group in keys]
        raw = np.stack([[item['frames'] for item in group] for group in inputs])
        cmd = inputs[1][0]['polarity']
        span = inputs[1][0]['width']
        if not np.array_equal(raw[0,0],raw[0,1]):
            raise ValueError('Centered shots should agree')
        # A fixed rectangle per camera spans both worlds, all times and arms.
        # Read all nonzero pixels; no interpolation, filtering or relighting.
        cubes = []
        for j in (0,1):
            plane = raw[:,:,:,j]
            y,x = np.where(plane.any((0,1,2)))
            u,v = (int(x.min())+int(x.max()))//2-15,(int(y.min())+int(y.max()))//2-15
            cube = plane[:,:,:,v:v+32,u:u+32]
            assert cube.shape==(3,2,9,32,32)
            assert np.count_nonzero(plane)==np.count_nonzero(cube)
            cubes.append(dict(x=u,y=v,values=base64.b64encode(cube.tobytes()).decode('ascii')))
        examples[law] = dict(cameras=cubes,cmd=cmd.tolist(),span=span.tolist(),
            records=[[output[k] for k in group] for group in keys])
    data = dict(cases=examples,times=TIMES.tolist(),shutter=MASS.tolist())
    template = (ROOT/'view.tmpl').read_text(encoding='utf-8')
    text = template.replace('@@MEASURED@@',json.dumps(data,allow_nan=False,separators=(',',':')))
    (ROOT/'evidence.html').write_text(text,encoding='utf-8',newline='\n')


if __name__=='__main__':
    explorer()
