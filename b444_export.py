"""Build the standalone B44.4 NumPy artifact without serializing any Python objects."""
import inspect
import json
from pathlib import Path
import numpy as np
from b41_bank import extract
from b422_bank import recover,split,fill
from b423_audit import smooth
from b442_path import local, prior, MOTION
from b443_bank import file as history
from b444_physics import OUT,BANK,tracks,dot,eliminate,nuisance
from b444_mix import logsum,logprob,representation,combine,restore

TARGET = OUT.parent/'edge'


def build():
    TARGET.mkdir(exist_ok=True)
    net,meta = restore('gate')
    keyset = ['T','components','variant','mean','sd']
    config = {k:meta[k] for k in keyset}
    config['temperature'] = json.loads((OUT/'calibration.json').read_text())['final']
    config['anchor'] = json.loads((OUT/'controls.json').read_text())['anchor_index']
    config['physics'] = BANK
    (TARGET/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    layers = [dict(net.named_modules())['body.'+str(i)] for i in (0,2,4)]
    arrays = {}
    for i,layer in enumerate(layers):
        arrays['W'+str(i)] = layer.weight.detach().numpy().T.copy()
        arrays['b'+str(i)] = layer.bias.detach().numpy()
    np.savez_compressed(TARGET/'weights.npz',**arrays)
    # Emit value-level NumPy functions so the deployed module cannot import simulation code.
    head = '''"""Numerical kernels copied from the frozen training pipeline by b444_export.py."""
from itertools import permutations
from pathlib import Path
import json
import numpy as np

CONFIG = json.loads(Path(__file__).with_name('config.json').read_text())
NAMES = CONFIG['components']
BANK = CONFIG['physics']
P = np.array(list(permutations(range(3))))
PERMS = {3:P}
I,U,V,J = np.indices((3,3,3,3)).reshape(4,-1)
EXIT = np.repeat(P.argsort(1),36,axis=0)
FIRST = np.tile(np.repeat(P,6,axis=0),(6,1))
SECOND = np.tile(P,(36,1))
BUNDLE = np.arange(3)*27+FIRST*9+SECOND*3+EXIT
'''
    head += 'MOTION = np.array('+repr(MOTION.tolist())+",dtype='f')\n"
    pieces = [head]
    for function in [smooth,local,prior,tracks,dot,eliminate,nuisance,logsum,logprob,representation,combine]:
        source = inspect.getsource(function).replace('    from b442_path import I,J,U,V\n','')
        pieces.append(source)
    (TARGET/'kernels.py').write_text('\n\n'.join(pieces),encoding='utf-8')
    perception = ['"""B41 and B42.2 two-view perception, isolated from all simulator dependencies."""',
                  'import cv2\nimport numpy as np\nfrom kernels import P,PERMS']
    for function in [extract,split,recover,fill]:
        perception.append(inspect.getsource(function))
    (TARGET/'perception.py').write_text('\n\n'.join(perception),encoding='utf-8')
    # A development sample, selected before any fourth-round score was available.
    with np.load(history(72)) as f:
        i = np.flatnonzero(f['common'])[0]
        frames,hom = f['frames'][i,:12],f['hom'][i]
        np.savez_compressed(TARGET/'sample.npz',frames=frames,hom=hom)
        print('example seed, truth (zero-based)',f['seed'][i],f['truth'][i])


if __name__=='__main__':
    build()
