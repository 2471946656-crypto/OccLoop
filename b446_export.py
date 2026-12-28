"""Export the sealed DP comparison model as pure NumPy weights and calculation kernels."""
from pathlib import Path
import numpy as np
import b446_features as features
from b446_model import CFG,restore,OUT


def export():
    edge = OUT.parent/'edge'
    meta,net = restore('axis')
    values = dict(mean=np.array(meta['mean'],dtype='f'),sd=np.array(meta['sd'],dtype='f'),
                  k=meta['k'],temperature=np.array(CFG['T']))
    for i,k in enumerate((0,2,4)):
        layer = net.body[k]
        values['W'+str(i)] = layer.weight.detach().numpy().T.copy()
        values['b'+str(i)] = layer.bias.detach().numpy()
    np.savez_compressed(edge/'axis_weights.npz',**values)
    (edge/'axis_features.py').write_bytes(Path(features.__file__).read_bytes())


if __name__=='__main__':
    export()
