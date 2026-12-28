"""Bundle the small causal model with no torch dependency at inference."""
from pathlib import Path
import numpy as np
import inspect
import json
from b445_dev import OUT
from b445_model import restore
from b445_filter import signals,mix

EDGE = OUT.parent/'edge'


def export():
    meta,net = restore('memory')
    cal = json.loads((OUT/'calibration.json').read_text())
    values = dict(mean=np.array(meta['mean'],dtype='f'),sd=np.array(meta['std'],dtype='f'),
                  limit=np.array(meta['bound'],dtype='f'),temperature=np.array(cal['temperature'][1]))
    for i,k in enumerate((0,2,4)):
        layer = net.body[k]
        values['W'+str(i)] = layer.weight.detach().numpy().T.copy()
        values['b'+str(i)] = layer.bias.detach().numpy()
    np.savez_compressed(EDGE/'history_weights.npz',**values)
    header = '"""Numerical features shared with b445_filter.py."""\nimport numpy as np\nfrom kernels import BANK\nNG = len(BANK)\n'
    (EDGE/'stream_features.py').write_text(header+'\n'+inspect.getsource(mix)+'\n'+inspect.getsource(signals))


if __name__=='__main__':
    export()
