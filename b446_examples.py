"""Bundle exact prefixes for the displayed test cases, without alternate draws or simulator state."""
from pathlib import Path
import json
import numpy as np
from b446_explore import ROOT,cases

EDGE = ROOT.parent/'edge'


def main():
    clips,items = {},[]
    for i,case in enumerate(cases()):
        j,t,r = [case[k] for k in ('flow','row','draw')]
        with np.load(ROOT/f'run{j:03d}.npz') as f:
            frames,hom = f['frames'][:t+1],f['hom'][:t+1]
            kept = frames[:,[*range(11),11+r]]
            assert kept.shape==(t+1,12,2,120,160)
            clips[f'images{i}'] = kept
            clips[f'hom{i}'] = hom
        items.append({k:v for k,v in case.items() if k!='frames'})
    np.savez_compressed(EDGE/'prefixes.npz',**clips)
    (EDGE/'examples.json').write_text(json.dumps(items,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(len(items),sum(r['row']+1 for r in items))


if __name__=='__main__':
    main()
