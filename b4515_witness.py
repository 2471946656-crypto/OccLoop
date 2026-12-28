"""Export the first released pair from each mirror law, no fitted choices.

Use raw archived images for both possible executions. Every crop covers
all nonzero pixels across all worlds, masks and times for that camera.
"""
import base64
import json
from pathlib import Path
import numpy as np

ROOT = Path('b45/polarity')


def example(law, methods):
    with np.load(ROOT / (law + '.npz')) as out:
        i = int(np.flatnonzero(out['keep'])[0])
        seed = int(out['seed'][i])
        y = out['truth'][i]
        answer = out['answers'][i]
        when = out['timing'][i, ..., 1]
        status = out['mask'][i]
    with np.load(ROOT / 'bank' / f'{law}_{i//80:02d}.npz') as f:
        j = i % 80
        assert seed == int(f['seed'][j])
        n = f['counts'][j]
        offset = int(f['counts'][:j].sum())
        s = slice(offset, offset + int(n.sum()))
        imgs = np.zeros((n.size, 19200), 'u1')
        imgs[np.repeat(np.arange(n.size), n.ravel()), f['index'][s]] = f['pixels'][s]
        imgs = imgs.reshape(*n.shape, 120, 160)
        command = f['polarity'][j]
        width = f['width'][j]
    assert np.all(status == 3)
    assert np.all(y[:, 0] + y[:, 1] == 1)
    np.testing.assert_array_equal(imgs[0], imgs[1, ::-1])
    np.testing.assert_array_equal(imgs[0, :, :5], imgs[1, :, :5])
    readings = []
    for camera in (0, 1):
        x = imgs[:, :, :, camera]
        a, b = np.where(x.any((0, 1, 2)))
        v = (int(a.min()) + int(a.max()))//2 - 15
        u = (int(b.min()) + int(b.max()))//2 - 15
        cube = x[..., v:v+32, u:u+32]
        assert cube.shape == (2, 2, 9, 32, 32)
        assert np.count_nonzero(cube) == np.count_nonzero(x)
        readings.append(dict(x=u, y=v, gray=base64.b64encode(cube.tobytes()).decode('ascii')))
    # Reference counts from the uncropped original images for an in-browser check.
    delta = np.count_nonzero(imgs[0, 0] != imgs[0, 1], axis=(-2, -1))
    assert (delta[:5] == 0).all() and (delta[5:].sum(1) > 0).all()
    return dict(seed=seed, row=i, views=readings, command=command.tolist(), width=width.tolist(),
                truth=y.tolist(), keep=answer[..., methods.index('fit_keep')].tolist(),
                profile=answer[..., methods.index('fit_profile')].tolist(), when=when.tolist(),
                reference=delta.tolist())


if __name__ == '__main__':
    methods = json.loads((ROOT / 'results.json').read_bytes())['methods']
    examples = {law: example(law, methods) for law in 'TQ'}
    page = (ROOT / 'witness.tmpl').read_text(encoding='utf-8')
    payload = json.dumps(examples, separators=(',', ':'), allow_nan=False)
    assert page.count('@@PACKETS@@') == 1
    (ROOT / 'witness.html').write_text(page.replace('@@PACKETS@@', payload), encoding='utf-8', newline='\n')
    print('First released groups:', [e['seed'] for e in examples.values()])
