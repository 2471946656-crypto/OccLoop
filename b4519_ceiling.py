"""Independent finite-sample check of what ANY b/d selector can fix with frozen J.

No simulator, model or previous scorer imports. Compare ideal per-row hindsight
with actual alternatives using the same I clock, images and fixed roster.
This is descriptive post-score analysis, never a deployable timing policy.
"""
import argparse
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent/'b45'/'timing'/'risk'
LOCK = '63bf0b18a50d391342108ae967323374d3a292e5e17b61e38849f3b8869c2865'
PREVIOUS = {
    'groups.npz': '14e216b43c521d658537014401a181f878557536957c3b9c52ffc40fa5471db0',
    'decomposition.npz': 'a0d507f3987f0cff0da9c8c847d22a754e42e95561ccac6d921196a1e488e415',
    'template_groups.npz': '60ad32adf008aa0b995725ebab3e08bd1d3df57ad5900e6761163adf85f7f043',
}
HEADS = ('G', 'B', 'H', 'K', 'J', 'T', 'T2', 'E')
LAWS = ('F', 'D', 'C', 'FT', 'DT', 'CT')
equal = np.testing.assert_array_equal


def read(name, seal, fields):
    b = (HERE/name).read_bytes()
    if sha256(b).hexdigest() != seal:
        raise ValueError('Changed file '+name)
    with np.load(io.BytesIO(b), allow_pickle=False) as f:
        return {key:f[key] for key in fields.split()}


def label(measured, physical):
    """Independently match each endpoint detection to the nearest physical center."""
    distance = np.linalg.norm(measured[:, :, None, :]-physical[:, None, :, :], axis=-1)
    closest = np.argmin(distance, axis=2)
    if (closest[:, 0] == closest[:, 1]).any() or (distance.min(2) > .020).any():
        raise ValueError('Endpoint match is not unique within 20 mm')
    return closest[:, 0]


def count_shard(raw, out):
    # Explicit enumeration order: group, rig, execution, X/Y, left, right, world.
    group, rig, mode, arm, left, right, world = np.array(list(np.ndindex(40, 2, 2, 2, 4, 4, 2))).T
    seq = np.arange(len(group))
    initial = label(out['prefix'][group, rig, 4], raw['actual'][group, world, 4])
    end = out['lookup'][:, :, -1]
    equal(end[0], end[1])
    final = label(out['tail'][end[0]], raw['actual'][group, world, 10])
    truth = initial ^ final
    equal(truth[::2], 1-truth[1::2])
    answers = out['policies']
    choice = out['choice']
    assert answers.shape == (10240, 2, 8, 2) and choice.shape == (10240, 12)
    assert np.isin(answers, [0, 1]).all() and np.isin(choice, [0, 1]).all()
    assert not choice[:, 0].any() and choice[:, 1].all()
    equal(choice[:, 7], choice[:, 11])  # Z and I
    action = choice[:, 11]
    masks = out['mask']
    assert ((masks & (1 << truth[:, None])) != 0).all()
    assert ((masks[:, :, None, None] & (1 << answers)) != 0).all()
    equal(answers[:, :, 4, 0], answers[:, :, 4, 1])
    jmiss = answers[:, :, 4, 0] != truth[:, None]
    high = abs(out['margins'][:, :, 2]) >= np.log(19.)
    # If both schedules are wrong, no randomization between them can help.
    unavoidable = jmiss.min(1)
    high_both = (jmiss & high).min(1)
    actual = jmiss[seq, action]
    miss = answers[seq, action] != truth[:, None, None]
    address = out['address'][seq, action]
    assert np.isin(address, range(4)).all()
    reply = ((mode == 1) & (raw['flip'][group] == 1+address)).astype(int)
    # Exactly integrate the 5% response error instead of sampling a bit.
    charged = 19*miss[seq, :, reply]+miss[seq, :, 1-reply]
    equal(charged[:, 4], actual*20)
    rows = np.column_stack([np.ones(len(seq), int), unavoidable, high_both, actual,
                            actual & ~unavoidable, charged])
    totals = np.zeros((40, 2, 2, rows.shape[-1]), 'i8')
    for a in (0, 1):
        for p in (0, 1):
            include = (arm == a) & ((left != right) == p)
            totals[:, a, p] = rows[include].reshape(40, -1, rows.shape[1]).sum(1)
    return totals


def collect():
    blob = (HERE/'bound.json').read_bytes()
    assert sha256(blob).hexdigest() == LOCK
    locks = json.loads(blob)
    def frozen(name, fields):
        return read(name, locks['b45/timing/risk/'+name], fields)
    design = frozen('design.npz', 'seed keep flip')
    assert len(np.unique(design['seed'])) == 200
    equal(design['keep'].reshape(10, 20).sum(1), [18]*10)
    output = []
    for law in LAWS:
        shards = []
        for b in range(5):
            key = f'{law}_{b:02d}'
            raw = frozen(key+'_raw.npz', 'seed keep flip actual')
            out = frozen(key+'_out.npz', 'prefix tail lookup choice margins mask policies address')
            for field in design:
                equal(raw[field], design[field][40*b:40*b+40])
            shards.append(count_shard(raw, out))
        output.append(np.concatenate(shards))
    cube = np.stack(output, axis=1)
    # Only after all counts are fixed, compare with the published totals.
    def previous(name, fields):
        x = read(name, PREVIOUS[name], 'seed keep '+fields)
        for k in ('seed', 'keep'):
            equal(design[k], x[k])
        return x
    main = previous('groups.npz', 'n loss')
    detail = previous('decomposition.npz', 'outcome_both_wrong outcome_both_high_wrong outcome_wrong_I outcome_lost')
    template = previous('template_groups.npz', 'E6')
    equal(cube[..., 0], main['n'][..., 11])
    equal(cube[..., 5:], main['loss'][..., 11, :])
    for k, field in enumerate(('both_wrong', 'both_high_wrong', 'wrong_I', 'lost'), start=1):
        equal(cube[..., k], detail['outcome_'+field])
    # E6 was an additional, pre-capture template. Its counts are imported,
    # not estimated by this checker. G through E were recomputed above.
    cube = np.concatenate([cube, 20*template['E6'][..., 11, None]], axis=-1)
    return design['seed'][design['keep']], cube[design['keep']]


def reports(seeds, cube):
    totals, per_group = [], []
    names = HEADS+('E6',)
    for motion in 'DC':
        which = [k for k, law in enumerate(LAWS) if law[0] in ('F', motion)]
        for arm, kind in enumerate('XY'):
            counts = cube[:, which, arm].sum(axis=1)
            for panel, v in zip(('All', 'S', 'A'), (counts.sum(1), counts[:, 0], counts[:, 1]), strict=True):
                assert len(v) == 180
                equal(v[:, 0], np.full(180, {'All':512, 'S':128, 'A':384}[panel]))
                equal(v[:, 1]+v[:, 4], v[:, 3])
                for seed, values in zip(seeds, v, strict=True):
                    per_group.append(dict(trial=motion+kind, panel=panel, seed=int(seed),
                                          n=int(values[0]), both_wrong=int(values[1]),
                                          both_high_wrong=int(values[2]), wrong_I=int(values[3]),
                                          can_rescue=int(values[4]),
                                          **{name+'_20':int(x) for name, x in zip(names, values[5:], strict=True)}))
                for k, head in enumerate(names):
                    delta = 20*v[:, 1]-v[:, 5+k]
                    totals.append(dict(trial=motion+kind, panel=panel, reader=head,
                                       n=int(v[:, 0].sum()), both_wrong=int(v[:, 1].sum()),
                                       baseline20=int(v[:, 5+k].sum()), excess20=int(delta.sum()),
                                       floor_higher=int((delta > 0).sum()), equal_groups=int((delta == 0).sum()),
                                       floor_lower=int((delta < 0).sum()),
                                       min_excess20=int(delta.min()), max_excess20=int(delta.max())))
    return totals, per_group


def compare(name, rows, write):
    f = io.StringIO()
    writer = csv.DictWriter(f, rows[0], lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    path = HERE/name
    b = f.getvalue().encode('utf8')
    if write and not path.exists():
        with path.open('xb') as dest:
            dest.write(b)
    equal(path.read_bytes(), b)
    print(name, len(rows), sha256(b).hexdigest())


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Verification requires assertions')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--write', action='store_true', help='Create missing reports only')
    args = p.parse_args()
    totals, per_group = reports(*collect())
    compare('ceiling.csv', totals, args.write)
    compare('ceiling_groups.csv', per_group, args.write)
