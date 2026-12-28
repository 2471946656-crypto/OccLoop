"""Descriptive failure analysis after B45.15a. No model selection or new gate."""
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

ROOT = Path('b45/polarity')


def released(law):
    with np.load(ROOT / (law + '.npz')) as d:
        ix = d['keep']
        fields = ['truth', 'answers', 'timing', 'fault']
        return {k: d[k][ix] for k in fields}


def audit(laws, methods):
    rows = [released(k) for k in laws]
    # Axis 1 is the number encoding of flips. Only the first five relevant
    # counterfactuals (none, four possible individual flips) enter this audit.
    columns = [0, 1, 2, 4, 8] if laws in ('TQ', 'T', 'Q') else [0, 1, 2, 3, 4]
    x = {k: np.concatenate([d[k][:, columns] for d in rows]) for k in rows[0]}
    y = x['truth']
    errors = x['answers'] != y[..., None]
    keep, drop, profile = [errors[..., methods.index(k)] for k in ('fit_keep', 'fit_drop', 'fit_profile')]
    alarm = x['timing'][:, 0, :, 1]
    harm = (~keep[:, 0]) & profile[:, 0]
    helped = keep[:, 0] & ~profile[:, 0]
    clean = dict(n=harm.size, wrong_after=int(profile[:, 0].sum()), corrected=int(helped.sum()),
                 added=int(harm.sum()), alarms=int((alarm > 0).sum()),
                 errors_with_alarm=int((profile[:, 0] & (alarm > 0)).sum()),
                 added_by_claimed_slot=np.bincount(alarm[harm], minlength=5).tolist(),
                 added_by_position_fault=np.bincount(x['fault'][:, 0][harm], minlength=4).tolist())
    # Evaluate two fixed methods under a hypothetical timing fault prevalence.
    # No attempt is made to estimate this prevalence from balanced test counts.
    diff = profile.astype(int) - keep.astype(int)
    a, b = (Fraction(int(q.sum()), q.size) for q in (diff[:, :1], diff[:, 1:]))
    cross = a / (a - b) if a != b else None
    mix = dict(clean_delta=str(a), single_delta=str(b),
               crossing=str(cross) if cross is not None and 0 <= cross <= 1 else None)
    out = dict(no_clock_fault=clean, mixture=mix)
    if laws in ('TQ', 'T', 'Q'):
        both = x['fault'][:, 1:] == np.arange(1, 5)[None, :, None]
        middle = np.broadcast_to(np.array([False, True, True, False])[None, :, None], both.shape)
        assert np.all(both.sum(-1) == middle[:, :, 0])
        cases = {}
        for name, idx in [('same', both), ('other_all', ~both), ('other_middle', middle & ~both),
                          ('outer', ~middle)]:
            win = drop[:, 1:][idx] & ~keep[:, 1:][idx]
            lose = keep[:, 1:][idx] & ~drop[:, 1:][idx]
            e = errors[:, 1:][idx]
            cases[name] = dict(n=len(e), errors=dict(zip(methods, e.sum(0).tolist())),
                               keep_corrected=int(win.sum()), keep_added=int(lose.sum()))
        assert cases['same']['n'] == cases['other_middle']['n']
        out['strata'] = cases
    return out


def main():
    src = (ROOT / 'results.json').read_bytes()
    meta = json.loads(src)
    for law in 'TQRJL':
        f = ROOT / (law + '.npz')
        assert meta['sha256'][f.name] == sha256(f.read_bytes()).hexdigest()
    rows = {laws: audit(laws, meta['methods']) for laws in ('TQ', 'T', 'Q', 'RJ', 'L')}
    out = dict(scope='post hoc descriptive only; no retuning or new decision criterion',
               source=sha256(src).hexdigest(), laws=rows)
    (ROOT / 'diagnostics.json').write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8', newline='\n')
    for law, counts in rows.items():
        print(law, counts['mixture'], counts['no_clock_fault']['added'])
    for tag, r in rows['TQ']['strata'].items():
        print(tag, r['n'], r['errors']['fit_keep'], r['errors']['fit_drop'],
              r['keep_corrected'], r['keep_added'])


if __name__ == '__main__':
    main()
