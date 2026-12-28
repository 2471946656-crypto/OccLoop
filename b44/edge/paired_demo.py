"""Replay the archived inputs from the start of each stream. Only score after inference."""
import argparse
import json
import numpy as np

from occ_axis import OccLoopAxis,ROOT,P,only_dp,extract_centers


def replay():
    predictions = []
    with np.load(ROOT/'prefixes.npz',allow_pickle=False) as f:
        n = len(f.files)//2
        if set(f.files)!={f'{prefix}{i}' for prefix in ['images','hom'] for i in range(n)}:
            raise ValueError('expected only the images and their projection matrices')
        for i in range(n):
            model = OccLoopAxis()
            images,hom = f[f'images{i}'],f[f'hom{i}']
            for frame,h in zip(images,hom,strict=True):
                centers = extract_centers(frame,h)
                result = model.predict(centers)
            first = only_dp(centers)
            if first['class_id']!=result['initial_class']:
                raise AssertionError('standalone DP and first decision disagree')
            predictions.append(dict(length=len(images),output=result))
    return predictions


def evaluate(predictions):
    # Only the scorer opens the file carrying the simulator labels and measured predictions.
    expected = json.loads((ROOT/'examples.json').read_text(encoding='utf-8'))
    rows = []
    for record,ref in zip(predictions,expected,strict=True):
        d = record['output']
        if (record['length']!=ref['row']+1 or d['class_id']!=ref['exit']
                or d['initial_class']!=ref['initial']):
            raise AssertionError('archived decision mismatch in '+ref['name'])
        if len(d['alternatives'])!=len(ref['choices']):
            raise AssertionError('different available alternatives')
        for alt,answer in zip(d['alternatives'],ref['choices'],strict=True):
            actual = [alt['class_id'],alt['harm'],alt['both_wrong'],alt['rescue']]
            np.testing.assert_allclose(actual,answer,rtol=0.,atol=1.e-5)
        a,b,y = d['initial_class'],d['class_id'],ref['label']
        tag = 'rescue' if a!=y and b==y else 'harm' if a==y and b!=y else 'both_wrong' if b!=y else 'both_right'
        def display(k):
            return ''.join(str(n+1) for n in P[k])
        rows.append(dict(flow=ref['flow'],row=ref['row'],draw=ref['draw'],jobs=record['length'],
                         dp=display(a),model=display(b),truth=display(y),effect=tag,
                         alternatives=d['alternatives']))
    return rows


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--json',action='store_true')
    args = cli.parse_args()
    results = evaluate(replay())
    if args.json:
        print(json.dumps(results,indent=2))
    else:
        print('   run   row  draw   jobs    DP  model  truth  result')
        for r in results:
            print('   {flow:03d}   {row:3d}   {draw:3d}   {jobs:4d}   {dp}    {model}    {truth}  {effect}'.format(**r))
