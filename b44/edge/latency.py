"""Batch-one timing on held-in development images, CPU only. Excludes disk I/O and acquisition."""
from time import perf_counter_ns
import platform
import sys
import argparse
import csv
import json
import cv2
import numpy as np
from occ_edge import ROOT, OccLoop, extract_centers


def stats(x):
    return dict(zip(('p50','p90','p95','p99'),np.percentile(x,[50,90,95,99]).tolist()))


def benchmark(history=False,axis=False,anisodp=False):
    cv2.setNumThreads(1)
    if axis or anisodp:
        from occ_axis import OccLoopAxis, only_dp
        model = OccLoopAxis() if axis else None
        stem = 'axis_latency' if axis else 'dp_latency'
    elif history:
        from occ_stream import OccLoopStream
        model = OccLoopStream()
        stem = 'history_latency'
    else:
        model = OccLoop()
        stem = 'latency'
    predict = model.predict if model else only_dp
    inputs = []
    for j in (0,24,48,72):
        with np.load(ROOT.parent/'check'/f'run{j:03d}.npz') as f:
            images = f['frames'][:,:12].copy()
            inputs.extend(zip(f['seed'],images,f['hom']))
    rng = np.random.default_rng(444456)
    for j in rng.permutation(len(inputs))[:32]:
        predict(extract_centers(*inputs[j][1:]))
    if history or axis:
        model.reset()
    rows = []
    for i in rng.permutation(len(inputs)):
        seed,images,h = inputs[i]
        t0 = perf_counter_ns()
        c = extract_centers(images,h)
        t1 = perf_counter_ns()
        result = predict(c)
        t2 = perf_counter_ns()
        rows.append((int(seed),int(result['valid']),(t1-t0)*1.e-6,(t2-t1)*1.e-6,(t2-t0)*1.e-6))
    with (ROOT/(stem+'.csv')).open('w',newline='') as f:
        w = csv.writer(f)
        w.writerow(['development_seed','valid','perception_ms','association_ms','total_ms'])
        w.writerows(rows)
    cols = np.array(rows).T
    summary = dict(processor=platform.processor(),platform=platform.system(),python=platform.python_version(),
                   opencv=cv2.__version__,numpy=np.__version__,device='cpu',batch=1,warmup=32,
                   runs=len(rows),valid=int(cols[1].sum()),torch='torch' in sys.modules,
                   perception_ms=stats(cols[2]),association_ms=stats(cols[3]),total_ms=stats(cols[4]))
    (ROOT/(stem+'.json')).write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    group = cli.add_mutually_exclusive_group()
    for name in ['history','axis','anisodp']:
        group.add_argument('--'+name,action='store_true')
    benchmark(**vars(cli.parse_args()))
