"""Separate prospective streams. Reuse the locked generators without changing B40."""
from b41_bank import ROOT, Path, ProcessPoolExecutor, RUNS, sys, np, cameras, build, release
import b37_bank


def build_source(job):
    b37_bank.ROOT = ROOT
    b37_bank.build(job)


def lists(j):
    rng = np.random.default_rng(4120000+j)
    return np.r_[rng.permutation(80)<72,release(3,j+16),rng.permutation(80)<72]


if __name__=='__main__':
    edge = Path(sys.argv[1])
    hom = cameras(edge)
    np.savez_compressed(ROOT/'follow_release.npz',common=np.stack([lists(j) for j in range(RUNS)]))
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(build_source,[(j+152,edge) for j in range(RUNS)]))
        list(pool.map(build,[('combined',j+16,hom) for j in range(RUNS)]))
