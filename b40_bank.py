"""B40 uses fresh B37/V003 families and preassigned independent release masks."""
from b37_bank import Path,sys,ProcessPoolExecutor,np
import b37_bank

ROOT = Path('b40')
TRAIN,CAL,TEST = range(64,92),range(92,104),range(104,128)


def release_list(j):
    return np.isin(np.arange(160),np.random.default_rng(400000+j).permutation(160)[:144])


def build(job):
    b37_bank.ROOT = ROOT
    b37_bank.build(job)


if __name__=='__main__':
    np.savez_compressed(ROOT/'release.npz',**{str(j):release_list(j) for j in TEST})
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(build,[(j,Path(sys.argv[1])) for j in TEST]))
