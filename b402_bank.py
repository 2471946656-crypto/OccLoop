"""Prospective B40.2 test, disjoint runs and independent common lists."""
from b40_bank import ROOT,Path,ProcessPoolExecutor,sys,np,release_list,build
EXTRA = range(128,152)


if __name__=='__main__':
    np.savez_compressed(ROOT/'follow_release.npz',**{str(j):release_list(j) for j in EXTRA})
    if len(sys.argv)>1:
        with ProcessPoolExecutor(4) as pool:
            list(pool.map(build,[(j,Path(sys.argv[1])) for j in EXTRA]))
