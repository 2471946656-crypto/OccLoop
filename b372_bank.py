"""Separate B37.2 raw runs; never overwrite the main benchmark."""
from b37_bank import build,ProcessPoolExecutor,Path,sys

EXTRA = range(20,36)

if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(build,[(j,Path(sys.argv[1])) for j in EXTRA]))
