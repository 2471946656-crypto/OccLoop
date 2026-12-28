"""Independent B39.2 holdouts."""
from b39_bank import build,ProcessPoolExecutor,Path,sys

EXTRA = range(84,104)

if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(build,[(j,Path(sys.argv[1])) for j in EXTRA]))
