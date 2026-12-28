"""Fresh B37/V003 snapshots. No use of the B38 delayed witness."""
import b37_bank
from b37_bank import ProcessPoolExecutor,Path,sys

ROOT = Path('b39')
TEST = range(64,84)


def build(job):
    b37_bank.ROOT = ROOT
    b37_bank.build(job)


if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(build,[(j,Path(sys.argv[1])) for j in TEST]))
