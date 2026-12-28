"""Each worker writes one new domain, using B24 sensor repeats."""
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from b24_bank import render,prepare,N,R
from b27_bank import TEST as TRAIN

ROOT = Path('b28')
TEST = (300000,301000,302000)


def build(s,profile,edge):
    render(edge,ROOT,(s,),(profile,))
    prepare(ROOT,(s,))


if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(build,TEST,(237000,238000,239000),[Path(sys.argv[1])]*3))
