"""New matched replicates. No overlap with B24 training scenes."""
import sys
from pathlib import Path
from b24_bank import render,prepare,N,R,TEST as TRAIN

ROOT = Path('b25')
TEST = (270000,271000,272000)

if __name__=='__main__':
    render(Path(sys.argv[1]),ROOT,TEST)
    prepare(ROOT,TEST)
