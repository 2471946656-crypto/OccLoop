"""New seeds only, no fitting or operating-point changes."""
import sys
from pathlib import Path
from b19_scene import render
from b19_obs import prepare
from b193 import run

if __name__=='__main__':
    for start in (206000,207000):
        render(start,640,Path(sys.argv[1]) if len(sys.argv)>1 else None)
        prepare(start)
        run(start)
