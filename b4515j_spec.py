"""B45.15j acquisition ledger, feature order and comparisons."""
from pathlib import Path
from b4515i_spec import (ROOT as DEVELOPMENT, ACTIVE as OLD, DEV, DP, LEARN,
                         H, DELTA, RATE, INDEX, ALL, SELECT, CLOCKS, Q, digest, load, useful)

ROOT=Path(__file__).resolve().parent/'b45'/'centering'
CALIBRATION='a411fc5429297a3a548cd260cd419d4c2b38e18bb82760c77aca6dd9c12892a5'
N,SHARD=720,40
LAWS=('F','D','FT','DT')
POPS={k:[k] for k in LAWS}
POPS.update(FD=['F','D'],T=['FT','DT'])
SPANS=(1.,1.3,1.6,1.9)
EDGE=[f'{mode}_{round(s*10)}' for mode in ('global','plane') for s in SPANS]+['edge_median']
FITS=['fisher','point','paired','center']
NEW=EDGE+['center8']+[k+t for t in ('_edge','16') for k in FITS]
STRONG=['classic','edge_best','fisher_edge','fisher16']
ACTIVE=OLD+NEW+['edge_best','classic_best']
CONTROLLERS=ACTIVE+['oracle']
FLAT=[f'{tag}_{j:02d}' for tag in ('signed','absolute') for j in range(16)]
FLAT+=[tag+'_'+k for tag in ('signed','absolute') for k in FITS]
FLAT+=['position','aligned_fit','abs_fit']
MAIN='center16'
TESTS=[]
for candidate,ref in [('center8','paired'),('center8','fisher')]+[(MAIN,q) for q in
                      ['paired16','center8','aligned_fit','fisher','fisher16','point16',
                       'edge_best','fisher_edge','classic_best']]:
    TESTS.extend((p,candidate,DP,ref,DP) for p in ('FD','T'))
for c,m,b,v in [(MAIN,LEARN,MAIN,DP),(MAIN,LEARN,'classic_best','one_blind'),
                (MAIN,'ramp','flat_best','flat'),('fisher16','ramp','flat_best','flat'),
                (MAIN,'ramp',MAIN,'flat'),('edge_best',DP,'aligned_fit',DP),(MAIN,DP,'center_edge',DP)]:
    TESTS.extend((p,c,m,b,v) for p in ('FD','T'))


def bank(k,j):
    return ROOT/'bank'/f'{k}_{j:02d}.npz'
