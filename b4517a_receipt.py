"""Read-only verification of the B45.17a cloud receipt against a public checkout."""
import json
import struct
from hashlib import sha256
from zipfile import ZipFile
from b4517a_core import ROOT,LAWS,REFERENCE,digest,bound,load
from b4517a_review import fingerprint
from b4517_livecheck import ONLINE


def archives(file,cloud,published):
    """Check the ZIP creator system bytes in memory, never edit either archive."""
    with ZipFile(file) as folder:
        assert len(folder.infolist())==9 and folder.testzip() is None
        start=folder.start_dir
        members=folder.infolist()
    original=file.read_bytes()
    assert sha256(original).hexdigest() in (cloud,published)
    for system,reference in [(0,published),(3,cloud)]:
        data=bytearray(original)
        i=start
        for member in members:
            assert data[i:i+4]==b'PK\x01\x02' and data[i+5]==member.create_system
            data[i+5]=system
            i+=46+sum(struct.unpack_from('<3H',data,i+28))
        assert data[i:i+4]==b'PK\x05\x06' and sha256(data).hexdigest()==reference


def verify():
    record=json.loads((ROOT/'cloud.json').read_bytes())
    lock,_,_=bound()
    outcome=json.loads((ROOT/'results.json').read_bytes())
    assert outcome==record['score'] and outcome['bound']==lock
    check=record['review']
    assert check['comparisons']==24 and check['bootstrap_totals']==480000
    assert check['tables']==outcome['tables'] and check['summary']==digest(ROOT/'results.json')
    for k,v in check['tables'].items():
        assert digest(ROOT/(k+'.csv'))==v
    assert set(check['hashes'])=={'groups',*(law+'_labels' for law in LAWS)}
    for k,v in check['hashes'].items():
        assert fingerprint(ROOT/(k+'.npz'))==v,(k,v)
    assert set(record['labels'])==set(record['published_labels'])==set(LAWS)
    for law in LAWS:
        archives(ROOT/(law+'_labels.npz'),record['labels'][law],record['published_labels'][law])
    assert digest(REFERENCE/'online.py')==ONLINE
    for k in ('optical','api'):
        assert sorted(t['law'] for t in record[k])==sorted(LAWS)
        for v in record[k]:
            assert (v['first'],v['stop'],v['packets'])==(0,20,16000)
            if k=='optical':
                want=dict(blocks=20,prior_rows=61460,pixels=1658880000,paths=384000,clocks=1600,
                          white_images=6400,entry_images=3200,tail_images=76800,
                          conditional_answers=16000*111*2)
                assert v['max_normalized_margin_gap']<1.e-7 and v['max_center_gap']<1.e-11
                assert v['max_reading_gap']<1.e-10 and v['max_label_gap']<1.e-13
                assert v['max_moment_gap']<1.e-11 and v['max_camera_gap']<1.e-11
                assert v['max_parameter_gap']<1.e-14 and v['max_jitter_gap']<1.e-14
            else:
                status=load(ROOT/(v['law']+'_labels.npz'))['status']
                want=dict(program=ONLINE,histories=1600,answers=32000,pushes=72000,
                          query_on_reversal=int(status.sum()))
                assert v['max_abs_margin_gap']<=1.e-9
            for field,val in want.items():
                assert v[field]==val,(field,v[field],val)
    assert record['jobs'] and len(set(j['run_id'] for j in record['jobs']))==len(record['jobs'])
    for j in record['jobs']:
        assert j['link']=='https://github.com/zhegu-sky/OccLoop/actions/runs/'+str(j['run_id'])
        assert j['branch'].startswith('refs/heads/test/b4517-exec-')
        assert j['conclusion'] in ('success','failure')
        assert j['jobs'] and j['jobs'][0]['verdict']==j['conclusion']
    assert record['jobs'][0]['base']==record['commit']
    assert record['jobs'][-1]['conclusion']=='success'
    print('Local arrays and all cloud measurements agree.',lock)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    verify()
