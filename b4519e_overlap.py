"""Read-only exact-span screen. Never sends manuscript or comparison text to a service."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import unicodedata

ROOT = Path(__file__).resolve().parent
HERE = ROOT/'b45/timing/riskshift'
BASE = 'd781ba6d6041c66697443071236d4ce4c25a979f'
DOCS = ['README.md', 'method.md', 'mechanism.md', 'manuscript.md']
EXTERNAL = ['ZhangHwang', 'AdaFrame', 'Zhou', 'SPIBB', 'Si', 'Vaskov', 'Li', 'vonKleist', 'Chaoge']


def clear(s):
    s = re.sub(r'\[([^\]]+)\]\([^)\s]*\)', r'\1', s)
    s = re.sub(r'https?://[^\s)]+', '', s)
    s = re.sub(r'\x60\x60\x60.*?\x60\x60\x60', '', s, flags=re.S)
    return unicodedata.normalize('NFKC', s).lower()


def compact(s):
    return ''.join(re.findall('[a-z0-9\u3400-\u9fff]', clear(s)))


def words(s):
    return re.findall('[a-z0-9]+', clear(s))


def prior():
    data = subprocess.check_output(['git', '-C', str(ROOT), 'archive', '--format=tar', BASE,
                                    '--', ':(glob)**/*.md'])
    found = {}
    with tarfile.open(fileobj=io.BytesIO(data)) as files:
        for item in files:
            if item.isfile() and item.name.endswith('.md'):
                found[item.name] = files.extractfile(item).read().decode('utf-8-sig')
    assert 'b45/paper.md' in found and len(found) >= 399
    return found


def examine(target, refs, n):
    hits = set()
    matching = {}
    keys = {}
    def key(seq, i):
        return tuple(seq[i:i+n]) if isinstance(seq, list) else seq[i:i+n]
    for i in range(len(target)-n+1):
        keys.setdefault(key(target, i), []).append(i)
    for name, source in refs.items():
        use = set()
        for i in range(len(source)-n+1):
            for j in keys.get(key(source, i), ()):
                use.update(range(j, j+n))
        if use:
            hits.update(use)
            matching[name] = len(use)
    chain = []
    for i in sorted(hits):
        if not chain or i != chain[-1][-1]+1:
            chain.append([i])
        else:
            chain[-1].append(i)
    return dict(size=len(target), minimum=n, covered=len(hits), matching=matching,
                spans=[[p[0], len(p)] for p in chain])


def scan(abstracts=None):
    earlier = prior()
    corpus = {k:compact(v) for k, v in earlier.items()}
    texts = {s:(HERE/s).read_text(encoding='utf8') for s in DOCS}
    current = {k:compact(v) for k, v in texts.items()}
    current['plan.md'] = compact((HERE/'plan.md').read_text(encoding='utf8'))
    result = dict(base=BASE, prior_files=len(earlier), prior_characters=sum(map(len, corpus.values())),
                  docs={}, corpus_sha256=sha256(json.dumps(corpus, sort_keys=True).encode()).hexdigest())
    for name, s in texts.items():
        others = {k:v for k, v in current.items() if k != name}
        result['docs'][name] = dict(sha256=sha256(s.encode()).hexdigest(),
                                    historical=examine(current[name], corpus, 20),
                                    internal=examine(current[name], others, 20))
    if abstracts is not None:
        assert set(abstracts) == set(EXTERNAL)
        refs = {k:words(s) for k, s in abstracts.items()}
        result['sources'] = {k:dict(words=len(v), sha256=sha256(' '.join(v).encode()).hexdigest())
                             for k, v in refs.items()}
        t = texts['manuscript.md'].split('## Abstract\n', 1)[1].split('\n## ', 1)[0]
        result['english'] = examine(words(t), refs, 8)
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--abstracts-stdin', action='store_true', help='JSON keyed by EXTERNAL')
    ap.add_argument('--check', action='store_true')
    args = ap.parse_args()
    report = scan(json.load(sys.stdin) if args.abstracts_stdin else None)
    if args.check:
        saved = json.loads((HERE/'overlap.json').read_bytes())
        if not args.abstracts_stdin:
            saved.pop('sources')
            saved.pop('english')
        if report != saved:
            raise ValueError('Screen differs from published results')
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
