"""Build a new, byte-checked B45.18 replay directory from a Git checkout.

Eleven legacy Python inputs had a CR only at their final newline when their
digests were sealed. Git stored LF. Restore only that single byte if and only
if the result matches the originally sealed SHA-256. Never edit the checkout.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parent
SETUP = 'a74e8e30f57a58dac7cc2603cd6a68067609af648692bba6e31c2a8c0d43afe8'
LEGACY = {
    'b4514_evidence.py', 'b4515c_policy.py', 'b4515e_policy.py', 'b4515g_policy.py',
    'b4515h_policy.py', 'b4515i_bank.py', 'b4515k_bank.py', 'b4515m_camera.py',
    'b4515m_field.py', 'b4517_memory.py', 'b4517_sensor.py',
}
SUPPORT = {
    'b45/reference/online.py', 'b45/gain/fit/bound.json',
    'b45/gain/fit/J_labels.npz', 'b45/gain/fit/R_labels.npz', 'b45/gain/fit/T_labels.npz',
}


def fingerprint(b):
    return sha256(b).hexdigest()


def restore(path, payload, expected):
    if not expected or fingerprint(payload) == expected:
        return payload
    if path in LEGACY and payload.endswith(b'\n') and b'\r' not in payload:
        original = payload[:-1]+b'\r\n'
        if fingerprint(original) == expected:
            return original
    raise ValueError('Digest mismatch, refusing to change other bytes in '+path)


def source_files(inputs):
    meta = (ROOT/'b45/timing/setup.json').read_bytes()
    if fingerprint(meta) != SETUP:
        raise ValueError('Use the public B45.18 version with LF checkout')
    spec = json.loads(meta)
    frozen = dict(spec['frozen'])
    frozen.update({k:v['sha256'] for k, v in spec['history'].items()})
    if not LEGACY.issubset(frozen):
        raise ValueError('Unexpected upstream files')
    names = set(frozen) | SUPPORT
    listed = subprocess.check_output(['git', '-C', str(ROOT), 'ls-files', '-z', '--', '*.py', 'b45/timing'])
    for name in listed.decode('utf8').split('\0'):
        if '/' not in name and name.endswith('.py'):
            names.add(name)
        elif name.startswith('b45/timing/') and (not inputs or name in {
                'b45/timing/plan.md', 'b45/timing/probe.md', 'b45/timing/stream.py'}):
            names.add(name)
    if not {'b4518_core.py', 'b4518_camera.py', 'b45/timing/plan.md'}.issubset(names):
        raise ValueError('Missing project files')
    for name in sorted(names):
        src = ROOT/name
        if not src.is_file() or src.is_symlink() or not src.resolve().is_relative_to(ROOT):
            raise ValueError('Missing or indirect dependency '+name)
    return names, frozen


def create(destination, inputs):
    target = destination.resolve()
    if target.exists() or target.is_relative_to(ROOT):
        raise FileExistsError('Choose a new directory outside the source checkout')
    files, frozen = source_files(inputs)
    # Validate every frozen input before creating the destination.
    fixed = {}
    corrections = []
    for name, expected in sorted(frozen.items()):
        b = (ROOT/name).read_bytes()
        fixed[name] = restore(name, b, expected)
        if b != fixed[name]:
            corrections.append(name)
    target.mkdir(parents=True)
    for name in sorted(files):
        other = target/name
        other.parent.mkdir(parents=True, exist_ok=True)
        data = fixed[name] if name in fixed else (ROOT/name).read_bytes()
        with other.open('xb') as f:
            f.write(data)
        if fingerprint(other.read_bytes()) != fingerprint(data):
            raise IOError('Copy verification failed for '+name)
    print(json.dumps(dict(files=len(files), validated=len(frozen), final_cr_restored=corrections,
                          inputs_only=inputs), sort_keys=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('--inputs-only', action='store_true', help='Prepare a fresh rendering tree')
    args = parser.parse_args()
    create(args.destination, args.inputs_only)
