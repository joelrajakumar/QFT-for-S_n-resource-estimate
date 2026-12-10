"""Record the inputs and software behind a generated JSON result."""

import hashlib
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parent


def source_digest(producer):
    digest = hashlib.sha256()
    sources = list(PACKAGE.glob('*.py'))
    if producer.startswith('benchmarks.grow.'):
        from benchmarks import grow
        sources.extend(Path(grow.__file__).parent.glob('*.py'))
    for path in sorted(sources, key=lambda p: (p.parent.name, p.name)):
        digest.update((path.parent.name + '/' + path.name).encode() + b'\0' + path.read_bytes() + b'\0')
    return digest.hexdigest()


def software(producer):
    return {
        'source_sha256': source_digest(producer),
        'python': platform.python_version(),
        'dependencies': {name: version(name) for name in
                         ('qualtran', 'cirq-core', 'attrs', 'mpmath', 'numpy', 'sympy', 'networkx')},
    }


def git_revision():
    if not (ROOT / '.git').exists():
        return None
    return subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()


def write_record(path, data, producer, parameters):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = (json.dumps(data, indent=1) + '\n').encode()
    meta = dict(producer=producer, parameters=parameters, git_commit=git_revision(),
                software=software(producer), payload_sha256=hashlib.sha256(payload).hexdigest())
    path.write_bytes(payload)
    path.with_suffix('.meta.json').write_text(json.dumps(meta, indent=2) + '\n')


def read_record(path, producer):
    """Refuse unversioned, altered, or incompatible evidence when composing a report."""
    meta_path = path.with_suffix('.meta.json')
    if not meta_path.exists():
        raise ValueError(f'{path} has no provenance. Regenerate it or omit --include-validation.')
    meta = json.loads(meta_path.read_text())
    payload = path.read_bytes()
    if (meta['producer'] != producer or meta['software'] != software(producer)
            or meta['payload_sha256'] != hashlib.sha256(payload).hexdigest()):
        raise ValueError(f'{path} has incompatible provenance. Regenerate it with this checkout.')
    return json.loads(payload), meta
