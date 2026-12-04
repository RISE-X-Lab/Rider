"""Prepare and validate the official DS-1000 auxiliary data cache."""
import argparse
from functools import lru_cache
import hashlib
import io
import os
from pathlib import Path
import zipfile

from ... import CONFIG_ROOT, DEFAULT_BENCHMARK_ROOT
from ..download import download, store
from ...runtime.storage import digest, file_hash, read

MANIFEST = CONFIG_ROOT / 'ds1000-fixtures.json'


def cache_root(benchmark_root):
    default = Path(benchmark_root) / 'ds1000/fixtures'
    return Path(os.environ.get('DS1000_FIXTURES', default)).expanduser().resolve()


@lru_cache(maxsize=8)
def _validate(seaborn, sklearn):
    files = read(MANIFEST)['files']
    roots = {'seaborn': seaborn, 'sklearn': sklearn}
    for relative, expected in files.items():
        category, name = relative.split('/', 1)
        path = roots[category] / name
        if not path.is_file() or file_hash(path) != expected:
            raise RuntimeError(f'DS-1000 fixture missing or changed: {path}. See DS-1000 setup in README.md.')
    return dict(environment={'SEABORN_DATA': str(seaborn), 'SCIKIT_LEARN_DATA': str(sklearn)},
                files=files, fixture_sha256=digest(files))


def identity(root=None):
    if root is None:
        root = cache_root(os.environ.get('BENCHMARK_ROOT', DEFAULT_BENCHMARK_ROOT))
    seaborn = Path(os.environ.get('SEABORN_DATA', root / 'seaborn')).expanduser().resolve()
    sklearn = Path(os.environ.get('SCIKIT_LEARN_DATA', root / 'sklearn')).expanduser().resolve()
    return _validate(seaborn, sklearn)


def prepare(root):
    manifest = read(MANIFEST)
    for name, source in manifest['seaborn_provenance']['files'].items():
        path = root / 'seaborn' / name
        if not path.is_file() or file_hash(path) != source['sha256']:
            store(path, download(source['url'], source['sha256']))

    relative = 'sklearn/cal_housing_py3.pkz'
    path = root / relative
    expected = manifest['files'][relative]
    if not path.is_file():
        import joblib
        import numpy as np

        source = manifest['california_provenance']
        with zipfile.ZipFile(io.BytesIO(download(source['url'], source['sha256']))) as archive:
            text = archive.read('cadata.txt').decode('cp1252')
        lines = text.splitlines()
        first_row = next(i for i, line in enumerate(lines) if line.lstrip().startswith('4.5260000000000000e+005'))
        matrix = np.loadtxt(io.StringIO('\n'.join(lines[first_row:])), dtype='<f8')
        matrix_hash = hashlib.sha256(matrix.tobytes()).hexdigest()
        if matrix.shape != (20640, 9) or matrix_hash != manifest['california_matrix_sha256']:
            raise ValueError('California housing data differs from the pinned matrix')

        cache = io.BytesIO()
        joblib.dump(matrix, cache, compress=6, protocol=4)
        data = cache.getvalue()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError('Generated California housing cache differs from the pinned fixture')
        store(path, data)

    return _validate(root / 'seaborn', root / 'sklearn')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=cache_root(os.environ.get('BENCHMARK_ROOT', DEFAULT_BENCHMARK_ROOT)))
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    prepare(root)
    print(f'Verified DS-1000 fixtures: {root}')


if __name__ == '__main__':
    main()
